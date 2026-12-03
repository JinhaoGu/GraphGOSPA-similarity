# Batched GPU solver for the LP graph GOSPA, by Jinhao Gu. Copied unchanged from
# a companion project on evaluating graph generative models; used by
# graphgospa_gp.distance.pairwise_distances(..., solver="pdhg").
"""Batched GPU solver for the undirected LP graph GOSPA (p-th power value).

LP (same as graphGOSPA._build_lp, undirected):
    min_W  <D, W> + lam * || A W_r - W_r B ||_1          lam = eps^p / 2
    s.t.   W >= 0,  sum_j W[i, :] = 1 (real rows i),  sum_i W[:, j] = 1 (real cols j)
W is (n_x+1) x (n_y+1); the last row / column are the dummies; W_r is the real block.

Saddle form solved by PDHG (Chambolle-Pock) with adaptive restarts to the average:
    min_{W>=0} max_{|Z|<=lam, u, v}  <D,W> + <Z, A W_r - W_r B> + <u, 1 - W 1> + <v, 1 - W^T 1>

Many pairs are solved at once. Graphs are zero padded to a common size N and the
padding is removed with masks, so padding never changes the LP of a pair.
The returned value is the objective of an exactly feasible W obtained by a
repair step, so it is an upper bound of the LP optimum (gap checked vs HiGHS).
"""
import numpy as np
import torch
import torch.nn.functional as F


def _steps(W, Z, u, v, sW, sZ, su, sv, D, A, B, M, rx, cy, tau, sig, lam: float, k: int):
    """k plain PDHG iterations (no checks). Written without in-place slicing so
    that torch.compile can fuse the elementwise work around the matmuls.
    If A, B are float16 the four products run on tensor cores (0/1 matrices are
    exact in float16); the iterates stay float32. The certificate (UB, LB) is
    always evaluated in float32 outside this function."""
    n = A.shape[1]
    sg = sig[:, :, 0]
    h = A.dtype
    for _ in range(k):
        Zh = Z.to(h)
        G = F.pad((A @ Zh - Zh @ B).float(), (0, 1, 0, 1)) - F.pad(u, (0, 1))[:, :, None] - F.pad(v, (0, 1))[:, None, :]
        Wn = (W - tau * (D + G * M)).clamp_min(0) * M
        Wb = 2 * Wn - W
        Wr = Wb[:, :n, :n].to(h)
        Z = (Z + sig * (A @ Wr - Wr @ B).float()).clamp(-lam, lam) * (rx[:, :, None] * cy[:, None, :])
        u = u + sg * (rx - Wb[:, :n, :].sum(2) * rx)
        v = v + sg * (cy - Wb[:, :, :n].sum(1) * cy)
        W = Wn
        sW = sW + W; sZ = sZ + Z; su = su + u; sv = sv + v
    return W, Z, u, v, sW, sZ, su, sv


_steps_compiled = None


def _get_steps(compile):
    global _steps_compiled
    if not compile:
        return _steps
    if _steps_compiled is None:
        _steps_compiled = torch.compile(_steps, dynamic=True)
    return _steps_compiled


def _loc_cost(X, Y, c, p):
    n_x, n_y = len(X), len(Y)
    D = np.full((n_x + 1, n_y + 1), c ** p / 2)
    D[-1, -1] = 0.0
    if n_x and n_y:
        D[:n_x, :n_y] = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2) ** p
    return D


def _pack(pairs, c, p, device, dtype):
    """pairs: list of ((X, A), (Y, B)). Returns padded tensors and masks."""
    n = max(max(len(a[0]), len(b[0])) for a, b in pairs)
    Bn = len(pairs)
    D = np.zeros((Bn, n + 1, n + 1)); A = np.zeros((Bn, n, n)); B = np.zeros((Bn, n, n))
    M = np.zeros((Bn, n + 1, n + 1)); rx = np.zeros((Bn, n)); cy = np.zeros((Bn, n))
    for k, ((X, Ax), (Y, By)) in enumerate(pairs):
        nx_, ny_ = len(X), len(Y)
        Dk = _loc_cost(X, Y, c, p)
        D[k, :nx_, :ny_] = Dk[:nx_, :ny_]
        D[k, :nx_, n] = Dk[:nx_, ny_]
        D[k, n, :ny_] = Dk[nx_, :ny_]
        A[k, :nx_, :nx_] = Ax; B[k, :ny_, :ny_] = By
        M[k, :nx_, :ny_] = 1; M[k, :nx_, n] = 1; M[k, n, :ny_] = 1
        rx[k, :nx_] = 1; cy[k, :ny_] = 1
    t = lambda a: torch.as_tensor(a, device=device, dtype=dtype)
    return t(D), t(A), t(B), t(M), t(rx), t(cy), n


def _objective(W, D, A, B, lam, n):
    Wr = W[:, :n, :n]
    return (D * W).sum((1, 2)) + lam * (A @ Wr - Wr @ B).abs().sum((1, 2))


def _repair(W, M, rx, cy, n):
    """Make W exactly feasible: shrink the real block so that its row and column
    sums are <= 1, then put the rest of each row / column on the dummy."""
    W = W.clamp_min(0) * M
    Wr = W[:, :n, :n]
    Wr = Wr / Wr.sum(2, keepdim=True).clamp_min(1.0)
    Wr = Wr / Wr.sum(1, keepdim=True).clamp_min(1.0)
    out = torch.zeros_like(W)
    out[:, :n, :n] = Wr
    out[:, :n, n] = (1 - Wr.sum(2)) * rx
    out[:, n, :n] = (1 - Wr.sum(1)) * cy
    return out


@torch.no_grad()
def solve_batch(pairs, c=1.0, p=1, eps=1.0, iters=20000, tol=1e-3, check=64,
                device="cuda", dtype=torch.float32, return_info=False, compile=False, unroll=8,
                half=False):
    """Solve the LP for a list of ((X, A), (Y, B)) pairs. Returns graph GOSPA^p values.

    Stops a pair when its certified relative gap (UB - LB) / UB < tol, where
    UB = objective of the repaired (exactly feasible) primal iterate and
    LB = dual objective. LB is valid for any dual point because the constraints
    imply 0 <= W <= 1:  LB = sum(u) + sum(v) + sum_M min(0, D + K^T y).
    """
    lam = eps ** p / 2
    D, A, B, M, rx, cy, n = _pack(pairs, c, p, device, dtype)
    Bn = D.shape[0]
    Zmask = rx[:, :, None] * cy[:, None, :]
    v1 = lambda t: t.view(Bn, 1)
    v2 = lambda t: t.view(Bn, 1, 1)

    def KT(Z, u, v):   # adjoint of the linear operator K, applied to the duals
        G = torch.zeros_like(D)
        G[:, :n, :n] = A @ Z - Z @ B
        G[:, :n, :] -= u[:, :, None]
        G[:, :, :n] -= v[:, None, :]
        return G * M

    def Klin(W):       # K W = (edge mismatch, -row sums, -column sums)
        Wr = W[:, :n, :n]
        return (A @ Wr - Wr @ B) * Zmask, -W[:, :n, :].sum(2) * rx, -W[:, :, :n].sum(1) * cy

    # ||K|| per pair by power iteration on K^T K
    x = torch.rand_like(D) * M
    for _ in range(40):
        x = KT(*Klin(x))
        x = x / v2(x.norm(dim=(1, 2))).clamp_min(1e-30)
    L = v2(KT(*Klin(x)).norm(dim=(1, 2))).sqrt()
    eta = 0.95 / L
    # initial primal weight ||c|| / ||b|| (PDLP)
    w = v2((D * M).norm(dim=(1, 2)) / (rx.sum(1) + cy.sum(1)).sqrt())

    W = torch.zeros_like(D); W[:, :n, n] = rx; W[:, n, :n] = cy  # all nodes unassigned
    Z = torch.zeros(Bn, n, n, device=device, dtype=dtype)
    u = torch.zeros(Bn, n, device=device, dtype=dtype); v = torch.zeros_like(u)
    sW, sZ, su, sv = torch.zeros_like(W), torch.zeros_like(Z), torch.zeros_like(u), torch.zeros_like(v)
    cnt = torch.zeros(Bn, device=device, dtype=dtype)
    last = [W.clone(), Z.clone(), u.clone(), v.clone()]          # point of last restart
    err_last = torch.full((Bn,), float("inf"), device=device, dtype=dtype)
    err_prev = err_last.clone()
    UB = torch.full((Bn,), float("inf"), device=device, dtype=dtype)
    LB = torch.full((Bn,), -float("inf"), device=device, dtype=dtype)
    bnorm = 1 + (rx.sum(1) + cy.sum(1)).sqrt(); cnorm = 1 + (D * M).norm(dim=(1, 2))
    active = torch.ones(Bn, dtype=torch.bool, device=device)
    ids = torch.arange(Bn, device=device)
    outUB = torch.empty(Bn, device=device, dtype=dtype); outLB = torch.empty_like(outUB)

    def kkt(W, Z, u, v):
        _, r, s = Klin(W)
        r = (r + rx).norm(dim=1); s = (s + cy).norm(dim=1)
        red = D + KT(Z, u, v)
        dres = (red.clamp_max(0) * M).norm(dim=(1, 2))
        pobj = (D * W).sum((1, 2)) + lam * (Klin(W)[0]).abs().sum((1, 2))
        dobj = u.sum(1) + v.sum(1) + (red.clamp_max(0) * M).sum((1, 2))
        gap = (pobj - dobj).abs() / (1 + pobj.abs() + dobj.abs())
        return torch.sqrt(((r ** 2 + s ** 2) / bnorm ** 2) + (dres / cnorm) ** 2 + gap ** 2), dobj

    step = _get_steps(compile)
    Ah, Bh = (A.half(), B.half()) if half else (A, B)
    it = 0
    while it < iters:
        tau, sig = eta / w, eta * w
        for _ in range(check // unroll):
            W, Z, u, v, sW, sZ, su, sv = step(W, Z, u, v, sW, sZ, su, sv, D, Ah, Bh, M, rx, cy,
                                              tau, sig, lam, unroll)
        it += check
        cnt += check
        Wa, Za, ua, va = sW / v2(cnt), sZ / v2(cnt), su / v1(cnt), sv / v1(cnt)
        e_cur, lb_cur = kkt(W, Z, u, v)
        e_avg, lb_avg = kkt(Wa, Za, ua, va)
        LB = torch.maximum(LB, torch.maximum(lb_cur, lb_avg))
        for cand in (W, Wa):
            UB = torch.minimum(UB, _objective(_repair(cand, M, rx, cy, n), D, A, B, lam, n))
        # PDLP restart scheme: candidate = better of current / average
        use_avg = e_avg < e_cur
        e_c = torch.where(use_avg, e_avg, e_cur)
        rs = (e_c <= 0.2 * err_last) | ((e_c <= 0.8 * err_last) & (e_c > err_prev)) | (cnt >= 0.36 * it)
        rs &= active
        if rs.any():
            ua2, ra2 = v2(use_avg), v1(use_avg)
            cW = torch.where(ua2, Wa, W); cZ = torch.where(ua2, Za, Z)
            cu = torch.where(ra2, ua, u); cv = torch.where(ra2, va, v)
            # primal weight update from the movement since the last restart
            dx = (cW - last[0]).norm(dim=(1, 2))
            dy = torch.sqrt((cZ - last[1]).norm(dim=(1, 2)) ** 2 + (cu - last[2]).norm(dim=1) ** 2
                            + (cv - last[3]).norm(dim=1) ** 2)
            ok = rs & (dx > 1e-10) & (dy > 1e-10)
            w = torch.where(v2(ok), torch.exp(0.5 * torch.log(v2(dy / dx.clamp_min(1e-30))) + 0.5 * torch.log(w)), w)
            R, R1 = v2(rs), v1(rs)
            W = torch.where(R, cW, W); Z = torch.where(R, cZ, Z)
            u = torch.where(R1, cu, u); v = torch.where(R1, cv, v)
            last = [torch.where(R, W, last[0]), torch.where(R, Z, last[1]),
                    torch.where(R1, u, last[2]), torch.where(R1, v, last[3])]
            err_last = torch.where(rs, e_c, err_last)
            sW *= ~R; sZ *= ~R; su *= ~R1; sv *= ~R1; cnt *= ~rs
        err_prev = e_c
        active = (UB - LB) > tol * UB.abs().clamp_min(1e-12)
        if not active.all():
            # write out converged pairs and drop them from every per-pair tensor
            fin = ~active
            outUB[ids[fin]] = UB[fin]; outLB[ids[fin]] = LB[fin]
            if not active.any():
                break
            k = active
            ids = ids[k]
            D, A, B, M, rx, cy, Zmask = D[k], A[k], B[k], M[k], rx[k], cy[k], Zmask[k]
            Ah, Bh = Ah[k], Bh[k]
            eta, w, bnorm, cnorm = eta[k], w[k], bnorm[k], cnorm[k]
            W, Z, u, v, sW, sZ, su, sv, cnt = W[k], Z[k], u[k], v[k], sW[k], sZ[k], su[k], sv[k], cnt[k]
            last = [t[k] for t in last]
            err_last, err_prev, UB, LB = err_last[k], err_prev[k], UB[k], LB[k]
            Bn = int(k.sum())
            active = active[k]
    else:
        outUB[ids] = UB; outLB[ids] = LB
    gap = ((outUB - outLB) / outUB.abs().clamp_min(1e-12)).cpu().numpy()
    if return_info:
        return outUB.cpu().numpy(), dict(iters=it, gap=gap, LB=outLB.cpu().numpy())
    return outUB.cpu().numpy()


def pairwise_gpu(g1, g2=None, batch=256, sort=True, **kw):
    """Distance matrix (graph GOSPA^p, p=1 -> distance) between lists of (X, A).
    Pairs are sorted by size so that each batch has little padding."""
    sym = g2 is None
    g2 = g1 if sym else g2
    idx = [(i, j) for i in range(len(g1)) for j in range(len(g2)) if (not sym or j > i)]
    if sort:
        idx.sort(key=lambda ij: max(len(g1[ij[0]][0]), len(g2[ij[1]][0])))
    Dm = np.zeros((len(g1), len(g2)))
    for s in range(0, len(idx), batch):
        chunk = idx[s:s + batch]
        vals = solve_batch([(g1[i], g2[j]) for i, j in chunk], **kw)
        for (i, j), v in zip(chunk, vals):
            Dm[i, j] = v
            if sym:
                Dm[j, i] = v
    return Dm
