"""Molecular property prediction with the graph GOSPA GP.

Example:
    python scripts/run_regression.py --dataset FreeSolv --backend gpytorch \
        --epsilon 0.4 0.8 1.2 --n-splits 20

The distance matrix of every epsilon is computed once and cached in
--cache-dir. Only epsilons whose distance matrix (raised to the power p') is
of negative type are used, because then the similarity is positive
semidefinite for every lengthscale; --allow-indefinite keeps all of them. For
each random 80/20 split, the GP is fitted with every epsilon and the one with
the highest training log marginal likelihood is used to predict the test set.
Fits whose covariance matrix is not positive definite are discarded. The script prints mean +- standard error over the splits
and writes every split to a JSON file in --out-dir.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from graphgospa_gp import (DATASETS, NotPositiveDefiniteError, cached_pairwise_distances,
                           load_dataset, molecules_to_graphs, negative_type_violation)

# Relative negative eigenvalue mass below which a distance matrix counts as
# negative type (round-off level for double precision eigenvalues).
# Largest negative-type violation accepted. The PDHG solver's small errors
# (relative tol on each distance) give violations of about 1e-8 to 1e-7 where
# the exact matrix has 1e-17, so it gets a looser threshold; non-negative-type
# epsilons have violations of 1e-5 and more.
NEGATIVE_TYPE_TOL = {"highs": 1e-10, "pdhg": 1e-6}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="FreeSolv")
    ap.add_argument("--backend", choices=["torch", "gpytorch", "gpflow"], default="gpytorch")
    ap.add_argument("--c", type=float, default=3.0, help="graph GOSPA node cost c")
    ap.add_argument("--p", type=float, default=2.0, help="graph GOSPA order p")
    ap.add_argument("--epsilon", type=float, nargs="+", default=[1.0],
                    help="edge cost(s); with several values the best is chosen per split")
    ap.add_argument("--power", type=float, default=1.0, help="p' in exp(-d^p' / lengthscale)")
    ap.add_argument("--n-splits", type=int, default=20)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--allow-indefinite", action="store_true",
                    help="also use epsilons whose distance matrix is not of negative type")
    ap.add_argument("--optimizer", choices=["lbfgs", "adam"], default="lbfgs")
    ap.add_argument("--solver", choices=["highs", "pdhg"], default="highs",
                    help="highs: exact LP on CPU; pdhg: batched GPU solver")
    ap.add_argument("--tol", type=float, default=1e-3, help="relative gap for --solver pdhg")
    ap.add_argument("--n-jobs", type=int, default=-1, help="processes for --solver highs")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out-dir", default="results")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.backend == "gpflow":
        from graphgospa_gp.gpflow_gp import GraphGOSPAGP
    elif args.backend == "gpytorch":
        from graphgospa_gp.gpytorch_gp import GraphGOSPAGP
    else:
        from graphgospa_gp.torch_gp import GraphGOSPAGP

    smiles, y = load_dataset(args.dataset)
    graphs = molecules_to_graphs(smiles, c=args.c)
    print(f"{args.dataset}: {len(smiles)} molecules")

    distances, violations = {}, {}
    for eps in args.epsilon:
        tag = "" if args.solver == "highs" else f"_pdhg{args.tol:g}"
        path = Path(args.cache_dir) / f"{args.dataset}_c{args.c:g}_p{args.p:g}_eps{eps:g}{tag}.npy"
        t0 = time.time()
        distances[eps] = cached_pairwise_distances(path, graphs, c=args.c, p=args.p,
                                                   epsilon=eps, solver=args.solver,
                                                   tol=args.tol, n_jobs=args.n_jobs,
                                                   compile=args.solver == "pdhg")
        violation = negative_type_violation(distances[eps] ** args.power)
        violations[eps] = violation
        print(f"distances eps={eps:g}: {time.time() - t0:.1f} s ({path}), "
              f"negative-type violation {violation:.1e}")
        if violation > NEGATIVE_TYPE_TOL[args.solver] and not args.allow_indefinite:
            print(f"  eps={eps:g} skipped: the similarity can be indefinite")
            del distances[eps]
    if not distances:
        raise SystemExit("no epsilon left; use smaller values or --allow-indefinite")

    splits = []
    for seed in range(args.n_splits):
        train, test = train_test_split(np.arange(len(y)), test_size=args.test_size,
                                       random_state=seed)
        fits = {}
        for eps, D in distances.items():
            try:
                fits[eps] = GraphGOSPAGP(D, power=args.power,
                                         optimizer=args.optimizer).fit(train, y[train])
            except NotPositiveDefiniteError:
                print(f"split {seed:2d}: eps={eps:g} discarded (not positive definite)")
        if not fits:
            print(f"split {seed:2d}: no valid fit")
            continue
        eps, gp = max(fits.items(), key=lambda kv: kv[1].log_marginal_likelihood())
        mean, _ = gp.predict(test)
        err = mean - y[test]
        row = {"seed": seed, "epsilon": eps,
               "rmse": float(np.sqrt(np.mean(err ** 2))),
               "mae": float(np.mean(np.abs(err))),
               "r2": float(1 - np.sum(err ** 2) / np.sum((y[test] - y[test].mean()) ** 2)),
               "nlpd": gp.nlpd(test, y[test]),
               "lml": gp.log_marginal_likelihood(),
               **gp.hyperparameters()}
        splits.append(row)
        print(f"split {seed:2d}: eps={eps:g} RMSE={row['rmse']:.3f} MAE={row['mae']:.3f} "
              f"R2={row['r2']:.3f} NLPD={row['nlpd']:.3f}")

    summary = {}
    for key in ("rmse", "mae", "r2", "nlpd"):
        v = np.array([s[key] for s in splits])
        summary[key] = [float(v.mean()), float(v.std(ddof=0) / np.sqrt(len(v)))]
    print("mean +- s.e.: " + "  ".join(f"{k.upper()} {m:.3f} +- {s:.3f}"
                                       for k, (m, s) in summary.items()))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eps_tag = "-".join(f"{e:g}" for e in args.epsilon)
    tag = "" if args.solver == "highs" else f"_pdhg{args.tol:g}"
    name = out / f"{args.dataset}_{args.backend}_eps{eps_tag}{tag}.json"
    name.write_text(json.dumps({"args": vars(args), "negative_type_violation": violations,
                                "summary": summary, "splits": splits},
                               indent=1))
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
