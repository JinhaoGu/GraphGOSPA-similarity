"""Summarise an epsilon sweep: one figure and one Markdown table.

Run run_regression.py once per epsilon (with --allow-indefinite and
--out-dir results/sweep), then:
    python scripts/plot_epsilon_sweep.py results/sweep docs/epsilon_sweep.png [backend]
"""

import json
import sys

import numpy as np
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = "#257de0"        # categorical slot 1
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
INDEFINITE = "#f0f0f0"    # band for epsilons that are not of negative type
NEG_TYPE_TOL = 1e-10
NLPD_CAP = 2.0            # NLPD axis limit; larger values are marked at the top


def load(folder, backend):
    rows = defaultdict(dict)  # dataset -> eps -> record
    for f in sorted(Path(folder).glob(f"*_{backend}_eps*.json")):
        if f.name.startswith("."):
            continue
        r = json.loads(f.read_text())
        a = r["args"]
        if len(a["epsilon"]) != 1:
            continue
        eps = a["epsilon"][0]
        violation = next(iter(r["negative_type_violation"].values()))
        rows[a["dataset"]][eps] = {"violation": violation, **r["summary"],
                                   "n": len(r["splits"]), "splits": r["splits"]}
    return rows


def main(folder, out_png, backend="gpytorch"):
    rows = load(folder, backend)
    datasets = [d for d in ("ESOL", "FreeSolv", "Photoswitch", "Lipophilicity") if d in rows]
    fig, axes = plt.subplots(2, len(datasets), figsize=(3.6 * len(datasets), 5.4),
                             squeeze=False, constrained_layout=True)
    for col, name in enumerate(datasets):
        eps = sorted(rows[name])
        rec = [rows[name][e] for e in eps]
        bad = [e for e, r in zip(eps, rec) if r["violation"] > NEG_TYPE_TOL]
        for row, metric, label in [(0, "rmse", "RMSE"), (1, "nlpd", "NLPD")]:
            ax = axes[row][col]
            m = [r[metric][0] for r in rec]
            s = [r[metric][1] for r in rec]
            if bad:
                ax.axvspan(min(bad) - 0.1, max(eps) + 0.1, color=INDEFINITE, zorder=0, lw=0)
            shown = [min(v, NLPD_CAP) if metric == "nlpd" else v for v in m]
            ax.fill_between(eps, [a - b for a, b in zip(shown, s)], [a + b for a, b in zip(shown, s)],
                            color=SERIES, alpha=0.18, lw=0, zorder=1)
            ax.plot(eps, shown, color=SERIES, lw=2, marker="o", ms=5, zorder=2,
                    markeredgecolor="white", markeredgewidth=1)
            if metric == "nlpd":
                for e, v in zip(eps, m):
                    if v > NLPD_CAP:
                        ax.annotate(f"{v:.0f}" if v < 1e3 else f"{v:.0e}", (e, NLPD_CAP),
                                    textcoords="offset points", xytext=(0, 4), ha="center",
                                    fontsize=7, color=TEXT_2)
                top = max(shown) + 0.15 * (max(shown) - min(shown) + 1e-9)
                ax.set_ylim(min(0, min(shown)) - 0.05, top + 0.15)
            ax.set_xlim(min(eps) - 0.1, max(eps) + 0.1)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=TEXT_2, labelsize=8)
            if row == 0:
                ax.set_title(name, color=TEXT, fontsize=11)
            if col == 0:
                ax.set_ylabel(label, color=TEXT_2)
            if row == 1:
                ax.set_xlabel(r"$\epsilon$", color=TEXT_2)
            if bad and row == 0:
                ax.text(max(eps) + 0.08, 0.97, "not negative type", transform=ax.get_xaxis_transform(),
                        va="top", ha="right", fontsize=7, color=TEXT_2)
    fig.savefig(out_png, dpi=160, facecolor="white")
    print(f"wrote {out_png}")

    # Markdown table (the same numbers as the figure)
    for name in datasets:
        print(f"\n**{name}**\n")
        print("| $\\epsilon$ | Negative type | RMSE | NLPD | splits |")
        print("|---:|:---:|---:|---:|---:|")
        for e in sorted(rows[name]):
            r = rows[name][e]
            ok = "yes" if r["violation"] <= NEG_TYPE_TOL else f"no ({r['violation']:.0e})"
            nlpd = f"{r['nlpd'][0]:.3f} ± {r['nlpd'][1]:.3f}" if r["nlpd"][0] < 100 else f"{r['nlpd'][0]:.3g}"
            print(f"| {e:g} | {ok} | {r['rmse'][0]:.3f} ± {r['rmse'][1]:.3f} | {nlpd} | {r['n']} |")
        print(select_by_lml(rows[name]))


def select_by_lml(by_eps):
    """Per split, the negative-type epsilon with the highest training log marginal likelihood."""
    ok = [e for e, r in by_eps.items() if r["violation"] <= NEG_TYPE_TOL]
    picks, rmse, nlpd = [], [], []
    for k in range(min(len(by_eps[e]["splits"]) for e in ok)):
        best = max(ok, key=lambda e: by_eps[e]["splits"][k]["lml"])
        picks.append(best)
        rmse.append(by_eps[best]["splits"][k]["rmse"])
        nlpd.append(by_eps[best]["splits"][k]["nlpd"])
    se = lambda v: np.std(v) / np.sqrt(len(v))  # noqa: E731
    chosen = ", ".join(f"{e:g}×{picks.count(e)}" for e in sorted(set(picks)))
    return (f"| selected by LML | — | {np.mean(rmse):.3f} ± {se(rmse):.3f} | "
            f"{np.mean(nlpd):.3f} ± {se(nlpd):.3f} | {len(picks)} (ε: {chosen}) |")


if __name__ == "__main__":
    main(*sys.argv[1:])
