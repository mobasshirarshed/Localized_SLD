from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
METHODS = ("block_sld", "block_local_hs")
LABELS = {
    "block_sld": "Block-local SLD-QNG (ours)",
    "block_local_hs": "Matched block-local HS",
}
STYLES = {
    "block_sld": {"color": "#2166AC", "linestyle": "-"},
    "block_local_hs": {"color": "#8C510A", "linestyle": "--"},
}
# Two-sided 95% Student-t multiplier for ten independent seeds (9 d.f.).
T95_DF9 = 2.2621571627409915


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "small6q_sld_local_hs_finite_ablation_results",
    )
    args = parser.parse_args()
    results = args.results_dir.resolve()
    values: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for path in sorted(results.glob("seed_*/block_local_sld_12q_raw.json")):
        payload = json.loads(path.read_text())
        for row in payload["records"]:
            if row["method"] in METHODS:
                values[(str(row["method"]), int(row["step"]))].append(row)

    rows: list[dict] = []
    for method in METHODS:
        steps = sorted(step for candidate, step in values if candidate == method)
        for step in steps:
            subset = values[(method, step)]
            energies = np.asarray([float(row["energy"]) for row in subset])
            shots = np.asarray(
                [float(row["cumulative_executed_shots"]) for row in subset]
            )
            sem = float(energies.std(ddof=1) / math.sqrt(energies.size))
            rows.append(
                {
                    "method": method,
                    "step": step,
                    "n_seeds": energies.size,
                    "cumulative_executed_shots": float(shots.mean()),
                    "mean_energy": float(energies.mean()),
                    "energy_sem": sem,
                    "energy_ci95_halfwidth": T95_DF9 * sem,
                }
            )

    with (results / "trajectory_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "lines.linewidth": 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axis = plt.subplots(figsize=(4.8, 3.1))
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        x = np.asarray([row["cumulative_executed_shots"] for row in selected]) / 1e6
        mean = np.asarray([row["mean_energy"] for row in selected])
        ci = np.asarray([row["energy_ci95_halfwidth"] for row in selected])
        steps = np.asarray([row["step"] for row in selected])
        axis.plot(x, mean, label=LABELS[method], **STYLES[method])
        axis.fill_between(
            x,
            mean - ci,
            mean + ci,
            color=STYLES[method]["color"],
            alpha=0.13,
            linewidth=0,
        )
        refresh = (steps >= 1) & ((steps - 1) % 10 == 0)
        axis.plot(
            x[refresh],
            mean[refresh],
            linestyle="none",
            marker="D",
            markersize=3.5,
            markerfacecolor="white",
            markeredgecolor=STYLES[method]["color"],
            markeredgewidth=0.9,
        )

    axis.set_xlabel("Cumulative circuit shots (millions)")
    axis.set_ylabel("Energy")
    axis.grid(alpha=0.22)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(results / "finite_shot_sld_vs_local_hs.pdf", bbox_inches="tight")
    fig.savefig(
        results / "finite_shot_sld_vs_local_hs.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("selected aggregate values (mean +/- 95% CI)")
    for step in (10, 50, 100):
        print(f"step={step}")
        for method in METHODS:
            row = next(
                item
                for item in rows
                if item["method"] == method and int(item["step"]) == step
            )
            print(
                f"  {method:>16}: {row['mean_energy']:.4f} "
                f"+/- {row['energy_ci95_halfwidth']:.4f}"
            )


if __name__ == "__main__":
    main()
