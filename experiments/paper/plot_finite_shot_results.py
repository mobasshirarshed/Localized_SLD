from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t


COLORS = {
    "sgd": "#7570b3",
    "adam": "#d33682",
    "block_sld": "#1769aa",
    "block_local_hs": "#8c510a",
    "wa_qng_shadow": "#c4521a",
    "wa_qng_shared": "#c4521a",
    "koczor_hs": "#238443",
}
LABELS = {
    "sgd": "SGD",
    "adam": "Adam",
    "block_sld": "Block-local SLD-QNG",
    "block_local_hs": "Matched block-local HS",
    "wa_qng_shadow": "WA-QNG (shadow)",
    "wa_qng_shared": "WA-QNG (shared)",
    "koczor_hs": "Koczor HS-QNG",
}
LINESTYLES = {
    "sgd": (0, (5, 1)),
    "adam": "--",
    "block_sld": "-",
    "block_local_hs": "-.",
    "wa_qng_shadow": (0, (10, 3)),
    "wa_qng_shared": (0, (10, 3)),
    "koczor_hs": ":",
}
METHOD_ORDER = (
    "sgd",
    "adam",
    "block_sld",
    "block_local_hs",
    "wa_qng_shadow",
    "wa_qng_shared",
    "koczor_hs",
)
METRIC_METHODS = {
    "block_sld", "block_local_hs", "wa_qng_shadow", "wa_qng_shared", "koczor_hs"
}


def load_records(root: Path) -> pd.DataFrame:
    paths = sorted(root.rglob("result.json"))
    paths += sorted(root.rglob("block_local_sld_12q_raw.json"))
    rows: list[dict] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        payload = json.loads(path.read_text())
        args = payload.get("args", {})
        seed = int(args.get("seed", -1))
        for record in payload["records"]:
            if "cumulative_executed_shots" not in record:
                continue
            rows.append(
                {
                    "source": str(path),
                    "seed": seed,
                    "method": str(record["method"]),
                    "step": int(record["step"]),
                    "energy": float(record["energy"]),
                    "cumulative_executed_shots": int(record["cumulative_executed_shots"]),
                }
            )
    if not rows:
        raise RuntimeError(f"No finite-shot result JSON files found under {root}")
    frame = pd.DataFrame(rows).drop_duplicates(["seed", "method", "step"], keep="last")
    return frame.sort_values(["method", "seed", "step"])


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    summary = (
        raw.groupby(["method", "step"], sort=True)
        .agg(
            cumulative_executed_shots=("cumulative_executed_shots", "mean"),
            mean_energy=("energy", "mean"),
            energy_sd=("energy", "std"),
            n_seeds=("energy", "count"),
        )
        .reset_index()
    )
    sem = summary["energy_sd"].fillna(0.0) / np.sqrt(summary["n_seeds"])
    multiplier = np.asarray(
        [t.ppf(0.975, count - 1) if count > 1 else 0.0 for count in summary["n_seeds"]]
    )
    summary["energy_ci95_halfwidth"] = multiplier * sem
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--methods", default="")
    parser.add_argument("--refresh", type=int, default=10)
    parser.add_argument("--output-prefix", default="finite_shot_convergence")
    args = parser.parse_args()

    root = args.results_dir.resolve()
    raw = load_records(root)
    if args.methods:
        methods = [value.strip() for value in args.methods.split(",") if value.strip()]
        raw = raw[raw["method"].isin(methods)]
    else:
        available = set(raw["method"].unique())
        methods = [method for method in METHOD_ORDER if method in available]
        methods.extend(sorted(available - set(methods)))
    if raw.empty:
        raise RuntimeError("No records remain after method filtering")

    summary = summarize(raw)
    raw.to_csv(root / f"{args.output_prefix}_raw.csv", index=False)
    summary.to_csv(root / f"{args.output_prefix}_summary.csv", index=False)
    common_budget = min(
        summary.loc[summary["method"] == method, "cumulative_executed_shots"].max()
        for method in methods
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for method in methods:
        data = summary[summary["method"] == method].sort_values("step")
        step = data["step"].to_numpy()
        shots = data["cumulative_executed_shots"].to_numpy()
        mean = data["mean_energy"].to_numpy()
        ci = data["energy_ci95_halfwidth"].to_numpy()
        color = COLORS.get(method)
        label = LABELS.get(method, method)
        linestyle = LINESTYLES.get(method, "-")
        keep_shots = shots <= common_budget + 1e-9
        axes[0].plot(
            step, mean, color=color, linestyle=linestyle, linewidth=1.5, label=label
        )
        axes[0].fill_between(step, mean - ci, mean + ci, color=color, alpha=0.14, linewidth=0)
        axes[1].plot(
            shots[keep_shots] / 1e6,
            mean[keep_shots],
            color=color,
            linestyle=linestyle,
            linewidth=1.5,
            label=label,
        )
        axes[1].fill_between(
            shots[keep_shots] / 1e6,
            (mean - ci)[keep_shots],
            (mean + ci)[keep_shots],
            color=color,
            alpha=0.14,
            linewidth=0,
        )
        if method in METRIC_METHODS:
            refresh = (step >= 1) & ((step - 1) % args.refresh == 0)
            axes[0].plot(
                step[refresh], mean[refresh], linestyle="none", marker="D",
                markersize=3, markerfacecolor="white", markeredgecolor=color,
            )
            selected = refresh & keep_shots
            axes[1].plot(
                shots[selected] / 1e6, mean[selected], linestyle="none", marker="D",
                markersize=3, markerfacecolor="white", markeredgecolor=color,
            )

    axes[0].set_xlabel("Iteration")
    axes[1].set_xlabel("Cumulative circuit shots (millions)")
    axes[0].set_ylabel("Energy")
    for axis in axes:
        axis.grid(alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(5, len(methods)),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(root / f"{args.output_prefix}.pdf", bbox_inches="tight")
    fig.savefig(root / f"{args.output_prefix}.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"common budget: {int(common_budget)} circuit shots")


if __name__ == "__main__":
    main()
