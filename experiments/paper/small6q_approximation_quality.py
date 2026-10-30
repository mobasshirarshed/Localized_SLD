from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS_ROOT = HERE.parent
PACKAGE_ROOT = EXPERIMENTS_ROOT.parent
SHARED_ROOT = EXPERIMENTS_ROOT / "shared"
sys.path.insert(0, str(SHARED_ROOT))
sys.path.insert(0, str(EXPERIMENTS_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT))

import small6q_no_shadow_metric_benchmark as bench
import small6q_rk_ablation as rk


def parse_ints(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def block_diagonal_reference(
    full_metric: np.ndarray,
    parameter_qubits: list[int],
    n: int,
) -> np.ndarray:
    out = np.zeros_like(full_metric)
    for q in range(n):
        rows = [j for j, parameter_qubit in enumerate(parameter_qubits) if parameter_qubit == q]
        out[np.ix_(rows, rows)] = full_metric[np.ix_(rows, rows)]
    return 0.5 * (out + out.T)


def relative_norm(a: np.ndarray, b: np.ndarray, denominator: np.ndarray) -> float:
    return float(
        np.linalg.norm(a - b, ord=2)
        / max(np.linalg.norm(denominator, ord=2), 1e-14)
    )


def mean_sem(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    sem = float(np.std(array, ddof=1) / math.sqrt(array.size)) if array.size > 1 else 0.0
    return mean, sem


def aggregate(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["radius"]), str(row["cutoff_label"]))].append(row)

    scalar_keys = (
        "cross_block_error",
        "localization_error",
        "score_error",
        "total_error",
        "direction_cosine",
        "direction_cosine_to_exact_local",
        "localization_min_eigenvalue",
        "score_min_eigenvalue",
    )
    summary = []
    for (radius, cutoff_label), subset in sorted(
        grouped.items(), key=lambda item: (item[0][0], int(item[1][0]["cutoff_order"]))
    ):
        record = {
            "radius": radius,
            "cutoff_label": cutoff_label,
            "cutoff_order": int(subset[0]["cutoff_order"]),
            "n_seeds": len(subset),
            "A_settings": int(subset[0]["A_settings"]),
            "B_settings": int(subset[0]["B_settings"]),
            "metric_settings_per_refresh": int(subset[0]["metric_settings_per_refresh"]),
        }
        for key in scalar_keys:
            record[f"{key}_mean"], record[f"{key}_sem"] = mean_sem(
                [float(row[key]) for row in subset]
            )
        summary.append(record)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(
    summary: list[dict],
    output: Path,
    noise: float,
    monochrome: bool,
    title: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "lines.linewidth": 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    radii = sorted({int(row["radius"]) for row in summary})
    cutoff_labels = ["1", "2", "3", "full"]
    cutoff_tick_labels = ["1", "2", "3", "complete"]
    x_cutoff = np.arange(len(cutoff_labels))
    styles = {
        0: {"color": "0.65" if monochrome else "#777777", "marker": "^", "linestyle": ":"},
        1: {"color": "0.35" if monochrome else "#D97904", "marker": "s", "linestyle": "--"},
        2: {"color": "black" if monochrome else "#2166AC", "marker": "o", "linestyle": "-"},
    }

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.95))

    full_rows = {
        int(row["radius"]): row
        for row in summary
        if row["cutoff_label"] == "full"
    }
    axes[0].errorbar(
        radii,
        [full_rows[r]["localization_error_mean"] for r in radii],
        yerr=[full_rows[r]["localization_error_sem"] for r in radii],
        color="black",
        marker="o",
        linestyle="-",
        capsize=2,
    )
    axes[0].set_xticks(radii)
    axes[0].set_xlabel(r"Physical radius $r$")
    axes[0].set_ylabel(
        r"$\|F_{\rm BD}^{\rm global}-F_{\rm blk}^{(r)}\|_{\rm op}"
        r"/\|F^{\rm SLD}\|_{\rm op}$"
    )
    axes[0].set_title("(a) Physical-localization residual")
    axes[0].set_ylim(bottom=0)

    for radius in radii:
        selected = {
            str(row["cutoff_label"]): row
            for row in summary
            if int(row["radius"]) == radius
        }
        rows = [selected[label] for label in cutoff_labels]
        axes[1].errorbar(
            x_cutoff,
            [row["score_error_mean"] for row in rows],
            yerr=[row["score_error_sem"] for row in rows],
            capsize=2,
            markersize=4.5,
            label=rf"$r={radius}$",
            **styles[radius],
        )
        axes[2].errorbar(
            x_cutoff,
            [row["metric_settings_per_refresh"] for row in rows],
            markersize=4.5,
            label=rf"$r={radius}$",
            **styles[radius],
        )

    axes[1].set_xticks(x_cutoff, cutoff_tick_labels)
    axes[1].set_xlabel(r"Score cutoff $k_S$")
    axes[1].set_ylabel(
        r"$\|F_{\rm blk}^{(r)}-F_{\rm blk}^{(r,k_S)}\|_{\rm op}"
        r"/\|F^{\rm SLD}\|_{\rm op}$"
    )
    axes[1].set_title("(b) Score-space residual")
    axes[1].set_ylim(bottom=-0.012)

    axes[2].set_xticks(x_cutoff, cutoff_tick_labels)
    axes[2].set_xlabel(r"Score cutoff $k_S$")
    axes[2].set_ylabel("Settings per metric refresh")
    axes[2].set_title("(c) Acquisition schedule")
    axes[2].set_yscale("log")
    axes[2].set_yticks([300, 1000, 3000, 10000])
    axes[2].set_yticklabels(["300", "1,000", "3,000", "10,000"])
    axes[2].set_ylim(250, 15000)

    for ax in axes:
        ax.grid(axis="y", color="0.87", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle(
        title
        if title is not None
        else rf"Exact population geometry: $n=6$, $d=4$, $\eta={noise:g}$",
        fontsize=9,
        y=0.995,
    )
    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.28, top=0.83, wspace=0.38)
    suffix = "_bw" if monochrome else ""
    fig.savefig(output.with_name(output.name + suffix).with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_name(output.name + suffix).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_baseline_comparison(
    summary_path: Path,
    output: Path,
    monochrome: bool,
    xlabel: str = r"Noise rate $\eta$",
) -> None:

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ("local_sld", "wa_qng", "koczor_hs")
    labels = {
        "local_sld": "Block-local SLD-QNG",
        "wa_qng": "WA-QNG",
        "koczor_hs": "Koczor HS-QNG",
    }
    styles = {
        "local_sld": {"color": "black" if monochrome else "#2166AC", "marker": "o", "linestyle": "-"},
        "wa_qng": {"color": "0.35" if monochrome else "#D97904", "marker": "s", "linestyle": "--"},
        "koczor_hs": {"color": "0.65" if monochrome else "#238443", "marker": "^", "linestyle": ":"},
    }
    grouped: dict[str, list[dict]] = defaultdict(list)
    with summary_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] in methods:
                grouped[row["method"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: float(row["noise"]))

    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "lines.linewidth": 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.9))
    reference_style = {
        "color": "black",
        "linestyle": (0, (5, 2)),
        "linewidth": 1.2,
    }
    axes[0].axhline(0.0, label="Full SLD", **reference_style)
    axes[1].axhline(1.0, **reference_style)
    for method in methods:
        rows = grouped[method]
        x = [1.0e3 * float(row["noise"]) for row in rows]
        axes[0].errorbar(
            x,
            [float(row["rel_op_mean"]) for row in rows],
            yerr=[float(row["rel_op_sem"]) for row in rows],
            capsize=2,
            markersize=4.5,
            label=labels[method],
            **styles[method],
        )

        axes[1].errorbar(
            x,
            [float(row["direction_cos_mean"]) for row in rows],
            yerr=[float(row["direction_cos_sem"]) for row in rows],
            capsize=2,
            markersize=4.5,
            label=labels[method],
            **styles[method],
        )

    # Use the evaluated noise rates as ticks.  In particular, the
    # eta=5e-4 point is otherwise hidden by Matplotlib's automatic ticks.
    noise_ticks = sorted(
        {
            1.0e3 * float(row["noise"])
            for rows in grouped.values()
            for row in rows
        }
    )
    noise_ticklabels = [
        f"{value:g}"
        for value in noise_ticks
    ]

    axes[0].set_title("(a) Metric approximation")
    axes[0].set_ylabel(r"$\|F-F^{\rm SLD}\|_{\rm op}/\|F^{\rm SLD}\|_{\rm op}$")
    axes[0].set_ylim(bottom=-0.025)
    axes[1].set_title("(b) Update-direction agreement")
    axes[1].set_ylabel("Cosine with full-SLD direction")
    axes[1].set_ylim(0.79, 1.005)
    for ax in axes:
        ax.set_xlabel(xlabel + r" ($\times 10^{-3}$)")
        ax.set_xticks(noise_ticks, labels=noise_ticklabels)
        ax.grid(axis="y", color="0.87", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(left=0.11, right=0.995, bottom=0.28, top=0.90, wspace=0.34)
    suffix = "_bw" if monochrome else ""
    fig.savefig(output.with_name(output.name + suffix).with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_name(output.name + suffix).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-wires", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.005)
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--radii", default="0,1,2")
    parser.add_argument("--cutoffs", default="1,2,3")
    parser.add_argument("--mu", type=float, default=0.1)
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=Path("small6q_no_shadow_10seed_results/summary.csv"),
    )
    parser.add_argument("--out-dir", default="small6q_approximation_quality_results")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.n_wires > 6:
        raise SystemExit("The exact dense reference is restricted to n <= 6.")
    seeds = parse_ints(args.seeds)
    radii = parse_ints(args.radii)
    cutoffs = parse_ints(args.cutoffs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        summary = json.loads((out / "summary.json").read_text())
        plot(summary, out / "locality_score_hierarchy", args.noise, monochrome=False)
        plot(summary, out / "locality_score_hierarchy", args.noise, monochrome=True)
        if args.baseline_summary.exists():
            plot_baseline_comparison(
                args.baseline_summary,
                out / "baseline_approximation_quality",
                monochrome=False,
            )
            plot_baseline_comparison(
                args.baseline_summary,
                out / "baseline_approximation_quality",
                monochrome=True,
            )
        print(f"rendered plots from {out.resolve()}")
        return

    gates = bench.MIXED.build_hea_gates(args.n_wires, args.depth, "chain")
    parameter_qubits = bench.parameter_qubits(gates)
    p = len(parameter_qubits)
    hamiltonian = bench.LOCAL.heisenberg_matrix(bench.MIXED, args.n_wires)

    setting_counts = {}
    for radius in radii:
        for label, cutoff in [(str(value), value) for value in cutoffs] + [("full", None)]:
            setting_counts[(radius, label)] = rk.independent_block_settings(
                n=args.n_wires,
                depth=args.depth,
                radius=radius,
                k=cutoff,
            )

    raw = []
    for seed in seeds:
        theta = np.random.default_rng(seed).uniform(-args.theta_scale, args.theta_scale, size=p)
        rho = bench.MIXED.simulate_rho(
            args.n_wires,
            gates,
            theta,
            lmin=args.noise,
            noise_model="local_complete",
            noise_scope="gate_local",
        )
        tangents = bench.MIXED.exact_tangents_param_shift(
            args.n_wires,
            gates,
            theta,
            lmin=args.noise,
            noise_model="local_complete",
            noise_scope="gate_local",
        )
        gradient = bench.LOCAL.gradient_from_tangents(hamiltonian, tangents)
        full_sld = bench.MIXED.sld_qfim_exact(
            rho, tangents, denom_cutoff=args.denom_cutoff
        )
        global_bd = block_diagonal_reference(full_sld, parameter_qubits, args.n_wires)
        full_norm = max(np.linalg.norm(full_sld, ord=2), 1e-14)
        full_direction = bench.regularized_direction(full_sld, gradient, args.mu)
        cross_error = float(np.linalg.norm(full_sld - global_bd, ord=2) / full_norm)

        for radius in radii:
            exact_local = rk.block_local_score_metric(
                rho,
                tangents,
                parameter_qubits,
                n=args.n_wires,
                radius=radius,
                k=None,
                denom_cutoff=args.denom_cutoff,
            )
            exact_local_direction = bench.regularized_direction(
                exact_local, gradient, args.mu
            )
            localization_difference = global_bd - exact_local
            localization_error = float(
                np.linalg.norm(localization_difference, ord=2) / full_norm
            )
            localization_min = float(
                np.min(np.linalg.eigvalsh(0.5 * (localization_difference + localization_difference.T)))
            )

            metrics = {"full": exact_local}
            for cutoff in cutoffs:
                metrics[str(cutoff)] = rk.block_local_score_metric(
                    rho,
                    tangents,
                    parameter_qubits,
                    n=args.n_wires,
                    radius=radius,
                    k=cutoff,
                    denom_cutoff=args.denom_cutoff,
                )

            for cutoff_order, label in enumerate(
                [str(value) for value in cutoffs] + ["full"], start=1
            ):
                metric = metrics[label]
                score_difference = exact_local - metric
                score_min = float(
                    np.min(np.linalg.eigvalsh(0.5 * (score_difference + score_difference.T)))
                )
                direction = bench.regularized_direction(metric, gradient, args.mu)
                a_settings, b_settings, total_settings = setting_counts[(radius, label)]
                raw.append(
                    {
                        "seed": seed,
                        "radius": radius,
                        "cutoff_label": label,
                        "cutoff_order": cutoff_order,
                        "cross_block_error": cross_error,
                        "localization_error": localization_error,
                        "score_error": float(np.linalg.norm(score_difference, ord=2) / full_norm),
                        "total_error": relative_norm(metric, full_sld, full_sld),
                        "direction_cosine": bench.cosine(direction, full_direction),
                        "direction_cosine_to_exact_local": bench.cosine(
                            direction, exact_local_direction
                        ),
                        "localization_min_eigenvalue": localization_min,
                        "score_min_eigenvalue": score_min,
                        "A_settings": a_settings,
                        "B_settings": b_settings,
                        "metric_settings_per_refresh": total_settings,
                    }
                )
        print(f"completed seed={seed}", flush=True)

    summary = aggregate(raw)
    write_csv(out / "raw_records.csv", raw)
    write_csv(out / "summary.csv", summary)
    (out / "raw_records.json").write_text(json.dumps(raw, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "metadata.json").write_text(
        json.dumps(
            {
                **{
                    key: (str(value) if isinstance(value, Path) else value)
                    for key, value in vars(args).items()
                },
                "seeds": seeds,
                "radii": radii,
                "cutoffs": cutoffs,
                "finite_shots": False,
                "reference": "exact global mixed-state SLD-QFIM",
                "normalization": "all residual operator norms divided by ||F_SLD||_op",
            },
            indent=2,
        )
    )
    plot(summary, out / "locality_score_hierarchy", args.noise, monochrome=False)
    plot(summary, out / "locality_score_hierarchy", args.noise, monochrome=True)
    if args.baseline_summary.exists():
        plot_baseline_comparison(
            args.baseline_summary,
            out / "baseline_approximation_quality",
            monochrome=False,
        )
        plot_baseline_comparison(
            args.baseline_summary,
            out / "baseline_approximation_quality",
            monochrome=True,
        )

    minimum_localization = min(row["localization_min_eigenvalue"] for row in raw)
    minimum_score = min(row["score_min_eigenvalue"] for row in raw)
    print(f"minimum localization residual eigenvalue: {minimum_localization:.3e}")
    print(f"minimum score residual eigenvalue: {minimum_score:.3e}")
    print(f"wrote {out.resolve()}")


if __name__ == "__main__":
    main()
