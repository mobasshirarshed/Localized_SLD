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
PAPER_ROOT = EXPERIMENTS_ROOT / "paper"
SHARED_ROOT = EXPERIMENTS_ROOT / "shared"
sys.path.insert(0, str(SHARED_ROOT))
sys.path.insert(0, str(EXPERIMENTS_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(PAPER_ROOT))

import small6q_100iter_cumulative as cumulative
import small6q_approximation_quality as quality
import small6q_no_shadow_metric_benchmark as bench
import small6q_rk_ablation as hierarchy


def parse_ints(text: str) -> list[int]:
    return [int(value) for value in text.split(",") if value.strip()]


def parse_floats(text: str) -> list[float]:
    return [float(value) for value in text.split(",") if value.strip()]


def projected_global_metric(
    tangents: list[np.ndarray],
    parameter_qubits: list[int],
    *,
    n: int,
    means: dict,
    basis: list,
    matrices: list[np.ndarray],
) -> tuple[np.ndarray, int]:
    gram = hierarchy.runner.A_from_means(basis, means)
    response = np.asarray(
        [
            [float(np.real(np.trace(tangent @ matrix))) for matrix in matrices]
            for tangent in tangents
        ]
    )
    projected = hierarchy.runner.metric_from_AB(gram, response, gamma=0.0)
    return quality.block_diagonal_reference(projected, parameter_qubits, n), len(basis)


def mean_sem(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    sem = array.std(ddof=1) / math.sqrt(array.size) if array.size > 1 else 0.0
    return float(array.mean()), float(sem)


def summarize(records: list[dict]) -> list[dict]:
    groups: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for record in records:
        groups[(float(record["noise"]), str(record["cutoff"]))].append(record)

    rows = []
    order = {"1": 1, "2": 2, "3": 3, "full": 4}
    for (noise, cutoff), group in sorted(
        groups.items(), key=lambda item: (item[0][0], order[item[0][1]])
    ):
        row = {
            "noise": noise,
            "cutoff": cutoff,
            "score_dimension": int(group[0]["score_dimension"]),
            "n_seeds": len(group),
        }
        for name in (
            "score_residual",
            "total_error",
            "cosine_to_block_diagonal_sld",
            "cosine_to_full_sld",
            "cross_block_error",
            "score_min_eigenvalue",
        ):
            row[f"{name}_mean"], row[f"{name}_sem"] = mean_sem(
                [float(record[name]) for record in group]
            )
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    styles = {
        0.0005: ("#1769aa", "o"),
        0.002: ("#7570b3", "s"),
        0.005: ("#c4521a", "D"),
    }
    labels = ["1", "2", "3", "full"]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for noise in sorted({float(row["noise"]) for row in rows}):
        selected = [row for row in rows if float(row["noise"]) == noise]
        color, marker = styles.get(noise, (None, "o"))
        common = dict(color=color, marker=marker, linewidth=1.4, markersize=4, capsize=2)
        axes[0].errorbar(
            x,
            [row["score_residual_mean"] for row in selected],
            yerr=[row["score_residual_sem"] for row in selected],
            label=rf"$\eta={noise:g}$",
            **common,
        )
        axes[1].errorbar(
            x,
            [row["total_error_mean"] for row in selected],
            yerr=[row["total_error_sem"] for row in selected],
            **common,
        )
        axes[2].errorbar(
            x,
            [row["cosine_to_full_sld_mean"] for row in selected],
            yerr=[row["cosine_to_full_sld_sem"] for row in selected],
            **common,
        )

    axes[0].set_title("(a) Score residual")
    axes[0].set_ylabel("Relative score residual")
    axes[0].set_ylim(-0.01, 0.49)
    axes[1].set_title("(b) Total metric error")
    axes[1].set_ylabel("Relative operator-norm error")
    axes[1].set_ylim(-0.01, 0.55)
    axes[2].set_title("(c) Update agreement")
    axes[2].set_ylabel("Cosine with full-SLD direction")
    axes[2].set_ylim(0.79, 1.01)
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.set_xlabel(r"Score cutoff $k_S$")
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.18, 1, 1), w_pad=1.2)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=350, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--noises", default="0.0005,0.002,0.005")
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--cutoffs", default="1,2,3")
    parser.add_argument("--mu", type=float, default=0.1)
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument("--out-dir", default="small6q_alltoall_score_ablation_results")
    args = parser.parse_args()

    if args.n != 6:
        raise SystemExit("This dense diagnostic is configured for six qubits.")
    noises = parse_floats(args.noises)
    seeds = parse_ints(args.seeds)
    cutoffs = parse_ints(args.cutoffs)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)

    gates = bench.MIXED.build_hea_gates(args.n, args.depth, "all_to_all")
    parameter_qubits = bench.parameter_qubits(gates)
    p = len(parameter_qubits)
    hamiltonian = bench.LOCAL.heisenberg_matrix(bench.MIXED, args.n)
    complete_dimension = 4**args.n - 1
    bases = {
        cutoff: hierarchy.runner.local_basis(list(range(args.n)), cutoff)
        for cutoff in cutoffs
    }
    matrices = {
        cutoff: [
            hierarchy.pauli_key_to_dense_matrix(key, args.n)
            for key in bases[cutoff]
        ]
        for cutoff in cutoffs
    }
    records = []

    for noise in noises:
        for seed in seeds:
            theta = np.random.default_rng(seed).uniform(
                -args.theta_scale, args.theta_scale, size=p
            )
            rho, tangents = cumulative.state_and_tangents_forward(
                args.n,
                gates,
                theta,
                noise=noise,
                noise_model="local_complete",
                noise_scope="gate_local",
            )
            gradient = bench.LOCAL.gradient_from_tangents(hamiltonian, tangents)
            full_sld = bench.MIXED.sld_qfim_exact(
                rho, tangents, denom_cutoff=args.denom_cutoff
            )
            global_bd = quality.block_diagonal_reference(
                full_sld, parameter_qubits, args.n
            )
            full_norm = max(float(np.linalg.norm(full_sld, ord=2)), 1e-14)
            full_direction = bench.regularized_direction(full_sld, gradient, args.mu)
            bd_direction = bench.regularized_direction(global_bd, gradient, args.mu)
            metrics: dict[str, tuple[np.ndarray, int]] = {
                "full": (global_bd, complete_dimension)
            }
            means = hierarchy.dense_local_pauli_means(rho, args.n)
            for cutoff in cutoffs:
                metrics[str(cutoff)] = projected_global_metric(
                    tangents,
                    parameter_qubits,
                    n=args.n,
                    means=means,
                    basis=bases[cutoff],
                    matrices=matrices[cutoff],
                )

            cross_error = np.linalg.norm(full_sld - global_bd, ord=2) / full_norm
            for label in [str(value) for value in cutoffs] + ["full"]:
                metric, dimension = metrics[label]
                score_difference = global_bd - metric
                direction = bench.regularized_direction(metric, gradient, args.mu)
                records.append(
                    {
                        "noise": noise,
                        "seed": seed,
                        "cutoff": label,
                        "score_dimension": dimension,
                        "score_residual": np.linalg.norm(score_difference, ord=2) / full_norm,
                        "total_error": np.linalg.norm(full_sld - metric, ord=2) / full_norm,
                        "cosine_to_block_diagonal_sld": bench.cosine(direction, bd_direction),
                        "cosine_to_full_sld": bench.cosine(direction, full_direction),
                        "cross_block_error": cross_error,
                        "score_min_eigenvalue": np.linalg.eigvalsh(score_difference).min(),
                    }
                )
            print(f"completed eta={noise:g}, seed={seed}", flush=True)

    summary = summarize(records)
    write_csv(output / "raw_records.csv", records)
    write_csv(output / "summary.csv", summary)
    (output / "raw_records.json").write_text(json.dumps(records, indent=2))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "metadata.json").write_text(
        json.dumps(
            {
                **vars(args),
                "noises": noises,
                "seeds": seeds,
                "cutoffs": cutoffs,
                "entangler": "all_to_all",
                "physical_window": "global at radius one",
                "finite_shots": False,
                "normalization": "operator norms divided by ||F_SLD||_op",
            },
            indent=2,
        )
    )
    plot(summary, output / "alltoall_score_ablation")
    print(f"Saved results to {output.resolve()}")


if __name__ == "__main__":
    main()
