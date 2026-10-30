from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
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


def parse_ints(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def parse_floats(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def matched_block_metrics(
    rho: np.ndarray,
    tangents: list[np.ndarray],
    parameter_qubits: list[int],
    *,
    n: int,
    radius: int,
    denom_cutoff: float,
) -> tuple[np.ndarray, np.ndarray, float]:

    p = len(tangents)
    sld = np.zeros((p, p), dtype=float)
    local_hs = np.zeros((p, p), dtype=float)
    max_identity_error = 0.0

    for q in range(n):
        rows = [j for j, parameter_qubit in enumerate(parameter_qubits) if parameter_qubit == q]
        window = tuple(range(max(0, q - radius), min(n, q + radius + 1)))
        m = len(window)
        rho_w = bench.partial_trace_keep(rho, window, n)
        tangents_w = [bench.partial_trace_keep(tangents[j], window, n) for j in rows]

        sld_block = bench.MIXED.sld_qfim_exact(
            rho_w, tangents_w, denom_cutoff=denom_cutoff
        )
        hs_block = bench.hs_metric(tangents_w)

        # Verify the Pauli-response formula used by the proposed ablation.
        paulis = []
        for index in range(1, 4**m):
            digits = []
            value = index
            for _ in range(m):
                digits.append(value % 4)
                value //= 4
            matrix = np.array([[1.0 + 0.0j]])
            single = (
                np.eye(2, dtype=complex),
                np.array([[0, 1], [1, 0]], dtype=complex),
                np.array([[0, -1j], [1j, 0]], dtype=complex),
                np.array([[1, 0], [0, -1]], dtype=complex),
            )
            for digit in reversed(digits):
                matrix = np.kron(matrix, single[digit])
            paulis.append(matrix)
        response = np.asarray(
            [
                [float(np.real(np.trace(tangent @ pauli))) for pauli in paulis]
                for tangent in tangents_w
            ],
            dtype=float,
        )
        hs_from_response = (2.0 ** (1 - m)) * (response @ response.T)
        max_identity_error = max(
            max_identity_error,
            float(np.max(np.abs(hs_block - hs_from_response))),
        )

        sld[np.ix_(rows, rows)] = sld_block
        local_hs[np.ix_(rows, rows)] = hs_block

    return (sld + sld.T) / 2.0, (local_hs + local_hs.T) / 2.0, max_identity_error


def mean_sem(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    sem = float(np.std(array, ddof=1) / math.sqrt(array.size)) if array.size > 1 else 0.0
    return mean, sem


def aggregate(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for row in records:
        grouped[(float(row["noise"]), str(row["method"]))].append(row)

    summary: list[dict] = []
    for (noise, method), rows in sorted(grouped.items()):
        item: dict[str, float | str | int] = {
            "noise": noise,
            "method": method,
            "n_seeds": len(rows),
        }
        for key in ("relative_operator_error", "direction_cosine", "trace_ratio"):
            item[f"{key}_mean"], item[f"{key}_sem"] = mean_sem(
                [float(row[key]) for row in rows]
            )
        summary.append(item)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ("block_local_sld", "block_local_hs")
    labels = {
        "block_local_sld": "Block-local SLD-QNG (ours)",
        "block_local_hs": "Matched block-local HS",
    }
    styles = {
        "block_local_sld": {
            "color": "#2166AC",
            "marker": "o",
            "linestyle": "-",
        },
        "block_local_hs": {
            "color": "#8C510A",
            "marker": "s",
            "linestyle": "--",
        },
    }
    lookup = {(float(row["noise"]), str(row["method"])): row for row in summary}
    noises = sorted({float(row["noise"]) for row in summary})
    x = 1.0e3 * np.asarray(noises)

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
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.75))
    axes[0].axhline(0.0, color="black", linestyle=(0, (5, 2)), linewidth=1.1)
    axes[1].axhline(1.0, color="black", linestyle=(0, (5, 2)), linewidth=1.1)

    for method in methods:
        rows = [lookup[(noise, method)] for noise in noises]
        axes[0].errorbar(
            x,
            [float(row["relative_operator_error_mean"]) for row in rows],
            yerr=[float(row["relative_operator_error_sem"]) for row in rows],
            capsize=2,
            markersize=4.5,
            label=labels[method],
            **styles[method],
        )
        axes[1].errorbar(
            x,
            [float(row["direction_cosine_mean"]) for row in rows],
            yerr=[float(row["direction_cosine_sem"]) for row in rows],
            capsize=2,
            markersize=4.5,
            label=labels[method],
            **styles[method],
        )

    axes[0].set_title("(a) Metric approximation")
    axes[0].set_ylabel(
        r"$\|F-F^{\rm SLD}\|_{\rm op}/\|F^{\rm SLD}\|_{\rm op}$"
    )
    axes[0].set_ylim(bottom=-0.025)
    axes[1].set_title("(b) Update-direction agreement")
    axes[1].set_ylabel("Cosine with full-SLD direction")
    axes[1].set_ylim(0.79, 1.005)
    for axis in axes:
        axis.set_xlabel(r"Noise rate $\eta$ ($\times 10^{-3}$)")
        axis.set_xticks(x, labels=[f"{value:g}" for value in x])
        axis.grid(axis="y", color="0.87", linewidth=0.65)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(left=0.11, right=0.995, bottom=0.29, top=0.90, wspace=0.34)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-wires", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--noise-levels", default="0,0.0005,0.001,0.002,0.005")
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--mu", type=float, default=0.1)
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument("--out-dir", default="small6q_sld_local_hs_ablation_results")
    args = parser.parse_args()

    if args.n_wires > 6:
        raise SystemExit("The exact dense reference is restricted to n <= 6.")

    seeds = parse_ints(args.seeds)
    noise_levels = parse_floats(args.noise_levels)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    gates = bench.MIXED.build_hea_gates(args.n_wires, args.depth, "chain")
    parameter_qubits = bench.parameter_qubits(gates)
    p = len(parameter_qubits)
    hamiltonian = bench.LOCAL.heisenberg_matrix(bench.MIXED, args.n_wires)
    records: list[dict] = []
    maximum_identity_error = 0.0
    start = time.time()

    for noise in noise_levels:
        for seed in seeds:
            theta = np.random.default_rng(seed).uniform(
                -args.theta_scale, args.theta_scale, size=p
            )
            rho = bench.MIXED.simulate_rho(
                args.n_wires,
                gates,
                theta,
                lmin=noise,
                noise_model="local_complete",
                noise_scope="gate_local",
            )
            tangents = bench.MIXED.exact_tangents_param_shift(
                args.n_wires,
                gates,
                theta,
                lmin=noise,
                noise_model="local_complete",
                noise_scope="gate_local",
            )
            gradient = bench.LOCAL.gradient_from_tangents(hamiltonian, tangents)
            full_sld = bench.MIXED.sld_qfim_exact(
                rho, tangents, denom_cutoff=args.denom_cutoff
            )
            block_sld, block_hs, identity_error = matched_block_metrics(
                rho,
                tangents,
                parameter_qubits,
                n=args.n_wires,
                radius=args.radius,
                denom_cutoff=args.denom_cutoff,
            )
            maximum_identity_error = max(maximum_identity_error, identity_error)
            reference_direction = bench.regularized_direction(
                full_sld, gradient, args.mu
            )
            full_norm = max(float(np.linalg.norm(full_sld, ord=2)), 1e-14)

            for method, metric in (
                ("block_local_sld", block_sld),
                ("block_local_hs", block_hs),
            ):
                direction = bench.regularized_direction(metric, gradient, args.mu)
                records.append(
                    {
                        "noise": noise,
                        "seed": seed,
                        "method": method,
                        "relative_operator_error": float(
                            np.linalg.norm(metric - full_sld, ord=2) / full_norm
                        ),
                        "direction_cosine": bench.cosine(
                            direction, reference_direction
                        ),
                        "trace_ratio": float(
                            np.trace(metric) / max(float(np.trace(full_sld)), 1e-14)
                        ),
                    }
                )
            print(
                f"noise={noise:g} seed={seed} "
                f"identity_error={identity_error:.3e} "
                f"elapsed={time.time() - start:.1f}s",
                flush=True,
            )

    if maximum_identity_error > 1e-9:
        raise RuntimeError(
            "Local-HS Pauli-response identity failed: "
            f"maximum error {maximum_identity_error:.3e}"
        )

    summary = aggregate(records)
    write_csv(out / "raw_records.csv", records)
    write_csv(out / "summary.csv", summary)
    (out / "raw_records.json").write_text(json.dumps(records, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "metadata.json").write_text(
        json.dumps(
            {
                **vars(args),
                "seeds": seeds,
                "noise_levels": noise_levels,
                "finite_shots": False,
                "score_space": "complete Pauli space on each radius-r window",
                "local_hs_formula": "2^(1-|w|) B B^T",
                "maximum_formula_verification_error": maximum_identity_error,
            },
            indent=2,
        )
    )
    plot(summary, out / "sld_vs_local_hs_population")

    print("mean +/- SEM")
    for noise in noise_levels:
        print(f"noise={noise:g}")
        for method in ("block_local_sld", "block_local_hs"):
            row = next(
                item
                for item in summary
                if float(item["noise"]) == noise and item["method"] == method
            )
            print(
                f"  {method:>16}: "
                f"error={row['relative_operator_error_mean']:.4f}"
                f"+/-{row['relative_operator_error_sem']:.4f}, "
                f"cos={row['direction_cosine_mean']:.4f}"
                f"+/-{row['direction_cosine_sem']:.4f}"
            )
    print(f"wrote {out.resolve()}")


if __name__ == "__main__":
    main()
