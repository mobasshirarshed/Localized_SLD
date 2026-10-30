from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import small6q_no_shadow_metric_benchmark as bench


def parse_ints(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def normalized_random_rates(
    labels: list[tuple[str, ...]], mean_rate: float, rng: np.random.Generator
) -> dict[tuple[str, ...], float]:
    multipliers = rng.uniform(0.25, 1.75, size=len(labels))
    multipliers /= float(np.mean(multipliers))
    return {
        label: float(mean_rate * multiplier)
        for label, multiplier in zip(labels, multipliers)
    }


def random_rate_profile(n: int, mean_rate: float, seed: int) -> dict[tuple[str, ...], float]:
    rng = np.random.default_rng(seed)
    rates: dict[tuple[str, ...], float] = {}

    for q in range(n):
        labels = [bench.MIXED.one_qubit_pauli_label(n, q, axis) for axis in ("X", "Y", "Z")]
        rates.update(normalized_random_rates(labels, mean_rate, rng))

    for q in range(n - 1):
        labels: list[tuple[str, ...]] = []
        for left in ("X", "Y", "Z"):
            for right in ("X", "Y", "Z"):
                label = ["I"] * n
                label[q] = left
                label[q + 1] = right
                labels.append(tuple(label))
        rates.update(normalized_random_rates(labels, mean_rate, rng))

    return rates


def apply_profile(
    operator: np.ndarray,
    labels: list[tuple[str, ...]],
    rates: dict[tuple[str, ...], float],
) -> np.ndarray:
    out = operator
    for label in labels:
        rate = rates[label]
        p_error = (1.0 - math.exp(-2.0 * rate)) / 2.0
        pauli = bench.MIXED.pauli_matrix(label)
        out = (1.0 - p_error) * out + p_error * (pauli @ out @ pauli)
    return (out + out.conj().T) / 2.0


def simulate_rho(
    n: int,
    gates: list,
    theta: np.ndarray,
    rates: dict[tuple[str, ...], float],
) -> np.ndarray:
    state = np.zeros((2**n, 1), dtype=complex)
    state[0, 0] = 1.0
    rho = state @ state.conj().T
    for gate in gates:
        unitary = bench.MIXED.gate_unitary(n, gate, theta)
        rho = unitary @ rho @ unitary.conj().T
        labels = bench.MIXED.local_noise_labels(
            n,
            gate.qubits,
            noise_scope="gate_local",
            noise_model="local_complete",
        )
        rho = apply_profile(rho, labels, rates)
    return rho / float(np.trace(rho).real)


def exact_tangents(
    n: int,
    gates: list,
    theta: np.ndarray,
    rates: dict[tuple[str, ...], float],
) -> list[np.ndarray]:
    n_parameters = sum(gate.kind == "rot" for gate in gates)
    tangents: list[np.ndarray] = []
    for parameter in range(n_parameters):
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[parameter] += math.pi / 2.0
        theta_minus[parameter] -= math.pi / 2.0
        tangent = (
            simulate_rho(n, gates, theta_plus, rates)
            - simulate_rho(n, gates, theta_minus, rates)
        ) / 2.0
        tangents.append((tangent + tangent.conj().T) / 2.0)
    return tangents


def aggregate(records: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[str(record["method"])].append(record)

    summary: list[dict] = []
    for method in ("block_local_sld", "wa_qng", "koczor_hs"):
        rows = grouped[method]
        item: dict[str, float | int | str] = {
            "method": method,
            "n_trials": len(rows),
        }
        for key in ("relative_operator_error", "direction_cosine"):
            values = np.asarray([float(row[key]) for row in rows], dtype=float)
            item[f"{key}_mean"] = float(np.mean(values))
            item[f"{key}_sem"] = float(np.std(values, ddof=1) / math.sqrt(len(values)))
        summary.append(item)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: list[dict], output: Path) -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    labels = {
        "block_local_sld": "Block-local\nSLD-QNG",
        "wa_qng": "WA-QNG",
        "koczor_hs": "Koczor\nQNG",
    }
    colors = {
        "block_local_sld": "#0072B2",
        "wa_qng": "#D55E00",
        "koczor_hs": "#009E73",
    }
    methods = [str(row["method"]) for row in summary]
    x = np.arange(len(methods))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for axis, key, ylabel in (
        (axes[0], "relative_operator_error", "Relative operator-norm error"),
        (axes[1], "direction_cosine", "Update-direction cosine"),
    ):
        means = [float(row[f"{key}_mean"]) for row in summary]
        sems = [float(row[f"{key}_sem"]) for row in summary]
        axis.bar(
            x,
            means,
            yerr=sems,
            color=[colors[method] for method in methods],
            edgecolor="black",
            linewidth=0.65,
            capsize=2.5,
        )
        axis.set_xticks(x, [labels[method] for method in methods])
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="0.88", linewidth=0.65)
        axis.set_axisbelow(True)
    axes[0].set_ylim(bottom=0.0)
    axes[1].set_ylim(0.8, 1.005)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-wires", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--mean-rate", type=float, default=0.005)
    parser.add_argument("--profile-seeds", default="101,202,303")
    parser.add_argument("--parameter-seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--mu", type=float, default=0.1)
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument("--out-dir", default="small6q_anisotropic_noise_results")
    args = parser.parse_args()

    if args.n_wires > 6:
        raise SystemExit("This dense robustness check is intended for n<=6.")

    profile_seeds = parse_ints(args.profile_seeds)
    parameter_seeds = parse_ints(args.parameter_seeds)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)

    gates = bench.MIXED.build_hea_gates(args.n_wires, args.depth, "chain")
    parameter_qubits = bench.parameter_qubits(gates)
    n_parameters = len(parameter_qubits)
    hamiltonian = bench.LOCAL.heisenberg_matrix(bench.MIXED, args.n_wires)
    terms = bench.heisenberg_terms(args.n_wires)

    records: list[dict] = []
    profiles: dict[str, dict[str, float]] = {}
    for profile_seed in profile_seeds:
        rates = random_rate_profile(args.n_wires, args.mean_rate, profile_seed)
        profiles[str(profile_seed)] = {"".join(label): rate for label, rate in rates.items()}
        for parameter_seed in parameter_seeds:
            rng = np.random.default_rng(parameter_seed)
            theta = rng.uniform(-args.theta_scale, args.theta_scale, size=n_parameters)
            rho = simulate_rho(args.n_wires, gates, theta, rates)
            tangents = exact_tangents(args.n_wires, gates, theta, rates)
            gradient = bench.LOCAL.gradient_from_tangents(hamiltonian, tangents)

            full_sld = bench.MIXED.sld_qfim_exact(
                rho, tangents, denom_cutoff=args.denom_cutoff
            )
            block_local = bench.local_sld_block_metric(
                rho,
                tangents,
                parameter_qubits,
                n=args.n_wires,
                radius=args.radius,
                denom_cutoff=args.denom_cutoff,
            )
            wa = bench.wa_qng_metric(rho, tangents, terms, n=args.n_wires)
            koczor = bench.hs_metric(tangents)
            reference_direction = bench.regularized_direction(full_sld, gradient, args.mu)

            for method, metric in (
                ("block_local_sld", block_local),
                ("wa_qng", wa),
                ("koczor_hs", koczor),
            ):
                direction = bench.regularized_direction(metric, gradient, args.mu)
                records.append(
                    {
                        "profile_seed": profile_seed,
                        "parameter_seed": parameter_seed,
                        "method": method,
                        "relative_operator_error": bench.rel_norm(metric, full_sld, 2),
                        "direction_cosine": bench.cosine(direction, reference_direction),
                    }
                )
            print(
                f"profile={profile_seed} theta={parameter_seed} complete",
                flush=True,
            )

    summary = aggregate(records)
    write_csv(output / "raw_records.csv", records)
    write_csv(output / "summary.csv", summary)
    (output / "raw_records.json").write_text(json.dumps(records, indent=2))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "n_wires": args.n_wires,
                "depth": args.depth,
                "mean_rate": args.mean_rate,
                "profile_seeds": profile_seeds,
                "parameter_seeds": parameter_seeds,
                "theta_scale": args.theta_scale,
                "radius": args.radius,
                "score_cutoff": 3,
                "mu": args.mu,
                "finite_shots": False,
                "rate_design": (
                    "independent uniform multipliers in [0.25,1.75], normalized "
                    "to preserve total one-body and edge rates"
                ),
                "profiles": profiles,
            },
            indent=2,
        )
    )
    plot(summary, output / "anisotropic_noise_approximation_quality")

    for row in summary:
        print(
            f"{row['method']}: rel_op={row['relative_operator_error_mean']:.4f} "
            f"+/- {row['relative_operator_error_sem']:.4f}, "
            f"cos={row['direction_cosine_mean']:.4f} "
            f"+/- {row['direction_cosine_sem']:.4f}"
        )


if __name__ == "__main__":
    main()
