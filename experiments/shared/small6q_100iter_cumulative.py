from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

import small6q_no_shadow_metric_benchmark as bench


MIXED = bench.MIXED
LOCAL = bench.LOCAL


def parse_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_floats(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def noise_apply_batch(a: np.ndarray, labels: list[tuple[str, ...]], rate: float) -> np.ndarray:
    out = np.asarray(a, dtype=complex)
    p_error = (1.0 - math.exp(-2.0 * rate)) / 2.0
    keep = 1.0 - p_error
    for label in labels:
        pmat = MIXED.pauli_matrix(label)
        out = keep * out + p_error * (pmat @ out @ pmat)
    return (out + np.swapaxes(out.conj(), -1, -2)) / 2.0


def state_and_tangents_forward(
    n: int,
    gates: list,
    theta: np.ndarray,
    *,
    noise: float,
    noise_model: str,
    noise_scope: str,
) -> tuple[np.ndarray, list[np.ndarray]]:
    dim = 2**n
    p = int(sum(g.kind == "rot" for g in gates))
    rho = np.zeros((dim, dim), dtype=complex)
    rho[0, 0] = 1.0
    tangents = np.zeros((p, dim, dim), dtype=complex)
    for gate in gates:
        unitary = MIXED.gate_unitary(n, gate, theta)
        ud = unitary.conj().T
        rho_u = unitary @ rho @ ud
        tangents = unitary @ tangents @ ud
        if gate.kind == "rot":
            j = int(gate.theta_index)
            label = MIXED.one_qubit_pauli_label(n, gate.qubits[0], gate.axis)
            generator = MIXED.pauli_matrix(label)
            tangents[j] += -0.5j * (generator @ rho_u - rho_u @ generator)
        labels = MIXED.local_noise_labels(
            n, gate.qubits, noise_scope=noise_scope, noise_model=noise_model
        )
        rho = noise_apply_batch(rho_u, labels, noise)
        tangents = noise_apply_batch(tangents, labels, noise)
    rho = rho / float(np.real(np.trace(rho)))
    return rho, [(x + x.conj().T) / 2.0 for x in tangents]


def state_energy_gradient_adjoint(
    n: int,
    gates: list,
    theta: np.ndarray,
    hamiltonian: np.ndarray,
    *,
    noise: float,
    noise_model: str,
    noise_scope: str,
) -> tuple[np.ndarray, float, np.ndarray]:
    dim = 2**n
    p = int(sum(g.kind == "rot" for g in gates))
    rho = np.zeros((dim, dim), dtype=complex)
    rho[0, 0] = 1.0
    rho_after_unitary: list[np.ndarray] = []
    unitaries: list[np.ndarray] = []
    noise_labels: list[list[tuple[str, ...]]] = []
    for gate in gates:
        unitary = MIXED.gate_unitary(n, gate, theta)
        rho_u = unitary @ rho @ unitary.conj().T
        labels = MIXED.local_noise_labels(
            n, gate.qubits, noise_scope=noise_scope, noise_model=noise_model
        )
        rho_after_unitary.append(rho_u)
        unitaries.append(unitary)
        noise_labels.append(labels)
        rho = noise_apply_batch(rho_u, labels, noise)
    rho = rho / float(np.real(np.trace(rho)))
    energy = float(np.real(np.trace(hamiltonian @ rho)))

    observable = np.asarray(hamiltonian, dtype=complex)
    gradient = np.zeros(p, dtype=float)
    for idx in range(len(gates) - 1, -1, -1):
        gate = gates[idx]
        observable_u = noise_apply_batch(observable, noise_labels[idx], noise)
        if gate.kind == "rot":
            j = int(gate.theta_index)
            label = MIXED.one_qubit_pauli_label(n, gate.qubits[0], gate.axis)
            generator = MIXED.pauli_matrix(label)
            rho_u = rho_after_unitary[idx]
            source = -0.5j * (generator @ rho_u - rho_u @ generator)
            gradient[j] = float(np.real(np.trace(observable_u @ source)))
        unitary = unitaries[idx]
        observable = unitary.conj().T @ observable_u @ unitary
    return rho, energy, gradient


def validate_derivatives(
    n: int,
    depth: int,
    gates: list,
    hamiltonian: np.ndarray,
    *,
    noise: float,
    noise_model: str,
    noise_scope: str,
) -> dict[str, float]:
    rng = np.random.default_rng(917)
    p = int(sum(g.kind == "rot" for g in gates))
    theta = rng.uniform(-0.2, 0.2, size=p)
    rho_f, tangents_f = state_and_tangents_forward(
        n, gates, theta, noise=noise, noise_model=noise_model, noise_scope=noise_scope
    )
    rho_ref = MIXED.simulate_rho(
        n, gates, theta, lmin=noise, noise_model=noise_model, noise_scope=noise_scope
    )
    tangents_ref = MIXED.exact_tangents_param_shift(
        n, gates, theta, lmin=noise, noise_model=noise_model, noise_scope=noise_scope
    )
    rho_a, energy_a, grad_a = state_energy_gradient_adjoint(
        n, gates, theta, hamiltonian,
        noise=noise, noise_model=noise_model, noise_scope=noise_scope,
    )
    grad_ref = LOCAL.gradient_from_tangents(hamiltonian, tangents_ref)
    tangent_num = math.sqrt(sum(np.linalg.norm(a - b, ord="fro") ** 2 for a, b in zip(tangents_f, tangents_ref)))
    tangent_den = max(math.sqrt(sum(np.linalg.norm(b, ord="fro") ** 2 for b in tangents_ref)), 1e-14)
    result = {
        "rho_forward_relative_fro": float(np.linalg.norm(rho_f - rho_ref, ord="fro") / max(np.linalg.norm(rho_ref, ord="fro"), 1e-14)),
        "rho_adjoint_relative_fro": float(np.linalg.norm(rho_a - rho_ref, ord="fro") / max(np.linalg.norm(rho_ref, ord="fro"), 1e-14)),
        "tangent_relative_fro": float(tangent_num / tangent_den),
        "gradient_relative_l2": float(np.linalg.norm(grad_a - grad_ref) / max(np.linalg.norm(grad_ref), 1e-14)),
        "energy_absolute": abs(energy_a - float(np.real(np.trace(hamiltonian @ rho_ref)))),
    }
    if max(result.values()) > 2e-9:
        raise RuntimeError(f"derivative validation failed: {result}")
    return result


def clip_direction(direction: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(direction))
    if max_norm > 0 and norm > max_norm:
        return direction * (max_norm / norm)
    return direction


def metric_for_method(
    method: str,
    rho: np.ndarray,
    tangents: list[np.ndarray],
    p_qubits: list[int],
    terms: list[tuple[float, tuple[int, ...]]],
    *,
    n: int,
    radius: int,
    denom_cutoff: float,
) -> np.ndarray:
    if method == "full_sld":
        return MIXED.sld_qfim_exact(rho, tangents, denom_cutoff=denom_cutoff)
    if method == "block_local_sld":
        return bench.local_sld_block_metric(
            rho, tangents, p_qubits,
            n=n, radius=radius, denom_cutoff=denom_cutoff,
        )
    if method == "wa_qng":
        return bench.wa_qng_metric(rho, tangents, terms, n=n)
    if method == "koczor_hs":
        return bench.hs_metric(tangents)
    raise ValueError(method)


def acquisition_settings(
    method: str,
    *,
    n: int,
    depth: int,
    radius: int,
    wa_support_mode: str,
) -> tuple[int, int]:
    p = 2 * n * depth
    grad = 2 * p
    if method in {"sgd", "adam"}:
        return grad, 0
    symmetric_entries = p * (p + 1) // 2
    overlap = 4 * symmetric_entries
    if method == "koczor_hs":
        return grad, overlap
    if method == "wa_qng":
        multiplier = 1 if wa_support_mode == "shared" else n - 1
        return grad, multiplier * overlap
    if method == "full_sld":
        # Complete tomography of the unshifted state and 2p shifted states.
        # The shifted-state data also contain the gradient information.
        return grad, (2 * p + 1) * (3**n) - grad
    if method == "block_local_sld":
        if radius != 1:
            raise ValueError("shot count currently implemented for radius=1")
        p_b = 2 * depth
        sizes = [min(n - 1, q + 1) - max(0, q - 1) + 1 for q in range(n)]
        local_settings = [3**size for size in sizes]
        a_settings = sum(local_settings)
        b_settings = sum(2 * p_b * value for value in local_settings)
        return grad, a_settings + b_settings
    raise ValueError(method)


def run_method(
    method: str,
    theta0: np.ndarray,
    *,
    n: int,
    depth: int,
    gates: list,
    p_qubits: list[int],
    terms: list[tuple[float, tuple[int, ...]]],
    hamiltonian: np.ndarray,
    ground_energy: float,
    noise: float,
    noise_model: str,
    noise_scope: str,
    steps: int,
    refresh_period: int,
    radius: int,
    mu: float,
    alpha: float,
    max_update_norm: float,
    adam_beta1: float,
    adam_beta2: float,
    adam_eps: float,
    denom_cutoff: float,
    shots_per_setting: int,
    wa_support_mode: str,
) -> list[dict]:
    theta = theta0.copy()
    metric = None
    adam_m = np.zeros_like(theta)
    adam_v = np.zeros_like(theta)
    grad_settings, metric_settings = acquisition_settings(
        method, n=n, depth=depth, radius=radius, wa_support_mode=wa_support_mode
    )
    cumulative_shots = 0
    records: list[dict] = []
    metric_methods = {"full_sld", "block_local_sld", "wa_qng", "koczor_hs"}

    for iteration in range(steps + 1):
        rho, energy_value, gradient = state_energy_gradient_adjoint(
            n, gates, theta, hamiltonian,
            noise=noise, noise_model=noise_model, noise_scope=noise_scope,
        )
        records.append(
            {
                "iteration": iteration,
                "energy": energy_value,
                "energy_gap": energy_value - ground_energy,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "cumulative_shots": cumulative_shots,
            }
        )
        if iteration == steps:
            break

        cumulative_shots += grad_settings * shots_per_setting
        if method in metric_methods and (iteration == 0 or iteration % refresh_period == 0):
            rho_metric, tangents = state_and_tangents_forward(
                n, gates, theta,
                noise=noise, noise_model=noise_model, noise_scope=noise_scope,
            )
            # rho_metric and rho come from the same channel; retain the forward
            # value to keep the metric and tangents internally paired.
            metric = metric_for_method(
                method, rho_metric, tangents, p_qubits, terms,
                n=n, radius=radius, denom_cutoff=denom_cutoff,
            )
            cumulative_shots += metric_settings * shots_per_setting

        if method == "sgd":
            direction = gradient
        elif method == "adam":
            t = iteration + 1
            adam_m = adam_beta1 * adam_m + (1.0 - adam_beta1) * gradient
            adam_v = adam_beta2 * adam_v + (1.0 - adam_beta2) * (gradient * gradient)
            m_hat = adam_m / (1.0 - adam_beta1**t)
            v_hat = adam_v / (1.0 - adam_beta2**t)
            direction = m_hat / (np.sqrt(v_hat) + adam_eps)
        else:
            assert metric is not None
            direction = bench.regularized_direction(metric, gradient, mu)

        # Keep SGD and Adam in their standard forms.  The natural-gradient
        # directions are clipped only as a numerical safeguard against an
        # ill-conditioned preconditioner.
        if method in metric_methods:
            direction = clip_direction(direction, max_update_norm)
        theta = theta - alpha * direction

    return records


def mean_sem(values: Iterable[float]) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(arr.size))


def aggregate(raw: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in raw:
        grouped[(row["noise"], row["method"], row["iteration"])].append(row)
    out: list[dict] = []
    for (noise, method, iteration), rows in sorted(grouped.items()):
        item = {"noise": noise, "method": method, "iteration": iteration, "n_seeds": len(rows)}
        for key in ("energy", "energy_gap", "gradient_norm", "cumulative_shots"):
            mean, sem = mean_sem(float(r[key]) for r in rows)
            item[f"{key}_mean"] = mean
            item[f"{key}_sem"] = sem
        out.append(item)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_trajectories(summary: list[dict], noises: list[float], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8})
    methods = ["sgd", "adam", "block_local_sld", "wa_qng", "koczor_hs", "full_sld"]
    styles = {
        "sgd": ("#7f7f7f", "SGD"),
        "adam": ("#9467bd", "Adam"),
        "block_local_sld": ("#1f77b4", "Block-local SLD"),
        "wa_qng": ("#ff7f0e", "WA-QNG"),
        "koczor_hs": ("#2ca02c", "Koczor HS"),
        "full_sld": ("black", "Full SLD"),
    }
    fig, axes = plt.subplots(len(noises), 2, figsize=(10.4, 3.55 * len(noises)), squeeze=False)
    for row_index, noise in enumerate(noises):
        for method in methods:
            rows = sorted(
                (r for r in summary if float(r["noise"]) == noise and r["method"] == method),
                key=lambda r: int(r["iteration"]),
            )
            color, label = styles[method]
            iterations = np.asarray([r["iteration"] for r in rows], dtype=float)
            gaps = np.asarray([r["energy_gap_mean"] for r in rows], dtype=float)
            sem = np.asarray([r["energy_gap_sem"] for r in rows], dtype=float)
            shots = np.asarray([r["cumulative_shots_mean"] for r in rows], dtype=float)
            axes[row_index, 0].plot(iterations, gaps, color=color, label=label)
            axes[row_index, 0].fill_between(iterations, np.maximum(gaps - sem, 1e-12), gaps + sem, color=color, alpha=0.12)
            axes[row_index, 1].plot(shots, gaps, color=color, label=label)
            axes[row_index, 1].fill_between(shots, np.maximum(gaps - sem, 1e-12), gaps + sem, color=color, alpha=0.12)
        axes[row_index, 0].set_title(f"Noise rate {noise:g}: iterations")
        axes[row_index, 1].set_title(f"Noise rate {noise:g}: cumulative shots")
        axes[row_index, 0].set_xlabel("iteration")
        axes[row_index, 1].set_xlabel("assigned measurement shots")
        for ax in axes[row_index]:
            ax.set_ylabel("energy gap to noiseless ground energy")
            ax.set_yscale("log")
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=6, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.96, bottom=0.12, hspace=0.38, wspace=0.25)
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-wires", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--noise-levels", default="0.001,0.005")
    parser.add_argument("--noise-model", default="local_complete")
    parser.add_argument("--noise-scope", default="gate_local")
    parser.add_argument("--entangler", default="chain")
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--refresh-period", type=int, default=10)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--mu", type=float, default=0.1)
    parser.add_argument(
        "--max-qng-direction-norm", "--max-update-norm",
        dest="max_update_norm", type=float, default=1.0,
    )
    parser.add_argument("--alpha-sgd", type=float, default=0.05)
    parser.add_argument("--alpha-adam", type=float, default=0.03)
    parser.add_argument("--alpha-qng", type=float, default=0.2)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument("--shots-per-setting", type=int, default=1000)
    parser.add_argument("--wa-support-mode", choices=("shared", "separate"), default="shared")
    parser.add_argument("--methods", default="sgd,adam,block_local_sld,wa_qng,koczor_hs,full_sld")
    parser.add_argument("--out-dir", default="small6q_100iter_results")
    args = parser.parse_args()

    if args.n_wires > 6:
        raise SystemExit("Exact dense trajectories are restricted to n<=6.")
    seeds = parse_ints(args.seeds)
    noises = parse_floats(args.noise_levels)
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    gates = MIXED.build_hea_gates(args.n_wires, args.depth, args.entangler)
    p_qubits = bench.parameter_qubits(gates)
    p = len(p_qubits)
    hamiltonian = LOCAL.heisenberg_matrix(MIXED, args.n_wires)
    ground_energy = float(np.min(np.linalg.eigvalsh(hamiltonian)))
    terms = bench.heisenberg_terms(args.n_wires)

    validation = validate_derivatives(
        args.n_wires, args.depth, gates, hamiltonian,
        noise=noises[0], noise_model=args.noise_model, noise_scope=args.noise_scope,
    )
    print(f"derivative validation: {validation}", flush=True)

    alpha_by_method = {
        "sgd": args.alpha_sgd,
        "adam": args.alpha_adam,
        "block_local_sld": args.alpha_qng,
        "wa_qng": args.alpha_qng,
        "koczor_hs": args.alpha_qng,
        "full_sld": args.alpha_qng,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = vars(args).copy()
    metadata.update(
        {
            "p": p,
            "ground_energy": ground_energy,
            "derivative_validation": validation,
            "exact_population_trajectories": True,
            "finite_shot_noise_injected": False,
            "cumulative_shots_are_acquisition_accounting": True,
            "baseline_direction_clipping": False,
            "qng_direction_clipping": True,
        }
    )
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    raw: list[dict] = []
    start = time.time()
    for noise in noises:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            theta0 = rng.uniform(-args.theta_scale, args.theta_scale, size=p)
            for method in methods:
                records = run_method(
                    method, theta0,
                    n=args.n_wires, depth=args.depth, gates=gates,
                    p_qubits=p_qubits, terms=terms, hamiltonian=hamiltonian,
                    ground_energy=ground_energy, noise=noise,
                    noise_model=args.noise_model, noise_scope=args.noise_scope,
                    steps=args.steps, refresh_period=args.refresh_period,
                    radius=args.radius, mu=args.mu, alpha=alpha_by_method[method],
                    max_update_norm=args.max_update_norm,
                    adam_beta1=args.adam_beta1, adam_beta2=args.adam_beta2,
                    adam_eps=args.adam_eps, denom_cutoff=args.denom_cutoff,
                    shots_per_setting=args.shots_per_setting,
                    wa_support_mode=args.wa_support_mode,
                )
                for row in records:
                    raw.append({"noise": noise, "seed": seed, "method": method, **row})
                print(
                    f"noise={noise:g} seed={seed} method={method:<16} "
                    f"final_gap={records[-1]['energy_gap']:.6f} "
                    f"shots={records[-1]['cumulative_shots']:.0f} "
                    f"elapsed={time.time()-start:.1f}s",
                    flush=True,
                )

    summary = aggregate(raw)
    write_csv(out_dir / "raw_trajectories.csv", raw)
    write_csv(out_dir / "summary_trajectories.csv", summary)
    (out_dir / "raw_trajectories.json").write_text(json.dumps(raw, indent=2))
    (out_dir / "summary_trajectories.json").write_text(json.dumps(summary, indent=2))
    plot_trajectories(summary, noises, out_dir / "energy_vs_iterations_and_shots.png")
    print(f"wrote results to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
