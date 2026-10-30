from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import experiment_models as models


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from qng_modular import mixed_sld as MIXED

LOCAL = models


def parse_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_floats(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def partial_trace_keep(a: np.ndarray, keep: Iterable[int], n: int) -> np.ndarray:
    keep = tuple(sorted(set(int(q) for q in keep)))
    trace_out = [q for q in range(n) if q not in keep]
    tensor = np.asarray(a, dtype=complex).reshape([2] * (2 * n))
    current_n = n
    for q in sorted(trace_out, reverse=True):
        tensor = np.trace(tensor, axis1=q, axis2=q + current_n)
        current_n -= 1
    dim = 2 ** len(keep)
    out = tensor.reshape(dim, dim)
    return (out + out.conj().T) / 2.0


def hs_metric(tangents: list[np.ndarray]) -> np.ndarray:
    p = len(tangents)
    out = np.zeros((p, p), dtype=float)
    for i in range(p):
        for j in range(i + 1):
            val = 2.0 * float(np.real(np.trace(tangents[i] @ tangents[j])))
            out[i, j] = out[j, i] = val
    return (out + out.T) / 2.0


def parameter_qubits(gates: list) -> list[int]:
    pairs = sorted(
        (int(g.theta_index), int(g.qubits[0]))
        for g in gates
        if g.kind == "rot" and g.theta_index is not None
    )
    return [q for _, q in pairs]


def local_sld_block_metric(
    rho: np.ndarray,
    tangents: list[np.ndarray],
    p_qubits: list[int],
    *,
    n: int,
    radius: int,
    denom_cutoff: float,
) -> np.ndarray:
    p = len(tangents)
    out = np.zeros((p, p), dtype=float)
    for q in range(n):
        rows = [j for j, pq in enumerate(p_qubits) if pq == q]
        window = tuple(range(max(0, q - radius), min(n, q + radius + 1)))
        rho_w = partial_trace_keep(rho, window, n)
        x_w = [partial_trace_keep(tangents[j], window, n) for j in rows]
        block = MIXED.sld_qfim_exact(rho_w, x_w, denom_cutoff=denom_cutoff)
        out[np.ix_(rows, rows)] = block
    return (out + out.T) / 2.0


def heisenberg_terms(n: int) -> list[tuple[float, tuple[int, ...]]]:
    terms: list[tuple[float, tuple[int, ...]]] = []
    for q in range(n - 1):
        # XX, YY, and ZZ have the same two-qubit support but are separate terms.
        terms.extend([(1.0, (q, q + 1))] * 3)
    return terms


def wa_qng_metric(
    rho: np.ndarray,
    tangents: list[np.ndarray],
    terms: list[tuple[float, tuple[int, ...]]],
    *,
    n: int,
) -> np.ndarray:
    p = len(tangents)
    out = np.zeros((p, p), dtype=float)
    denom = float(sum(coeff * coeff for coeff, _ in terms))
    cache: dict[tuple[int, ...], list[np.ndarray]] = {}
    for coeff, support in terms:
        if support not in cache:
            cache[support] = [partial_trace_keep(x, support, n) for x in tangents]
        xs = cache[support]
        weight = 2.0 * coeff * coeff / denom
        for i in range(p):
            for j in range(i + 1):
                val = weight * float(np.real(np.trace(xs[i] @ xs[j])))
                out[i, j] += val
                if i != j:
                    out[j, i] += val
    return (out + out.T) / 2.0


def project_psd(a: np.ndarray, floor: float = 0.0) -> np.ndarray:
    a = (a + a.T) / 2.0
    vals, vecs = np.linalg.eigh(a)
    vals = np.maximum(vals, floor)
    return (vecs * vals) @ vecs.T


def regularized_direction(metric: np.ndarray, gradient: np.ndarray, mu: float) -> np.ndarray:
    metric = project_psd(metric)
    return np.linalg.solve(metric + mu * np.eye(gradient.size), gradient)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den > 1e-14 else float("nan")


def rel_norm(a: np.ndarray, b: np.ndarray, ord_value) -> float:
    return float(np.linalg.norm(a - b, ord=ord_value) / max(np.linalg.norm(b, ord=ord_value), 1e-14))


def trace_aligned_metric(metric: np.ndarray, reference: np.ndarray) -> np.ndarray:
    tr = float(np.trace(metric))
    if abs(tr) <= 1e-14:
        return metric.copy()
    return metric * (float(np.trace(reference)) / tr)


def energy(n: int, gates: list, theta: np.ndarray, hamiltonian: np.ndarray, *, noise: float,
           noise_model: str, noise_scope: str) -> float:
    rho = MIXED.simulate_rho(
        n, gates, theta, lmin=noise, noise_model=noise_model, noise_scope=noise_scope
    )
    return float(np.real(np.trace(hamiltonian @ rho)))


def normalized(direction: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(direction))
    return direction / norm if norm > 1e-14 else direction.copy()


def best_one_step(
    n: int,
    gates: list,
    theta: np.ndarray,
    hamiltonian: np.ndarray,
    direction: np.ndarray,
    *,
    e0: float,
    noise: float,
    noise_model: str,
    noise_scope: str,
    step_sizes: list[float],
) -> tuple[float, float]:
    unit = normalized(direction)
    best_e = e0
    best_step = 0.0
    for step in step_sizes:
        candidate = theta - step * unit
        e = energy(
            n, gates, candidate, hamiltonian,
            noise=noise, noise_model=noise_model, noise_scope=noise_scope,
        )
        if e < best_e:
            best_e = e
            best_step = step
    return e0 - best_e, best_step


def mean_sem(values: Iterable[float]) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(arr.size))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(records: list[dict]) -> list[dict]:
    metric_keys = ("rel_fro", "rel_op", "trace_aligned_rel_fro", "direction_cos", "direction_rel", "energy_drop")
    grouped: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for row in records:
        grouped[(float(row["noise"]), str(row["method"]))].append(row)
    out: list[dict] = []
    for (noise, method), rows in sorted(grouped.items()):
        item: dict[str, float | str | int] = {"noise": noise, "method": method, "n_seeds": len(rows)}
        for key in metric_keys:
            mean, sem = mean_sem(float(row[key]) for row in rows)
            item[f"{key}_mean"] = mean
            item[f"{key}_sem"] = sem
        out.append(item)
    return out


def plot_summary(summary: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.2,
            "lines.linewidth": 1.5,
            "lines.markersize": 4.5,
        }
    )

    metrics = ["local_sld", "wa_qng", "koczor_hs"]
    direction_methods = ["full_sld", "local_sld", "wa_qng", "koczor_hs", "sgd", "adam"]
    styles = {
        "full_sld": ("black", "o", "Full SLD"),
        "local_sld": ("#1f77b4", "o", "Block-local SLD"),
        "wa_qng": ("#ff7f0e", "s", "WA-QNG"),
        "koczor_hs": ("#2ca02c", "^", "Koczor HS"),
        "sgd": ("#7f7f7f", "x", "SGD"),
        "adam": ("#9467bd", "D", "Adam (first step)"),
    }

    lookup = {(float(r["noise"]), str(r["method"])): r for r in summary}
    noises = sorted({float(r["noise"]) for r in summary})
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.35))

    for method in metrics:
        color, marker, label = styles[method]
        vals = [lookup[(x, method)]["trace_aligned_rel_fro_mean"] for x in noises]
        sems = [lookup[(x, method)]["trace_aligned_rel_fro_sem"] for x in noises]
        axes[0].errorbar(noises, vals, yerr=sems, marker=marker, color=color, label=label, capsize=2)
    axes[0].set_title("Metric error vs full SLD")
    axes[0].set_ylabel("trace-aligned relative Frobenius error")

    for method in metrics:
        color, marker, label = styles[method]
        vals = [lookup[(x, method)]["direction_cos_mean"] for x in noises]
        sems = [lookup[(x, method)]["direction_cos_sem"] for x in noises]
        axes[1].errorbar(noises, vals, yerr=sems, marker=marker, color=color, label=label, capsize=2)
    axes[1].set_title("Update agreement with full SLD")
    axes[1].set_ylabel("cosine similarity")
    axes[1].set_ylim(-0.05, 1.05)

    for method in direction_methods:
        color, marker, label = styles[method]
        vals = [lookup[(x, method)]["energy_drop_mean"] for x in noises]
        sems = [lookup[(x, method)]["energy_drop_sem"] for x in noises]
        axes[2].errorbar(noises, vals, yerr=sems, marker=marker, color=color, label=label, capsize=2)
    axes[2].set_title("Best normalized one-step decrease")
    axes[2].set_ylabel("energy decrease")

    for ax in axes:
        ax.set_xlabel("Pauli-Lindblad rate per noise generator")
        ax.grid(alpha=0.25)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=6,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.0,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.28, wspace=0.34)
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_metric_errors(summary: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.5,
            "lines.markersize": 4.5,
        }
    )
    methods = ["local_sld", "wa_qng", "koczor_hs"]
    styles = {
        "local_sld": ("#1f77b4", "o", "Block-local SLD"),
        "wa_qng": ("#ff7f0e", "s", "WA-QNG"),
        "koczor_hs": ("#2ca02c", "^", "Koczor HS"),
    }
    lookup = {(float(r["noise"]), str(r["method"])): r for r in summary}
    noises = sorted({float(r["noise"]) for r in summary})
    panels = [
        ("rel_op", "Relative operator-norm error"),
        ("rel_fro", "Relative Frobenius error"),
        ("trace_aligned_rel_fro", "Trace-aligned Frobenius error"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.15))
    for ax, (key, title) in zip(axes, panels):
        for method in methods:
            color, marker, label = styles[method]
            vals = [lookup[(x, method)][f"{key}_mean"] for x in noises]
            sems = [lookup[(x, method)][f"{key}_sem"] for x in noises]
            ax.errorbar(noises, vals, yerr=sems, marker=marker, color=color, label=label, capsize=2)
        ax.set_title(title)
        ax.set_xlabel("Pauli-Lindblad rate per noise generator")
        ax.set_ylabel("relative error")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.87, bottom=0.28, wspace=0.34)
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-wires", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--entangler", default="chain")
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--noise-levels", default="0,0.0005,0.001,0.002,0.005")
    parser.add_argument("--noise-model", default="local_complete")
    parser.add_argument("--noise-scope", default="gate_local")
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--mu", type=float, default=0.1)
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument("--step-sizes", default="0.01,0.03,0.1,0.2,0.4")
    parser.add_argument("--out-dir", default="small6q_no_shadow_results")
    args = parser.parse_args()

    if args.n_wires > 6:
        raise SystemExit("This exact dense diagnostic is intended for n<=6.")

    seeds = parse_ints(args.seeds)
    noise_levels = parse_floats(args.noise_levels)
    step_sizes = parse_floats(args.step_sizes)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gates = MIXED.build_hea_gates(args.n_wires, args.depth, args.entangler)
    p_qubits = parameter_qubits(gates)
    p = len(p_qubits)
    hamiltonian = LOCAL.heisenberg_matrix(MIXED, args.n_wires)
    ground_energy = float(np.min(np.linalg.eigvalsh(hamiltonian)))
    terms = heisenberg_terms(args.n_wires)

    metadata = {
        "n_wires": args.n_wires,
        "depth": args.depth,
        "n_parameters": p,
        "entangler": args.entangler,
        "hamiltonian": "open-chain Heisenberg sum_i (XX+YY+ZZ)",
        "ground_energy": ground_energy,
        "seeds": seeds,
        "noise_levels": noise_levels,
        "noise_model": args.noise_model,
        "noise_scope": args.noise_scope,
        "theta_scale": args.theta_scale,
        "local_radius": args.radius,
        "local_score_space": "complete Pauli space on each radius-r window (exact reduced SLD)",
        "mu": args.mu,
        "step_sizes": step_sizes,
        "finite_shots": False,
        "shadows": False,
        "implementation_rotation_convention": "R_P(phi)=exp(-i phi P/2)",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    records: list[dict] = []
    t0 = time.time()
    for noise in noise_levels:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            theta = rng.uniform(-args.theta_scale, args.theta_scale, size=p)
            rho = MIXED.simulate_rho(
                args.n_wires, gates, theta,
                lmin=noise, noise_model=args.noise_model, noise_scope=args.noise_scope,
            )
            tangents = MIXED.exact_tangents_param_shift(
                args.n_wires, gates, theta,
                lmin=noise, noise_model=args.noise_model, noise_scope=args.noise_scope,
            )
            gradient = LOCAL.gradient_from_tangents(hamiltonian, tangents)
            e0 = float(np.real(np.trace(hamiltonian @ rho)))

            full_sld = MIXED.sld_qfim_exact(rho, tangents, denom_cutoff=args.denom_cutoff)
            local_sld = local_sld_block_metric(
                rho, tangents, p_qubits,
                n=args.n_wires, radius=args.radius, denom_cutoff=args.denom_cutoff,
            )
            wa = wa_qng_metric(rho, tangents, terms, n=args.n_wires)
            hs = hs_metric(tangents)
            metric_map = {
                "full_sld": full_sld,
                "local_sld": local_sld,
                "wa_qng": wa,
                "koczor_hs": hs,
            }
            u_ref = regularized_direction(full_sld, gradient, args.mu)
            directions = {
                name: regularized_direction(metric, gradient, args.mu)
                for name, metric in metric_map.items()
            }
            directions["sgd"] = gradient.copy()
            # At the first Adam step, bias correction gives sign(g) up to epsilon.
            directions["adam"] = gradient / (np.abs(gradient) + 1e-8)

            for method, direction in directions.items():
                drop, best_step = best_one_step(
                    args.n_wires, gates, theta, hamiltonian, direction,
                    e0=e0, noise=noise, noise_model=args.noise_model,
                    noise_scope=args.noise_scope, step_sizes=step_sizes,
                )
                if method in metric_map:
                    metric = metric_map[method]
                    aligned = trace_aligned_metric(metric, full_sld)
                    rel_fro = rel_norm(metric, full_sld, "fro")
                    rel_op = rel_norm(metric, full_sld, 2)
                    aligned_fro = rel_norm(aligned, full_sld, "fro")
                    trace_ratio = float(np.trace(metric) / max(float(np.trace(full_sld)), 1e-14))
                else:
                    rel_fro = rel_op = aligned_fro = trace_ratio = float("nan")
                records.append(
                    {
                        "noise": noise,
                        "seed": seed,
                        "method": method,
                        "energy": e0,
                        "energy_gap": e0 - ground_energy,
                        "gradient_norm": float(np.linalg.norm(gradient)),
                        "rel_fro": rel_fro,
                        "rel_op": rel_op,
                        "trace_aligned_rel_fro": aligned_fro,
                        "trace_ratio": trace_ratio,
                        "direction_cos": cosine(direction, u_ref),
                        "direction_rel": rel_norm(direction, u_ref, 2),
                        "energy_drop": drop,
                        "best_normalized_step": best_step,
                    }
                )
            print(
                f"noise={noise:.4g} seed={seed} E={e0:.6f} "
                f"local_cos={cosine(directions['local_sld'], u_ref):.4f} "
                f"wa_cos={cosine(directions['wa_qng'], u_ref):.4f} "
                f"hs_cos={cosine(directions['koczor_hs'], u_ref):.4f} "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    summary = aggregate(records)
    write_csv(out_dir / "raw_records.csv", records)
    write_csv(out_dir / "summary.csv", summary)
    (out_dir / "raw_records.json").write_text(json.dumps(records, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_summary(summary, out_dir / "metric_quality_noise_sweep.png")
    plot_metric_errors(summary, out_dir / "metric_error_norms.png")

    print("aggregate mean +/- SEM")
    for noise in noise_levels:
        print(f"\nnoise={noise}")
        for method in ("full_sld", "local_sld", "wa_qng", "koczor_hs", "sgd", "adam"):
            row = next(r for r in summary if float(r["noise"]) == noise and r["method"] == method)
            print(
                f"{method:>10}: cos={row['direction_cos_mean']:.4f}+/-{row['direction_cos_sem']:.4f} "
                f"drop={row['energy_drop_mean']:.5f}+/-{row['energy_drop_sem']:.5f} "
                f"aligned_Ferr={row['trace_aligned_rel_fro_mean']:.4f}+/-"
                f"{row['trace_aligned_rel_fro_sem']:.4f}"
            )
    print(f"\nWrote results to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
