from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SHARED_ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = SHARED_ROOT.parents[1]
if str(SHARED_ROOT) not in sys.path:
    sys.path.insert(0, str(SHARED_ROOT))
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
from qng_modular.bitmask import PauliKey, entangler_layer_pairs, pauli_mul
from qng_modular.matrices import pauli_key_to_dense_matrix
from qng_modular import mixed_sld as mixed

RUNNER_PATH = SHARED_ROOT / "small6q_finite_shot_runner.py"


def import_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


runner = import_from_path("finite_shot_runner_for_diagnostics", RUNNER_PATH)


def mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    sem = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return float(np.mean(arr)), sem


def norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    den = norm(a) * norm(b)
    if den <= 1e-14:
        return float("nan")
    return float(np.dot(a, b) / den)


def build_hea_gates_current(n: int, depth: int, entangler: str):
    gates = []
    tidx = 0
    for layer in range(depth):
        for q in range(n):
            for axis in ("Y", "Z"):
                gates.append(mixed.Gate("rot", (q,), theta_index=tidx, axis=axis))
                tidx += 1
        for c, r in entangler_layer_pairs(n, layer, entangler):
            gates.append(mixed.Gate("cx", (c, r)))
    return gates


def heisenberg_matrix(n: int) -> np.ndarray:
    H = np.zeros((2**n, 2**n), dtype=complex)
    for i in range(n - 1):
        for axis in ("X", "Y", "Z"):
            label = ["I"] * n
            label[i] = axis
            label[i + 1] = axis
            H += mixed.pauli_matrix(tuple(label))
    return 0.5 * (H + H.conj().T)


def rows_for_qubit(q: int, n: int, depth: int) -> list[int]:
    return (
        [2 * n * layer + 2 * q for layer in range(depth)]
        + [2 * n * layer + 2 * q + 1 for layer in range(depth)]
    )


def exact_means(rho: np.ndarray, keys: list[PauliKey], n: int) -> dict[PauliKey, float]:
    out: dict[PauliKey, float] = {}
    for key in keys:
        if key == (0, 0):
            out[key] = 1.0
        else:
            P = pauli_key_to_dense_matrix(key, n)
            out[key] = float(np.real(np.trace(rho @ P)))
    return out


def exact_B(tangents: list[np.ndarray], rows: list[int], basis: list[PauliKey], n: int) -> np.ndarray:
    pmats = [pauli_key_to_dense_matrix(key, n) for key in basis]
    B = np.zeros((len(rows), len(basis)), dtype=float)
    for a, P in enumerate(pmats):
        for row_idx, j in enumerate(rows):
            B[row_idx, a] = float(np.real(np.trace(tangents[j] @ P)))
    return B


def assemble_block_metric(
    rho: np.ndarray,
    tangents: list[np.ndarray],
    *,
    n: int,
    depth: int,
    r: int,
    k: int,
    gamma: float,
) -> tuple[np.ndarray, dict[str, float]]:
    p = 2 * n * depth
    F = np.zeros((p, p), dtype=float)
    basis_sizes = []
    recipe_counts = []
    for q in range(n):
        lo = max(0, q - r)
        hi = min(n - 1, q + r)
        window = list(range(lo, hi + 1))
        basis = runner.local_basis(window, min(k, len(window)))
        needed = runner.product_keys(basis)
        means = exact_means(rho, needed, n)
        A = runner.A_from_means(basis, means)
        rows = rows_for_qubit(q, n, depth)
        B = exact_B(tangents, rows, basis, n)
        F_block = runner.metric_from_AB(A, B, gamma)
        F[np.ix_(rows, rows)] = F_block
        basis_sizes.append(len(basis))
        recipe_counts.append(3 ** len(window))
    return 0.5 * (F + F.T), {
        "basis_mean": float(np.mean(basis_sizes)),
        "N_base": int(sum(recipe_counts)),
        "complete": bool(all(k >= min(n, 2 * r + 1 if r > 0 else 1) for _ in [0])),
    }


def solve_psd(F: np.ndarray, g: np.ndarray, mu: float) -> np.ndarray:
    return runner.psd_solve(F, g, mu)


def gradient_from_tangents(H: np.ndarray, tangents: list[np.ndarray]) -> np.ndarray:
    return np.asarray([np.real(np.trace(H @ X)) for X in tangents], dtype=float)


def complete_flag(n: int, r: int, k: int) -> bool:
    for q in range(n):
        lo = max(0, q - r)
        hi = min(n - 1, q + r)
        if k < (hi - lo + 1):
            return False
    return True


def exact_one_seed(seed: int, args: argparse.Namespace) -> list[dict]:
    rng = np.random.default_rng(seed)
    gates = build_hea_gates_current(args.n, args.depth, args.entangler)
    p = 2 * args.n * args.depth
    theta = rng.uniform(-args.theta_scale, args.theta_scale, size=p)
    H = heisenberg_matrix(args.n)

    rho0 = mixed.simulate_rho(
        args.n, gates, theta, lmin=0.0, noise_scope=args.noise_scope, noise_model=args.noise_model
    )
    x0 = mixed.exact_tangents_param_shift(
        args.n, gates, theta, lmin=0.0, noise_scope=args.noise_scope, noise_model=args.noise_model
    )
    F0_exact = mixed.sld_qfim_exact(rho0, x0, denom_cutoff=args.denom_cutoff)
    g0 = gradient_from_tangents(H, x0)
    u0_exact = solve_psd(F0_exact, g0, args.mu)

    rhoe = mixed.simulate_rho(
        args.n, gates, theta, lmin=args.lmin_exact, noise_scope=args.noise_scope, noise_model=args.noise_model
    )
    xe = mixed.exact_tangents_param_shift(
        args.n, gates, theta, lmin=args.lmin_exact, noise_scope=args.noise_scope, noise_model=args.noise_model
    )
    Fe_exact = mixed.sld_qfim_exact(rhoe, xe, denom_cutoff=args.denom_cutoff)
    ge = gradient_from_tangents(H, xe)
    ue_exact = solve_psd(Fe_exact, ge, args.mu)

    delta_g = ge - g0
    R_GD = norm(delta_g) / max(norm(g0), 1e-14)
    exact_A = norm(delta_g - (Fe_exact - F0_exact) @ u0_exact) / max(norm(delta_g), 1e-14)
    exact_R = norm(ue_exact - u0_exact) / max(norm(u0_exact), 1e-14)
    rows = [{
        "seed": seed,
        "geometry": "Exact global SLD",
        "complete": "yes",
        "N_base": "dense",
        "A_eta": exact_A,
        "R_GD": R_GD,
        "R_geom": exact_R,
        "E_eta": 0.0,
        "cos": 1.0,
    }]

    for r, k in [(0, 1), (1, 2), (1, 3), (2, 2), (2, 3)]:
        F0, stats0 = assemble_block_metric(
            rho0, x0, n=args.n, depth=args.depth, r=r, k=k, gamma=args.gamma
        )
        Fe, statse = assemble_block_metric(
            rhoe, xe, n=args.n, depth=args.depth, r=r, k=k, gamma=args.gamma
        )
        u0 = solve_psd(F0, g0, args.mu)
        ue = solve_psd(Fe, ge, args.mu)
        A_eta = norm(delta_g - (Fe - F0) @ u0) / max(norm(delta_g), 1e-14)
        R_geom = norm(ue - u0) / max(norm(u0), 1e-14)
        E_eta = norm(ue - ue_exact) / max(norm(ue_exact), 1e-14)
        rows.append({
            "seed": seed,
            "geometry": f"r={r},k_S={k}",
            "r": r,
            "k": k,
            "complete": "yes" if complete_flag(args.n, r, k) else "no",
            "N_base": statse["N_base"],
            "basis_mean": statse["basis_mean"],
            "A_eta": A_eta,
            "R_GD": R_GD,
            "R_geom": R_geom,
            "E_eta": E_eta,
            "cos": cosine(ue, ue_exact),
        })
    return rows


def summarize_exact(records: list[dict]) -> list[dict]:
    order = ["Exact global SLD", "r=0,k_S=1", "r=1,k_S=2", "r=1,k_S=3", "r=2,k_S=2", "r=2,k_S=3"]
    out = []
    for geom in order:
        recs = [r for r in records if r["geometry"] == geom]
        if not recs:
            continue
        row = {"geometry": geom, "complete": recs[0]["complete"], "N_base": recs[0]["N_base"]}
        for key in ("A_eta", "R_GD", "R_geom", "E_eta", "cos"):
            m, s = mean_sem([float(r[key]) for r in recs])
            row[f"{key}_mean"] = m
            row[f"{key}_sem"] = s
        out.append(row)
    return out


def run_exact(args: argparse.Namespace, out_dir: Path) -> None:
    records = []
    for seed in args.seeds:
        print(f"exact seed={seed}", flush=True)
        records.extend(exact_one_seed(seed, args))
    summary = summarize_exact(records)
    (out_dir / "exact_local_sld_fixed_raw.json").write_text(json.dumps({"args": vars(args), "records": records}, indent=2))
    write_csv(out_dir / "exact_local_sld_fixed_summary.csv", summary)
    print("exact-data corrected summary")
    for row in summary:
        print(
            f"{row['geometry']:>16} complete={row['complete']} Nbase={row['N_base']} "
            f"A={row['A_eta_mean']:.3f}±{row['A_eta_sem']:.3f} "
            f"RGD={row['R_GD_mean']:.3f}±{row['R_GD_sem']:.3f} "
            f"R={row['R_geom_mean']:.3f}±{row['R_geom_sem']:.3f} "
            f"E={row['E_eta_mean']:.3f}±{row['E_eta_sem']:.3f} "
            f"cos={row['cos_mean']:.3f}±{row['cos_sem']:.3f}",
            flush=True,
        )


def finite_one_seed(seed: int, args: argparse.Namespace) -> list[dict]:
    H = runner.base.make_paulisum(args.hamiltonian, args.n, )
    model = runner.base.make_noise_model(args.noise_model, args.n, args.lmin_finite, args.two_qubit_lmin, args.entangler)
    p = 2 * args.n * args.depth
    theta = np.random.default_rng(seed).uniform(-args.theta_scale, args.theta_scale, size=p)
    grad, grad_shots = runner.noisy_energy_paramshift_grad_qiskit_runtime_bind(
        theta,
        model,
        args.n,
        args.depth,
        H,
        args.grad_shots,
        seed=seed * 100000 + 123,
        entangler=args.entangler,
        noise_scope=args.noise_scope,
        noise_injection=args.noise_injection,
    )
    updates: dict[tuple[int, int], np.ndarray] = {}
    rows: list[dict] = []
    for r, k in [(1, 2), (1, 3), (2, 2), (2, 3)]:
        t0 = time.time()
        blocks, metric_shots, stats = runner.build_block_metrics(
            theta,
            model=model,
            n=args.n,
            depth=args.depth,
            k=k,
            block_radius=r,
            shots_A_per_recipe=args.shots_A,
            shots_B_per_recipe=args.shots_B,
            seed=seed * 100000 + 777 + 100 * r + k,
            entangler=args.entangler,
            noise_scope=args.noise_scope,
            noise_injection=args.noise_injection,
            gamma=args.gamma,
        )
        update = runner.solve_block_metrics(blocks, grad, args.mu)
        updates[(r, k)] = update
        rows.append({
            "seed": seed,
            "r": r,
            "k": k,
            "complete": "yes" if complete_flag(args.n, r, k) else "no",
            "grad_shots": int(grad_shots),
            "metric_shots": int(metric_shots),
            "wall_sec": time.time() - t0,
            "basis_mean": float(stats["block_basis_mean"]),
            "recipes_mean": float(stats["block_recipes_mean"]),
            "N_base": int(round(args.n * stats["block_recipes_mean"])),
            "update_norm": norm(update),
            "g_dot_u": float(np.dot(grad, update)),
        })

    comparisons = [
        ("r2_vs_r1_k2", (2, 2), (1, 2)),
        ("r2_vs_r1_k3", (2, 3), (1, 3)),
        ("k3_vs_k2_r1", (1, 3), (1, 2)),
        ("k3_vs_k2_r2", (2, 3), (2, 2)),
    ]
    for name, a, b in comparisons:
        ua = updates[a]
        ub = updates[b]
        rows.append({
            "seed": seed,
            "comparison": name,
            "rel_update_diff": norm(ua - ub) / max(norm(ub), 1e-14),
            "cos": cosine(ua, ub),
        })
    return rows


def summarize_finite(records: list[dict]) -> tuple[list[dict], list[dict]]:
    config_rows = [r for r in records if "r" in r]
    comp_rows = [r for r in records if "comparison" in r]
    configs = []
    for r, k in [(1, 2), (1, 3), (2, 2), (2, 3)]:
        recs = [x for x in config_rows if x["r"] == r and x["k"] == k]
        row = {
            "config": f"r={r},k_S={k}",
            "complete": recs[0]["complete"],
            "metric_shots": recs[0]["metric_shots"],
            "N_base": recs[0]["N_base"],
        }
        for key in ("basis_mean", "recipes_mean", "update_norm", "g_dot_u"):
            m, s = mean_sem([float(x[key]) for x in recs])
            row[f"{key}_mean"] = m
            row[f"{key}_sem"] = s
        configs.append(row)

    comps = []
    for name in ["r2_vs_r1_k2", "r2_vs_r1_k3", "k3_vs_k2_r1", "k3_vs_k2_r2"]:
        recs = [x for x in comp_rows if x["comparison"] == name]
        row = {"comparison": name}
        for key in ("rel_update_diff", "cos"):
            m, s = mean_sem([float(x[key]) for x in recs])
            row[f"{key}_mean"] = m
            row[f"{key}_sem"] = s
        comps.append(row)
    return configs, comps


def run_finite(args: argparse.Namespace, out_dir: Path) -> None:
    records = []
    for seed in args.seeds:
        print(f"finite seed={seed}", flush=True)
        records.extend(finite_one_seed(seed, args))
    configs, comps = summarize_finite(records)
    (out_dir / "finite_rk_fixed_raw.json").write_text(json.dumps({"args": vars(args), "records": records}, indent=2))
    write_csv(out_dir / "finite_rk_fixed_summary.csv", configs)
    write_csv(out_dir / "finite_update_change_fixed_summary.csv", comps)
    print("finite-shot corrected configuration summary")
    for row in configs:
        print(
            f"{row['config']:>10} complete={row['complete']} shots={row['metric_shots']} "
            f"Nbase={row['N_base']} basis={row['basis_mean_mean']:.1f} "
            f"gTu={row['g_dot_u_mean']:.3f}±{row['g_dot_u_sem']:.3f}",
            flush=True,
        )
    print("finite-shot corrected update-change summary")
    for row in comps:
        print(
            f"{row['comparison']:>14}: rel={row['rel_update_diff_mean']:.3f}±{row['rel_update_diff_sem']:.3f} "
            f"cos={row['cos_mean']:.3f}±{row['cos_sem']:.3f}",
            flush=True,
        )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = sorted({k for row in rows for k in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["exact", "finite", "both"], default="both")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",") if x], default=[1, 2, 3])
    p.add_argument("--entangler", default="chain")
    p.add_argument("--hamiltonian", default="heisenberg")
    p.add_argument("--noise-model", default="local_complete")
    p.add_argument("--noise-scope", default="gate_local")
    p.add_argument("--noise-injection", default="aer_native")
    p.add_argument("--lmin-exact", type=float, default=0.005)
    p.add_argument("--lmin-finite", type=float, default=0.0005)
    p.add_argument("--two-qubit-lmin", type=float, default=-1.0)
    p.add_argument("--mu", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--theta-scale", type=float, default=0.7)
    p.add_argument("--denom-cutoff", type=float, default=1e-12)
    p.add_argument("--grad-shots", type=int, default=128)
    p.add_argument("--shots-A", type=int, default=16)
    p.add_argument("--shots-B", type=int, default=16)
    p.add_argument("--out-dir", default="tmp_results/block_local_sld_fixed_mapping_rerun")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("exact", "both"):
        run_exact(args, out_dir)
    if args.mode in ("finite", "both"):
        run_finite(args, out_dir)
    print(f"\nwrote outputs under {out_dir}")


if __name__ == "__main__":
    main()
