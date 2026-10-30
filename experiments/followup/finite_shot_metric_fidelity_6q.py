from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


QNG_ROOT = Path(__file__).resolve().parent.parent
DIAG_PATH = QNG_ROOT / "shared" / "block_local_diagnostics.py"


def import_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


diag = import_from_path("block_local_fidelity_diag", DIAG_PATH)
runner = diag.runner
mixed = diag.mixed


def parse_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def op_norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x, ord=2))


def fro_norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x, ord="fro"))


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    den = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / den) if den > 1e-14 else float("nan")


def dense_from_blocks(blocks: list[dict], p: int) -> np.ndarray:
    out = np.zeros((p, p), dtype=float)
    for block in blocks:
        rows = list(block["rows"])
        out[np.ix_(rows, rows)] = np.asarray(block["F"], dtype=float)
    return 0.5 * (out + out.T)


def mean_sem(values: list[float]) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    sem = float(np.std(x, ddof=1) / math.sqrt(x.size)) if x.size > 1 else 0.0
    return float(np.mean(x)), sem


def run(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    records: list[dict] = []
    n = args.n
    depth = args.depth
    p = 2 * n * depth
    gates = diag.build_hea_gates_current(n, depth, args.entangler)
    H_dense = diag.heisenberg_matrix(n)
    H_runner = runner.base.make_paulisum(args.hamiltonian, n)
    model = runner.base.make_noise_model(
        args.noise_model,
        n,
        args.eta,
        args.two_qubit_eta,
        args.entangler,
    )

    for init_seed in args.init_seeds:
        print(f"population reference: initialization {init_seed}", flush=True)
        theta = np.random.default_rng(init_seed).uniform(
            -args.theta_scale, args.theta_scale, size=p
        )
        rho = mixed.simulate_rho(
            n,
            gates,
            theta,
            lmin=args.eta,
            noise_scope=args.noise_scope,
            noise_model=args.noise_model,
        )
        tangents = mixed.exact_tangents_param_shift(
            n,
            gates,
            theta,
            lmin=args.eta,
            noise_scope=args.noise_scope,
            noise_model=args.noise_model,
        )
        F_pop, _ = diag.assemble_block_metric(
            rho,
            tangents,
            n=n,
            depth=depth,
            r=args.radius,
            k=args.k,
            gamma=args.gamma,
        )
        g_pop = diag.gradient_from_tangents(H_dense, tangents)
        u_pop = diag.solve_psd(F_pop, g_pop, args.mu)
        pop_op = max(op_norm(F_pop), 1e-14)
        pop_fro = max(fro_norm(F_pop), 1e-14)
        pop_u = max(float(np.linalg.norm(u_pop)), 1e-14)

        for base_shots in args.base_shots:
            for rep in range(args.measurement_reps):
                measurement_seed = (
                    args.measurement_seed_offset
                    + 1_000_000 * init_seed
                    + 10_000 * base_shots
                    + rep
                )
                print(
                    f"  base={base_shots:4d}, repetition={rep + 1}/{args.measurement_reps}",
                    flush=True,
                )
                _g_hat, blocks, metric_shots, stats = runner.build_block_metrics_joint_grad(
                    theta,
                    H_runner,
                    model=model,
                    n=n,
                    depth=depth,
                    k=args.k,
                    block_radius=args.radius,
                    shots_A_per_recipe=2 * base_shots,
                    shots_B_per_recipe=base_shots,
                    seed=measurement_seed,
                    entangler=args.entangler,
                    noise_scope=args.noise_scope,
                    noise_injection=args.noise_injection,
                    gamma=args.gamma,
                    joint_min_h_coverage=args.hamiltonian_coverage_factor * base_shots,
                    recipe_batch_size=args.recipe_batch_size,
                )
                F_hat = dense_from_blocks(blocks, p)
                u_hat = diag.solve_psd(F_hat, g_pop, args.mu)
                dF = F_hat - F_pop
                records.append(
                    {
                        "init_seed": init_seed,
                        "measurement_rep": rep,
                        "base_shots": base_shots,
                        "shots_A_per_setting": 2 * base_shots,
                        "shots_B_per_setting": base_shots,
                        "metric_shots": int(metric_shots),
                        "A_shots": int(stats["A_shots"]),
                        "joint_grad_B_shots": int(stats["joint_grad_B_shots"]),
                        "gamma": args.gamma,
                        "mu": args.mu,
                        "relative_operator_error": op_norm(dF) / pop_op,
                        "relative_frobenius_error": fro_norm(dF) / pop_fro,
                        "update_cosine": cosine(u_hat, u_pop),
                        "relative_update_error": float(np.linalg.norm(u_hat - u_pop)) / pop_u,
                    }
                )

    summary: list[dict] = []
    for base_shots in args.base_shots:
        rows = [r for r in records if r["base_shots"] == base_shots]
        row: dict[str, float | int] = {
            "base_shots": base_shots,
            "shots_A_per_setting": 2 * base_shots,
            "shots_B_per_setting": base_shots,
            "metric_shots_mean": float(np.mean([r["metric_shots"] for r in rows])),
            "samples": len(rows),
        }
        for key in (
            "relative_operator_error",
            "relative_frobenius_error",
            "update_cosine",
            "relative_update_error",
        ):
            mean, sem = mean_sem([float(r[key]) for r in rows])
            row[f"{key}_mean"] = mean
            row[f"{key}_sem"] = sem
        summary.append(row)
    return records, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary: list[dict], path: Path, selected_base_shots: int) -> None:
    x = np.asarray([r["base_shots"] for r in summary], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))

    y = np.asarray([r["relative_operator_error_mean"] for r in summary])
    e = np.asarray([r["relative_operator_error_sem"] for r in summary])
    axes[0].errorbar(x, y, yerr=e, color="black", marker="o", linewidth=1.4, capsize=2)
    axes[0].set_ylabel(r"Relative operator-norm error")

    y = np.asarray([r["update_cosine_mean"] for r in summary])
    e = np.asarray([r["update_cosine_sem"] for r in summary])
    axes[1].errorbar(x, y, yerr=e, color="black", marker="s", linewidth=1.4, capsize=2)
    axes[1].set_ylabel("Update-direction cosine")
    axes[1].set_ylim(min(0.0, float(np.nanmin(y - e)) - 0.05), 1.02)

    for ax in axes:
        ax.axvline(selected_base_shots, color="0.55", linestyle="--", linewidth=1.0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in x])
        ax.set_xlabel(r"Base shots $s$ ($N_A=2s$, $N_B=s$)")
        ax.grid(alpha=0.2, linewidth=0.5)

    axes[0].set_title("(a) Metric fidelity")
    axes[1].set_title("(b) Direction agreement")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--radius", type=int, default=1)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--eta", type=float, default=0.005)
    p.add_argument("--two-qubit-eta", type=float, default=-1.0)
    p.add_argument("--gamma", type=float, default=0.01)
    p.add_argument("--mu", type=float, default=0.1)
    p.add_argument("--base-shots", type=parse_ints, default=[16, 32, 64, 128, 256])
    p.add_argument("--selected-base-shots", type=int, default=64)
    p.add_argument("--init-seeds", type=parse_ints, default=[1, 2, 3, 4, 5])
    p.add_argument("--measurement-reps", type=int, default=3)
    p.add_argument("--measurement-seed-offset", type=int, default=73_000_000)
    p.add_argument("--hamiltonian-coverage-factor", type=int, default=8)
    p.add_argument("--recipe-batch-size", type=int, default=16)
    p.add_argument("--theta-scale", type=float, default=0.35)
    p.add_argument("--entangler", default="chain")
    p.add_argument("--hamiltonian", default="heisenberg")
    p.add_argument("--noise-model", default="local_complete")
    p.add_argument("--noise-scope", default="gate_local")
    p.add_argument("--noise-injection", default="aer_native")
    p.add_argument("--out-dir", default="outcomes/finite_shot_metric_fidelity_6q")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, summary = run(args)
    payload = {"args": vars(args), "records": records, "summary": summary}
    (out_dir / "finite_shot_metric_fidelity.json").write_text(json.dumps(payload, indent=2))
    write_csv(out_dir / "finite_shot_metric_fidelity_raw.csv", records)
    write_csv(out_dir / "finite_shot_metric_fidelity_summary.csv", summary)
    plot_summary(
        summary,
        out_dir / "finite_shot_metric_fidelity.pdf",
        args.selected_base_shots,
    )
    print("\nSummary", flush=True)
    for row in summary:
        print(
            f"s={row['base_shots']:4d} "
            f"op={row['relative_operator_error_mean']:.3f}±{row['relative_operator_error_sem']:.3f} "
            f"cos={row['update_cosine_mean']:.3f}±{row['update_cosine_sem']:.3f} "
            f"du={row['relative_update_error_mean']:.3f}±{row['relative_update_error_sem']:.3f} "
            f"metric_shots={row['metric_shots_mean']:.0f}",
            flush=True,
        )
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
