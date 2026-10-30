from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS_ROOT = HERE.parent
PACKAGE_ROOT = EXPERIMENTS_ROOT.parent
SHARED_ROOT = EXPERIMENTS_ROOT / "shared"
sys.path.insert(0, str(SHARED_ROOT))
sys.path.insert(0, str(EXPERIMENTS_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT))

import finite_shot_metric_fidelity_6q as fidelity
import small6q_finite_shot_runner as finite_runner


diag = fidelity.diag
runner = finite_runner
mixed = fidelity.mixed


N = 6
DEPTH = 4
P = 2 * N * DEPTH
ETA = 5e-4
RADIUS = 1
K = 3
GAMMA = 0.3
MU = 0.3
THETA_SCALE = 0.35
SHOTS_A = 8
SHOTS_B = 8
GRAD_SHOTS = 384
HAMILTONIAN_GROUPS = 3
H_COVERAGE = math.ceil(GRAD_SHOTS / HAMILTONIAN_GROUPS)
SEEDS = tuple(range(1, 11))
OUT_DIR = Path("outcomes/small6q_curvature_diagnostic_eta0005_g03_mu03")


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    den = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / den) if den > 1e-14 else float("nan")


def lambda_max_blocks(blocks: list[dict]) -> float:
    return max(
        float(np.linalg.eigvalsh(0.5 * (block["F"] + block["F"].T))[-1])
        for block in blocks
    )


def population_blocks(F: np.ndarray) -> list[dict]:
    blocks = []
    for spec in runner.block_specs(N, DEPTH, K, RADIUS):
        rows = list(spec["rows"])
        blocks.append({"rows": rows, "F": F[np.ix_(rows, rows)]})
    return blocks


def t95_halfwidth(values: list[float]) -> float:
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        return 0.0
    # Student-t critical values for df=1,...,30; only df=9 is used here.
    tcrit = {9: 2.2621571627409915}.get(x.size - 1, 1.96)
    return float(tcrit * np.std(x, ddof=1) / np.sqrt(x.size))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gates = diag.build_hea_gates_current(N, DEPTH, "chain")
    H_dense = diag.heisenberg_matrix(N)
    H_runner = runner.base.make_paulisum("heisenberg", N)
    model = runner.base.make_noise_model("local_complete", N, ETA, -1.0, "chain")
    rows: list[dict] = []

    for seed in SEEDS:
        print(f"seed {seed}/{SEEDS[-1]}", flush=True)
        theta = np.random.default_rng(seed).uniform(-THETA_SCALE, THETA_SCALE, size=P)

        rho = mixed.simulate_rho(
            N,
            gates,
            theta,
            lmin=ETA,
            noise_scope="gate_local",
            noise_model="local_complete",
        )
        tangents = mixed.exact_tangents_param_shift(
            N,
            gates,
            theta,
            lmin=ETA,
            noise_scope="gate_local",
            noise_model="local_complete",
        )
        F_pop, _ = diag.assemble_block_metric(
            rho,
            tangents,
            n=N,
            depth=DEPTH,
            r=RADIUS,
            k=K,
            gamma=GAMMA,
        )
        g_pop = diag.gradient_from_tangents(H_dense, tangents)
        pop_blocks = population_blocks(F_pop)
        u_pop = runner.solve_block_metrics(pop_blocks, g_pop, MU)
        u_pop_ridge = g_pop / MU

        g_hat, empirical_blocks, metric_shots, _stats = runner.build_block_metrics_joint_grad(
            theta,
            H_runner,
            model=model,
            n=N,
            depth=DEPTH,
            k=K,
            block_radius=RADIUS,
            shots_A_per_recipe=SHOTS_A,
            shots_B_per_recipe=SHOTS_B,
            seed=seed * 100000 + 1777,
            entangler="chain",
            noise_scope="gate_local",
            noise_injection="aer_native",
            gamma=GAMMA,
            metric_kind="sld",
            joint_min_h_coverage=H_COVERAGE,
            recipe_batch_size=16,
        )
        u_hat = runner.solve_block_metrics(empirical_blocks, g_hat, MU)
        u_hat_ridge = g_hat / MU
        u_hat_population_gradient = runner.solve_block_metrics(empirical_blocks, g_pop, MU)

        pop_lam = lambda_max_blocks(pop_blocks)
        emp_lam = lambda_max_blocks(empirical_blocks)
        rows.append(
            {
                "seed": seed,
                "population_lambda_max_over_mu": pop_lam / MU,
                "population_block_vs_ridge_cosine": cosine(u_pop, u_pop_ridge),
                "population_relative_direction_change": float(
                    np.linalg.norm(u_pop - u_pop_ridge) / max(np.linalg.norm(u_pop_ridge), 1e-14)
                ),
                "empirical_lambda_max_over_mu": emp_lam / MU,
                "empirical_block_vs_ridge_cosine": cosine(u_hat, u_hat_ridge),
                "empirical_relative_direction_change": float(
                    np.linalg.norm(u_hat - u_hat_ridge) / max(np.linalg.norm(u_hat_ridge), 1e-14)
                ),
                "empirical_vs_population_metric_direction_cosine": cosine(
                    u_hat_population_gradient, u_pop
                ),
                "empirical_vs_population_metric_relative_direction_error": float(
                    np.linalg.norm(u_hat_population_gradient - u_pop)
                    / max(np.linalg.norm(u_pop), 1e-14)
                ),
                "metric_shots": int(metric_shots),
            }
        )

    fields = list(rows[0])
    with (OUT_DIR / "curvature_by_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "configuration": {
            "n": N,
            "depth": DEPTH,
            "eta": ETA,
            "radius": RADIUS,
            "k_S": K,
            "gamma": GAMMA,
            "mu": MU,
            "shots_A_per_setting": SHOTS_A,
            "shots_B_per_setting": SHOTS_B,
            "seeds": list(SEEDS),
        }
    }
    for key in fields[1:-1]:
        values = [float(row[key]) for row in rows]
        summary[key] = {
            "mean": float(np.mean(values)),
            "ci95_halfwidth_t": t95_halfwidth(values),
        }
    summary["metric_shots"] = int(rows[0]["metric_shots"])
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    with (OUT_DIR / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["diagnostic", "mean", "ci95_halfwidth_t"])
        for key, value in summary.items():
            if isinstance(value, dict) and "mean" in value:
                writer.writerow([key, value["mean"], value["ci95_halfwidth_t"]])

    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
