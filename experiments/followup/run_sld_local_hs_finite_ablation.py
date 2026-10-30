from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "shared" / "small6q_finite_shot_runner.py"
DEFAULT_SEEDS = tuple(range(1, 11))


def command(
    seed: int,
    out: Path,
    noise: float,
    *,
    learning_rate: float,
    mu: float,
    gamma: float,
) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(RUNNER),
        "--n-wires",
        "6",
        "--depth",
        "4",
        "--steps",
        "100",
        "--seed",
        str(seed),
        "--methods",
        "block_sld,block_local_hs",
        "--hamiltonian",
        "heisenberg",
        "--lmin",
        str(noise),
        "--metric-refresh",
        "10",
        "--shot-accounting",
        "executed",
        "--grad-shots",
        "384",
        "--energy-shots",
        "256",
        "--shots-A-per-recipe",
        "8",
        "--shots-B-per-recipe",
        "8",
        "--lr-block",
        str(learning_rate),
        "--mu-block",
        str(mu),
        "--gamma",
        str(gamma),
        "--update-clip",
        "0",
        "--theta-scale",
        "0.35",
        "--fast-dense-objective",
        "--skip-final-plots",
        "--out-dir",
        str(out),
        "--fixed-out-dir",
    ]


def run(job: tuple[int, Path, float, float, float, float]) -> tuple[int, int]:
    seed, root, noise, learning_rate, mu, gamma = job
    out = root / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    result = out / "block_local_sld_12q_raw.json"
    if result.exists():
        return seed, 0
    with (out / "run.log").open("w") as handle:
        code = subprocess.run(
            command(
                seed,
                out,
                noise,
                learning_rate=learning_rate,
                mu=mu,
                gamma=gamma,
            ),
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
        ).returncode
    return seed, code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise", type=float, default=0.002)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--mu", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "small6q_sld_local_hs_finite_ablation_results",
    )
    args = parser.parse_args()
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    jobs = [
        (
            seed,
            out_root,
            float(args.noise),
            float(args.learning_rate),
            float(args.mu),
            float(args.gamma),
        )
        for seed in seeds
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed, code in pool.map(run, jobs):
            print(f"seed={seed}: {'ok' if code == 0 else 'FAILED'}", flush=True)
            if code:
                raise SystemExit(code)


if __name__ == "__main__":
    main()
