from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKAGE_ROOT = ROOT.parent
RUNNER = ROOT / "shared" / "fast16q_finite_shot_runner.py"
PLOTTER = ROOT / "paper" / "plot_finite_shot_results.py"
DEFAULTS = {
    "block_sld": {"lr": 0.125, "mu": 0.6, "gamma": 0.6},
    "sgd": {"lr": 0.5, "mu": 0.3, "gamma": 0.3},
    "adam": {"lr": 0.6, "mu": 0.3, "gamma": 0.3},
    "wa_qng_shadow": {"lr": 0.1, "mu": 0.3, "gamma": 0.3},
}


def parse_csv(raw: str) -> list[str]:
    return [value.strip() for value in raw.split(",") if value.strip()]


def complete(run_dir: Path, steps: int) -> bool:
    result = run_dir / "result.json"
    if not result.exists():
        return False
    try:
        records = json.loads(result.read_text())["records"]
    except (KeyError, json.JSONDecodeError):
        return False
    return bool(records) and int(records[-1]["step"]) >= steps


def command(method: str, seed: int, run_dir: Path, steps: int) -> list[str]:
    hp = DEFAULTS[method]
    result = [
        sys.executable, "-u", str(RUNNER),
        "--method", method,
        "--n-wires", "16",
        "--depth", "6",
        "--steps", str(steps),
        "--seed", str(seed),
        "--lmin", "0.0005",
        "--lr", str(hp["lr"]),
        "--mu", str(hp["mu"]),
        "--gamma", str(hp["gamma"]),
        "--radius", "1",
        "--k", "3",
        "--refresh", "10",
        "--grad-shots", "1536",
        "--energy-shots", "1024",
        "--shots-A", "128",
        "--shots-B", "64",
        "--wa-snapshots", "1024",
        "--noise-trajectories", "16",
        "--theta-scale", "0.35",
        "--out-dir", str(run_dir),
    ]
    if (run_dir / "checkpoint.pkl").exists() and not complete(run_dir, steps):
        result.append("--resume")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", default="2,3,4,5,6,7,8,9", help="Comma-separated seeds."
    )
    parser.add_argument(
        "--methods",
        default="block_sld,sgd,adam,wa_qng_shadow",
        help="Comma-separated subset of block_sld, sgd, adam, wa_qng_shadow.",
    )
    parser.add_argument("--steps", type=int, default=150, help="Optimization steps.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel run jobs.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PACKAGE_ROOT / "results_16q",
        help="Output directory.",
    )
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args()

    seeds = [int(value) for value in parse_csv(args.seeds)]
    methods = parse_csv(args.methods)
    invalid = sorted(set(methods) - set(DEFAULTS))
    if invalid:
        raise ValueError(f"Unsupported methods: {invalid}")
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [(method, seed) for method in methods for seed in seeds]

    def run(job: tuple[str, int]) -> tuple[str, int, int]:
        method, seed = job
        run_dir = out_root / method / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        if complete(run_dir, args.steps):
            return method, seed, 0
        env = os.environ.copy()
        env.update({
            "MPLCONFIGDIR": "/tmp/mpl",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        with (run_dir / "run.log").open("a") as handle:
            result = subprocess.run(
                command(method, seed, run_dir, args.steps),
                cwd=ROOT,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return method, seed, int(result.returncode)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for method, seed, returncode in pool.map(run, jobs):
            print(
                f"method={method} seed={seed}: "
                f"{'ok' if returncode == 0 else 'FAILED'}",
                flush=True,
            )
            if returncode:
                raise SystemExit(returncode)

    if not args.skip_plot:
        subprocess.run(
            [
                sys.executable,
                str(PLOTTER),
                str(out_root),
                "--methods",
                ",".join(methods),
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
