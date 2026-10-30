from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKAGE_ROOT = ROOT.parent
RUNNER = ROOT / "shared" / "small6q_finite_shot_runner.py"
PLOTTER = HERE / "plot_finite_shot_results.py"
RESULT = "block_local_sld_12q_raw.json"


def parse_csv(raw: str) -> list[str]:
    return [value.strip() for value in raw.split(",") if value.strip()]


def command(seed: int, methods: str, out_dir: Path, steps: int) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(RUNNER),
        "--n-wires", "12",
        "--depth", "6",
        "--steps", str(steps),
        "--seed", str(seed),
        "--methods", methods,
        "--hamiltonian", "heisenberg",
        "--entangler", "chain",
        "--noise-model", "local_complete",
        "--noise-scope", "gate_local",
        "--noise-injection", "aer_native",
        "--lmin", "0.0005",
        "--k", "3",
        "--block-radius", "1",
        "--metric-refresh", "10",
        "--block-refresh-acquisition", "joint",
        "--shot-accounting", "executed",
        "--hamiltonian-qwc-groups", "3",
        "--grad-shots", "1536",
        "--energy-shots", "1024",
        "--shots-A-per-recipe", "128",
        "--shots-B-per-recipe", "64",
        "--wa-shadow-snapshots", "576",
        "--koczor-shots-per-overlap", "64",
        "--lr-sgd", "0.3",
        "--lr-adam", "0.25",
        "--lr-block", "0.2",
        "--lr-wa", "0.2",
        "--lr-koczor", "0.2",
        "--mu-block", "0.1",
        "--mu-wa", "0.3",
        "--mu-koczor", "0.3",
        "--gamma", "0.01",
        "--update-clip", "0",
        "--theta-scale", "0.35",
        "--skip-final-plots",
        "--out-dir", str(out_dir),
        "--fixed-out-dir",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", default="1,2,3,4,5,6,7,8", help="Comma-separated seeds."
    )
    parser.add_argument(
        "--methods",
        default="sgd,adam,block_sld,wa_qng_shadow,koczor_hs",
        help="Comma-separated methods.",
    )
    parser.add_argument("--steps", type=int, default=150, help="Optimization steps.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel seed jobs.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PACKAGE_ROOT / "results_12q",
        help="Output directory.",
    )
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args()

    seeds = [int(value) for value in parse_csv(args.seeds)]
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    def run(seed: int) -> tuple[int, int]:
        run_dir = out_root / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        if (run_dir / RESULT).exists():
            return seed, 0
        with (run_dir / "run.log").open("w") as handle:
            result = subprocess.run(
                command(seed, args.methods, run_dir, args.steps),
                cwd=ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return seed, int(result.returncode)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed, returncode in pool.map(run, seeds):
            print(f"seed={seed}: {'ok' if returncode == 0 else 'FAILED'}", flush=True)
            if returncode:
                raise SystemExit(returncode)

    if not args.skip_plot:
        subprocess.run(
            [
                sys.executable,
                str(PLOTTER),
                str(out_root),
                "--methods",
                args.methods,
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
