from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import sys
from pathlib import Path


EXPERIMENTS_ROOT = Path(__file__).resolve().parent.parent
RUNNER = EXPERIMENTS_ROOT / "shared" / "small6q_finite_shot_runner.py"
METHODS = ("sgd", "adam", "block_sld", "wa_qng_shadow", "koczor_hs")
RESULT = "block_local_sld_12q_raw.json"


def parse_csv(raw: str, cast):
    return [cast(value.strip()) for value in raw.split(",") if value.strip()]


def command(noise: float, seed: int, method: str, out: Path) -> list[str]:
    steps = 40 if method == "koczor_hs" else 100
    return [
        sys.executable,
        "-u",
        str(RUNNER),
        "--n-wires", "6",
        "--depth", "4",
        "--steps", str(steps),
        "--seed", str(seed),
        "--methods", method,
        "--hamiltonian", "heisenberg",
        "--hamiltonian-qwc-groups", "3",
        "--lmin", str(noise),
        "--k", "3",
        "--block-radius", "1",
        "--metric-refresh", "10",
        "--block-refresh-acquisition", "joint",
        "--shot-accounting", "executed",
        "--grad-shots", "384",
        "--energy-shots", "256",
        "--shots-A-per-recipe", "8",
        "--shots-B-per-recipe", "8",
        "--wa-shadow-snapshots", "128",
        "--koczor-shots-per-overlap", "64",
        "--lr-sgd", "0.5",
        "--lr-adam", "0.5",
        "--lr-block", "0.2",
        "--lr-wa", "0.2",
        "--lr-koczor", "0.2",
        "--mu-block", "0.3",
        "--mu-wa", "0.3",
        "--mu-koczor", "0.3",
        "--gamma", "0.3",
        "--update-clip", "0",
        "--theta-scale", "0.35",
        "--fast-dense-objective",
        "--skip-final-plots",
        "--out-dir", str(out),
        "--fixed-out-dir",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--noise-rates", default="0.0005,0.001,0.002,0.005")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EXPERIMENTS_ROOT.parent / "results_6q_heisenberg_noise",
    )
    args = parser.parse_args()

    seeds = parse_csv(args.seeds, int)
    noises = parse_csv(args.noise_rates, float)
    methods = parse_csv(args.methods, str)
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"Unknown methods: {', '.join(unknown)}")

    jobs = [
        (noise, seed, method, args.out_dir / f"noise_{noise:g}" / f"seed_{seed}" / method)
        for noise in noises
        for seed in seeds
        for method in methods
    ]

    def run(job):
        noise, seed, method, out = job
        out.mkdir(parents=True, exist_ok=True)
        if (out / RESULT).exists():
            return noise, seed, method, 0
        with (out / "run.log").open("w") as handle:
            result = subprocess.run(
                command(noise, seed, method, out),
                cwd=EXPERIMENTS_ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return noise, seed, method, result.returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for noise, seed, method, returncode in pool.map(run, jobs):
            status = "ok" if returncode == 0 else "FAILED"
            print(f"eta={noise:g} seed={seed} method={method}: {status}", flush=True)
            if returncode:
                raise SystemExit(returncode)


if __name__ == "__main__":
    main()
