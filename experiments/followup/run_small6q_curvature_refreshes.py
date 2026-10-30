from __future__ import annotations

import concurrent.futures
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "shared" / "small6q_finite_shot_runner.py"
OUT = ROOT / "outcomes" / "small6q_curvature_refreshes_eta0005_g03_mu03"
SEEDS = tuple(range(1, 11))


def command(seed: int, out: Path) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(RUNNER),
        "--n-wires", "6",
        "--depth", "4",
        "--steps", "100",
        "--seed", str(seed),
        "--methods", "block_sld",
        "--hamiltonian", "heisenberg",
        "--lmin", "0.0005",
        "--k", "3",
        "--block-radius", "1",
        "--metric-refresh", "10",
        "--block-refresh-acquisition", "joint",
        "--shot-accounting", "executed",
        "--grad-shots", "384",
        "--energy-shots", "256",
        "--shots-A-per-recipe", "8",
        "--shots-B-per-recipe", "8",
        "--lr-block", "0.2",
        "--mu-block", "0.3",
        "--gamma", "0.3",
        "--update-clip", "0",
        "--theta-scale", "0.35",
        "--fast-dense-objective",
        "--skip-final-plots",
        "--out-dir", str(out),
        "--fixed-out-dir",
    ]


def run_seed(seed: int) -> tuple[int, int]:
    out = OUT / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    result = out / "block_local_sld_12q_raw.json"
    if result.exists():
        return seed, 0
    with (out / "run.log").open("w") as handle:
        code = subprocess.run(
            command(seed, out),
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
        ).returncode
    return seed, code


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for seed, code in pool.map(run_seed, SEEDS):
            print(f"seed={seed}: {'ok' if code == 0 else 'FAILED'}", flush=True)
            if code:
                raise SystemExit(code)


if __name__ == "__main__":
    main()
