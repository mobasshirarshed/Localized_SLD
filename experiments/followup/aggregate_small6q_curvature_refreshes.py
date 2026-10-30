from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent / "outcomes/small6q_curvature_refreshes_eta0005_g03_mu03"
SEEDS = tuple(range(1, 11))
KEYS = (
    "block_lambda_max_over_mu",
    "block_vs_ridge_cosine",
    "block_relative_direction_change",
)
T95_DF9 = 2.2621571627409915


def main() -> None:
    refresh_rows: list[dict] = []
    seed_rows: list[dict] = []
    for seed in SEEDS:
        path = ROOT / f"seed_{seed}" / "block_local_sld_12q_raw.json"
        payload = json.loads(path.read_text())
        rows = [row for row in payload["records"] if "block_vs_ridge_cosine" in row]
        if len(rows) != 10:
            raise RuntimeError(f"expected 10 refreshes for seed {seed}, found {len(rows)}")
        for row in rows:
            refresh_rows.append(
                {"seed": seed, "step": int(row["step"]), **{key: float(row[key]) for key in KEYS}}
            )
        seed_rows.append(
            {
                "seed": seed,
                "refreshes": len(rows),
                **{key: float(np.mean([row[key] for row in rows])) for key in KEYS},
            }
        )

    summary_rows = []
    for key in KEYS:
        values = np.asarray([row[key] for row in seed_rows], dtype=float)
        summary_rows.append(
            {
                "diagnostic": key,
                "mean": float(values.mean()),
                "ci95_halfwidth_t": float(T95_DF9 * values.std(ddof=1) / np.sqrt(values.size)),
                "seed_means": len(values),
                "refreshes_per_seed": 10,
            }
        )

    for name, rows in (
        ("curvature_by_refresh.csv", refresh_rows),
        ("curvature_by_seed.csv", seed_rows),
        ("summary.csv", summary_rows),
    ):
        with (ROOT / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (ROOT / "summary.json").write_text(json.dumps(summary_rows, indent=2))
    print(json.dumps(summary_rows, indent=2))


if __name__ == "__main__":
    main()
