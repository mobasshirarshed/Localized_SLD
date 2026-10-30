#!/usr/bin/env python3
"""Fast package-level checks that do not launch a full experiment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "shared"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import fast16q_finite_shot_runner as fast
import small6q_finite_shot_runner as finite
import small6q_no_shadow_metric_benchmark as population


def main() -> None:
    specs = finite.block_specs(n=6, depth=4, k=3, block_radius=1)
    assert len(specs) == 6
    assert len(specs[0]["window"]) == 2
    assert len(specs[1]["window"]) == 3
    assert len(specs[1]["basis"]) == 63
    assert len(specs[1]["rows"]) == 8

    rho = np.eye(2, dtype=complex) / 2
    tangent = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex) / 2
    metric = population.hs_metric([tangent])
    assert metric.shape == (1, 1)
    assert np.allclose(metric, [[1.0]])

    assert fast.ref is finite
    print("submission package smoke test: ok")


if __name__ == "__main__":
    main()
