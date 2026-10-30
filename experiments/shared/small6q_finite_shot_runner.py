from __future__ import annotations

import argparse
import csv
import functools
import itertools
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import small6q_no_shadow_metric_benchmark as dense_bench
import small6q_100iter_cumulative as dense_trajectory
import experiment_models as base

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
from qiskit_aer import AerSimulator
from qng_modular.bitmask import PauliKey, key_to_word_on_wire, pauli_mul, pauli_weight
from qng_modular.noise import PauliLindbladModel
from qng_modular.noisy_qiskit_backend import (
    _bits_from_memory,
    _derive_seed,
    bind_hea_measurement_circuit_qiskit,
    gate_local_pauli_lindblad_noise_model_qiskit,
    get_parameterized_hea_measurement_circuit_qiskit,
    noisy_energy_paramshift_grad_qiskit_runtime_bind,
    noisy_energy_qiskit_cached,
)




def parse_methods(raw: str) -> list[str]:
    methods = [m.strip() for m in raw.split(",") if m.strip()]
    valid = {
        "sgd",
        "sgd_ls",
        "adam",
        "block_sld",
        "block_sld_ls",
        "block_local_hs",
        "wa_qng",
        "wa_qng_shared",
        "wa_qng_shadow",
        "koczor_hs",
    }
    bad = sorted(set(methods) - valid)
    if bad:
        raise ValueError(f"unknown methods: {bad}")
    return methods


def method_seed_offset(method: str) -> int:

    return {
        "sgd": 0,
        "sgd_ls": 100,
        "adam": 150,
        "block_sld": 200,
        "block_sld_ls": 300,
        "block_local_hs": 350,
        "wa_qng": 400,
        "wa_qng_shared": 425,
        "wa_qng_shadow": 450,
        "koczor_hs": 500,
    }[method]


def key_from_letters(window: list[int], letters: tuple[int, ...]) -> PauliKey:
    x = 0
    z = 0
    for q, letter in zip(window, letters):
        if letter == 0:  # I
            continue
        if letter == 1:  # X
            x |= 1 << q
        elif letter == 2:  # Y
            x |= 1 << q
            z |= 1 << q
        elif letter == 3:  # Z
            z |= 1 << q
        else:
            raise ValueError(letter)
    return int(x), int(z)


def local_basis(window: list[int], k: int) -> list[PauliKey]:
    out: list[PauliKey] = []
    for letters in itertools.product((0, 1, 2, 3), repeat=len(window)):
        wt = sum(l != 0 for l in letters)
        if 1 <= wt <= k:
            out.append(key_from_letters(window, letters))
    return out


def product_keys(basis: list[PauliKey]) -> list[PauliKey]:
    keys = {(0, 0)}
    keys.update(basis)
    for a in basis:
        for b in basis:
            prod, _phase = pauli_mul(a, b)
            keys.add(prod)
    return sorted(keys)


def required_axes(key: PauliKey, n: int) -> tuple[np.ndarray, np.ndarray]:
    axes = np.full(n, -1, dtype=np.int8)
    supp = []
    for q in range(n):
        word = key_to_word_on_wire(key, q)
        if word == "I":
            continue
        if word == "X":
            axes[q] = 0
        elif word == "Y":
            axes[q] = 1
        elif word == "Z":
            axes[q] = 2
        else:
            raise ValueError(word)
        supp.append(q)
    return axes, np.asarray(supp, dtype=np.int64)


def recipe_for_window(n: int, window: list[int], letters: tuple[int, ...]) -> tuple[int, ...]:
    recipe = [2] * n
    for q, axis in zip(window, letters):
        recipe[q] = int(axis)
    return tuple(recipe)


def window_recipes(n: int, window: list[int]) -> list[tuple[int, ...]]:
    return [recipe_for_window(n, window, letters) for letters in itertools.product((0, 1, 2), repeat=len(window))]


def balanced_global_recipes_for_window(n: int, window: list[int]) -> list[tuple[int, ...]]:

    recipes: list[tuple[int, ...]] = []
    for idx, letters in enumerate(itertools.product((0, 1, 2), repeat=len(window))):
        recipe = [idx % 3] * n
        for q, axis in zip(window, letters):
            recipe[q] = int(axis)
        recipes.append(tuple(recipe))
    return recipes


def preferred_hamiltonian_recipe(key: PauliKey, n: int) -> tuple[int, ...]:

    axes, supp = required_axes(key, n)
    active_axes = {int(axes[int(q)]) for q in supp}
    if len(active_axes) == 1:
        axis = next(iter(active_axes))
        return tuple([axis] * n)
    recipe = [2] * n
    for q in supp:
        recipe[int(q)] = int(axes[int(q)])
    return tuple(recipe)


def hamiltonian_group_recipes(H: dict[PauliKey, float], n: int) -> list[tuple[int, ...]]:

    recipes: set[tuple[int, ...]] = set()
    for key in H:
        if key == (0, 0):
            continue
        recipes.add(preferred_hamiltonian_recipe(key, n))
    return sorted(recipes)


def merge_schedules(
    *schedules: list[tuple[tuple[int, ...], int]],
    duplicate_policy: str = "sum",
) -> list[tuple[tuple[int, ...], int]]:

    merged: dict[tuple[int, ...], int] = {}
    if duplicate_policy not in {"sum", "max"}:
        raise ValueError("duplicate_policy must be 'sum' or 'max'.")
    for schedule in schedules:
        for recipe, shots in schedule:
            recipe = tuple(recipe)
            shots = int(shots)
            if duplicate_policy == "sum":
                merged[recipe] = merged.get(recipe, 0) + shots
            else:
                merged[recipe] = max(merged.get(recipe, 0), shots)
    return sorted(merged.items())


def window_schedule(
    n: int,
    window: list[int],
    shots_per_recipe: int,
    *,
    H: dict[PauliKey, float] | None = None,
    min_h_coverage: int | None = None,
) -> list[tuple[tuple[int, ...], int]]:

    local = [(recipe, int(shots_per_recipe)) for recipe in balanced_global_recipes_for_window(n, window)]
    if H is None:
        return local
    target = int(shots_per_recipe if min_h_coverage is None else min_h_coverage)
    h_keys = [key for key in H if key != (0, 0)]
    schedule = list(local)
    for key in h_keys:
        coverage = coverage_for_keys([key], schedule, n).get(key, 0)
        deficit = max(0, target - int(coverage))
        if deficit:
            schedule = merge_schedules(
                schedule,
                [(preferred_hamiltonian_recipe(key, n), deficit)],
                duplicate_policy="sum",
            )
    return schedule


def shared_A_schedule(
    n: int,
    windows: list[list[int]],
    shots_per_recipe: int,
) -> list[tuple[tuple[int, ...], int]]:

    max_size = max(len(window) for window in windows)
    contiguous = all(
        window == list(range(window[0], window[0] + len(window)))
        for window in windows
    )
    if contiguous:
        return [
            (
                tuple(int(letters[q % max_size]) for q in range(n)),
                int(shots_per_recipe),
            )
            for letters in itertools.product((0, 1, 2), repeat=max_size)
        ]

    schedules = [
        [(recipe, int(shots_per_recipe)) for recipe in balanced_global_recipes_for_window(n, window)]
        for window in windows
    ]
    return merge_schedules(*schedules, duplicate_policy="max")


def run_schedule(
    theta: np.ndarray,
    schedule: list[tuple[tuple[int, ...], int]],
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
) -> list[np.ndarray]:

    if not schedule:
        return []
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model, n_wires=n, entangler=entangler, rotation_pattern=("Y", "Z")
        )
        if noise_injection == "aer_native"
        else None
    )
    out: list[np.ndarray | None] = [None] * len(schedule)
    grouped: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for idx, (recipe, shots) in enumerate(schedule):
        grouped.setdefault(int(shots), []).append((idx, tuple(recipe)))

    for shots, items in sorted(grouped.items()):
        circuits = [
            bind_hea_measurement_circuit_qiskit(
                theta,
                model=model,
                n_wires=n,
                depth=depth,
                noise_scope=noise_scope,
                entangler=entangler,
                rotation_pattern=("Y", "Z"),
                insert_noise=(noise_injection == "explicit"),
                measurement_recipe=recipe,
            )
            for _idx, recipe in items
        ]
        sim = AerSimulator(
            method="statevector",
            seed_simulator=int(_derive_seed(seed, shots)),
            noise_model=native_noise,
        )
        result = sim.run(circuits, shots=int(shots), memory=True).result()
        for local_idx, (global_idx, _recipe) in enumerate(items):
            out[global_idx] = _bits_from_memory(result.get_memory(local_idx), n).astype(np.int8)

    return [bits for bits in out if bits is not None]


def batched_recipe_chunks(
    schedule: list[tuple[tuple[int, ...], int]],
    chunk_size: int,
) -> list[tuple[int, list[tuple[int, tuple[int, ...]]]]]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    grouped: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for idx, (recipe, shots) in enumerate(schedule):
        grouped.setdefault(int(shots), []).append((idx, tuple(recipe)))

    chunks: list[tuple[int, list[tuple[int, tuple[int, ...]]]]] = []
    for shots, items in sorted(grouped.items()):
        for start in range(0, len(items), int(chunk_size)):
            chunks.append((int(shots), items[start : start + int(chunk_size)]))
    return chunks


def means_counts_from_schedule_bits(
    keys: list[PauliKey],
    schedule: list[tuple[tuple[int, ...], int]],
    bits_by_recipe: list[np.ndarray],
    n: int,
    *,
    split: int | None = None,
) -> tuple[dict[PauliKey, float], dict[PauliKey, int]]:

    sums = {key: 0.0 for key in keys}
    counts = {key: 0 for key in keys}
    axes_meta = {key: required_axes(key, n) for key in keys if key != (0, 0)}
    for (recipe, _shots), bits_all in zip(schedule, bits_by_recipe):
        bits = bits_all
        if split is not None:
            mid = bits_all.shape[0] // 2
            bits = bits_all[:mid] if split == 0 else bits_all[mid:]
        recipe_arr = np.asarray(recipe, dtype=np.int8)
        for key in keys:
            if key == (0, 0):
                continue
            axes, supp = axes_meta[key]
            if np.any(recipe_arr[supp] != axes[supp]):
                continue
            if bits.shape[0] == 0:
                continue
            eig = 1 - 2 * bits[:, supp]
            vals = np.prod(eig, axis=1)
            sums[key] += float(np.sum(vals))
            counts[key] += int(bits.shape[0])
    out = {(0, 0): 1.0}
    counts[(0, 0)] = sum(int(bits.shape[0]) for bits in bits_by_recipe)
    for key in keys:
        if key == (0, 0):
            continue
        out[key] = sums[key] / counts[key] if counts[key] else 0.0
    return out, counts


def means_from_recipe_bits(keys: list[PauliKey], recipes: list[tuple[int, ...]], bits_by_recipe: list[np.ndarray], n: int) -> dict[PauliKey, float]:
    sums = {key: 0.0 for key in keys}
    counts = {key: 0 for key in keys}
    for recipe, bits in zip(recipes, bits_by_recipe):
        recipe_arr = np.asarray(recipe, dtype=np.int8)
        for key in keys:
            if key == (0, 0):
                continue
            axes, supp = required_axes(key, n)
            if np.any(recipe_arr[supp] != axes[supp]):
                continue
            eig = 1 - 2 * bits[:, supp]
            vals = np.prod(eig, axis=1)
            sums[key] += float(np.sum(vals))
            counts[key] += int(bits.shape[0])
    out = {(0, 0): 1.0}
    for key in keys:
        if key == (0, 0):
            continue
        out[key] = sums[key] / counts[key] if counts[key] else 0.0
    return out


def A_from_crossfit_means(
    basis: list[PauliKey],
    means_full: dict[PauliKey, float],
    means_split1: dict[PauliKey, float],
    means_split2: dict[PauliKey, float],
) -> np.ndarray:

    r = len(basis)
    A = np.zeros((r, r), dtype=float)
    for i, ki in enumerate(basis):
        for j, kj in enumerate(basis[: i + 1]):
            prod, phase = pauli_mul(ki, kj)
            anticom = float(np.real(phase * means_full.get(prod, 0.0)))
            centered = 0.5 * (
                means_split1.get(ki, 0.0) * means_split2.get(kj, 0.0)
                + means_split2.get(ki, 0.0) * means_split1.get(kj, 0.0)
            )
            val = anticom - centered
            A[i, j] = A[j, i] = val
    return 0.5 * (A + A.T)


def A_from_means(basis: list[PauliKey], means: dict[PauliKey, float]) -> np.ndarray:
    r = len(basis)
    m = np.array([means.get(k, 0.0) for k in basis], dtype=float)
    A = np.zeros((r, r), dtype=float)
    for i, ki in enumerate(basis):
        for j, kj in enumerate(basis[: i + 1]):
            prod, phase = pauli_mul(ki, kj)
            val = float(np.real(phase * means.get(prod, 0.0)) - m[i] * m[j])
            A[i, j] = A[j, i] = val
    return 0.5 * (A + A.T)


def psd_solve(F: np.ndarray, g: np.ndarray, mu: float) -> np.ndarray:
    F = 0.5 * (F + F.T)
    vals, vecs = np.linalg.eigh(F)
    vals = np.maximum(vals, 0.0)
    return np.linalg.solve((vecs * vals) @ vecs.T + mu * np.eye(g.size), g)


def metric_from_AB(A: np.ndarray, B: np.ndarray, gamma: float, pinv_rcond: float = 1e-10) -> np.ndarray:
    A = 0.5 * (A + A.T)
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 0.0)
    if gamma < 0:
        raise ValueError("gamma must be nonnegative.")
    if gamma == 0:
        cutoff = float(pinv_rcond) * max(float(np.max(vals)) if vals.size else 0.0, 1.0)
        inv_vals = np.zeros_like(vals)
        keep = vals > cutoff
        inv_vals[keep] = 1.0 / vals[keep]
    else:
        inv_vals = 1.0 / (vals + gamma)
    Ainv = (vecs * inv_vals) @ vecs.T
    return 0.5 * (B @ Ainv @ B.T + (B @ Ainv @ B.T).T)


def solve_block_metrics(blocks: list[dict], grad: np.ndarray, mu: float) -> np.ndarray:
    update = np.zeros_like(grad, dtype=float)
    for block in blocks:
        rows = block["rows"]
        F = block["F"]
        update[rows] = psd_solve(F, grad[rows], mu)
    return update


def support_window_from_key(key: PauliKey, n: int) -> list[int]:
    mask = int(key[0]) | int(key[1])
    return [q for q in range(n) if (mask >> q) & 1]


def hamiltonian_support_weight_squares(H: dict[PauliKey, float], n: int) -> list[tuple[list[int], float]]:

    by_mask: dict[int, float] = {}
    for key, coeff in H.items():
        mask = int(key[0]) | int(key[1])
        if mask == 0:
            continue
        c = complex(coeff)
        by_mask[mask] = by_mask.get(mask, 0.0) + float(c.real * c.real + c.imag * c.imag)
    specs = []
    for mask, weight_sq in sorted(by_mask.items(), key=lambda item: (int(item[0]).bit_count(), int(item[0]))):
        window = [q for q in range(n) if (int(mask) >> q) & 1]
        if window:
            specs.append((window, float(weight_sq)))
    if not specs:
        raise ValueError("WA-QNG requires at least one non-identity Hamiltonian support.")
    return specs


def shared_wa_product_pauli_schedule(
    n: int,
    specs: list[tuple[list[int], float]],
    shots_per_recipe: int,
) -> list[tuple[tuple[int, ...], int]]:

    windows = [list(window) for window, _weight in specs]
    max_size = max(len(window) for window in windows)
    contiguous = all(
        window == list(range(window[0], window[0] + len(window)))
        for window in windows
    )
    if contiguous:
        schedule = []
        for letters in itertools.product((0, 1, 2), repeat=max_size):
            recipe = tuple(int(letters[q % max_size]) for q in range(n))
            schedule.append((recipe, int(shots_per_recipe)))
        return schedule

    schedules = [
        [
            (recipe, int(shots_per_recipe))
            for recipe in balanced_global_recipes_for_window(n, window)
        ]
        for window in windows
    ]
    return merge_schedules(*schedules, duplicate_policy="max")


def _wa_pauli_coefficients_shared(
    shifted_arr: np.ndarray,
    specs: list[tuple[list[int], float]],
    schedule: list[tuple[tuple[int, ...], int]],
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
) -> tuple[list[np.ndarray], int]:

    bases = [local_basis(window, len(window)) for window, _weight in specs]
    coefficients = [
        np.zeros((int(shifted_arr.shape[0]), len(basis)), dtype=float)
        for basis in bases
    ]
    counts = [np.zeros(len(basis), dtype=float) for basis in bases]
    basis_meta = [
        [required_axes(key, n) for key in basis]
        for basis in bases
    ]
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model, n_wires=n, entangler=entangler, rotation_pattern=("Y", "Z")
        )
        if noise_injection == "aer_native"
        else None
    )

    for recipe_idx, (recipe, recipe_shots) in enumerate(schedule):
        qc, params = get_parameterized_hea_measurement_circuit_qiskit(
            model=model,
            n_wires=n,
            depth=depth,
            noise_scope=noise_scope,
            entangler=entangler,
            rotation_pattern=("Y", "Z"),
            insert_noise=(noise_injection == "explicit"),
            measurement_recipe=recipe,
        )
        bind = {
            param: shifted_arr[:, param_idx].astype(float).tolist()
            for param_idx, param in enumerate(params)
        }
        sim = AerSimulator(
            method="statevector",
            seed_simulator=int(_derive_seed(seed, recipe_idx)),
            noise_model=native_noise,
            runtime_parameter_bind_enable=True,
        )
        result = sim.run(
            qc,
            shots=int(recipe_shots),
            memory=True,
            parameter_binds=[bind],
        ).result()
        recipe_arr = np.asarray(recipe, dtype=np.int8)
        compatible_by_spec: list[list[tuple[int, np.ndarray]]] = []
        for spec_idx, meta in enumerate(basis_meta):
            compatible = []
            for basis_idx, (axes, supp) in enumerate(meta):
                if np.all(recipe_arr[supp] == axes[supp]):
                    compatible.append((basis_idx, supp))
                    counts[spec_idx][basis_idx] += int(recipe_shots)
            compatible_by_spec.append(compatible)

        for shifted_idx in range(int(shifted_arr.shape[0])):
            bits = _bits_from_memory(result.get_memory(shifted_idx), n).astype(np.int8)
            for spec_idx, compatible in enumerate(compatible_by_spec):
                for basis_idx, supp in compatible:
                    eig = 1 - 2 * bits[:, supp]
                    coefficients[spec_idx][shifted_idx, basis_idx] += float(
                        np.sum(np.prod(eig, axis=1))
                    )

    for spec_idx, coeff in enumerate(coefficients):
        if np.any(counts[spec_idx] == 0):
            raise RuntimeError("shared WA-QNG schedule left an observable uncovered")
        coeff /= counts[spec_idx][None, :]
    shots = int(shifted_arr.shape[0]) * int(
        sum(recipe_shots for _recipe, recipe_shots in schedule)
    )
    return coefficients, shots


def build_wa_qng_metric_shared(
    theta: np.ndarray,
    *,
    H: dict[PauliKey, float],
    model: PauliLindbladModel,
    n: int,
    depth: int,
    shots_per_recipe: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
) -> tuple[np.ndarray, int, dict]:

    theta = np.asarray(theta, dtype=float)
    p_dim = int(theta.size)
    specs = hamiltonian_support_weight_squares(H, n)
    total_weight = float(sum(weight_sq for _window, weight_sq in specs))
    if total_weight <= 0.0:
        raise ValueError("WA-QNG support weights must have positive total mass.")

    shifted = []
    for j in range(p_dim):
        for sign in (+1, -1):
            shifted_theta = theta.copy()
            shifted_theta[j] += sign * math.pi / 2.0
            shifted.append(shifted_theta)
    shifted_arr = np.asarray(shifted, dtype=float)

    schedule = shared_wa_product_pauli_schedule(n, specs, shots_per_recipe)
    t0 = time.time()
    coefficients, shots = _wa_pauli_coefficients_shared(
        shifted_arr,
        specs,
        schedule,
        model=model,
        n=n,
        depth=depth,
        seed=_derive_seed(seed, 5000),
        entangler=entangler,
        noise_scope=noise_scope,
        noise_injection=noise_injection,
    )

    F = np.zeros((p_dim, p_dim), dtype=float)
    sizes = []
    for spec_idx, (window, weight_sq) in enumerate(specs):
        basis = local_basis(window, len(window))
        B = 0.5 * (
            coefficients[spec_idx][0::2] - coefficients[spec_idx][1::2]
        )
        F += float(weight_sq) * (B @ B.T) / float(2 ** len(window))
        sizes.append((len(window), len(basis)))

    F = 0.5 * ((2.0 / total_weight) * F + ((2.0 / total_weight) * F).T)
    stats = {
        "metric_time_sec": time.time() - t0,
        "metric_shots": shots,
        "wa_support_count": float(len(specs)),
        "wa_support_size_mean": float(np.mean([x[0] for x in sizes])),
        "wa_basis_mean": float(np.mean([x[1] for x in sizes])),
        "wa_shared_unique_recipes": float(len(schedule)),
        "wa_global_measurement_reuse": True,
    }
    return F, int(shots), stats


def build_wa_qng_metric(
    theta: np.ndarray,
    *,
    H: dict[PauliKey, float],
    model: PauliLindbladModel,
    n: int,
    depth: int,
    shots_per_recipe: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
) -> tuple[np.ndarray, int, dict]:

    theta = np.asarray(theta, dtype=float)
    p_dim = int(theta.size)
    specs = hamiltonian_support_weight_squares(H, n)
    total_weight = float(sum(weight_sq for _window, weight_sq in specs))
    if total_weight <= 0.0:
        raise ValueError("WA-QNG support weights must have positive total mass.")

    F = np.zeros((p_dim, p_dim), dtype=float)
    rows = list(range(p_dim))
    shots = 0
    sizes = []
    t0 = time.time()
    for spec_idx, (window, weight_sq) in enumerate(specs):
        basis = local_basis(window, len(window))
        recipes = window_recipes(n, window)
        B = estimate_B_for_block(
            theta,
            rows,
            basis,
            recipes,
            model=model,
            n=n,
            depth=depth,
            shots_per_recipe=shots_per_recipe,
            seed=_derive_seed(seed, 5000 + spec_idx),
            entangler=entangler,
            noise_scope=noise_scope,
            noise_injection=noise_injection,
        )
        F += float(weight_sq) * (B @ B.T) / float(2 ** len(window))
        shots += 2 * p_dim * len(recipes) * int(shots_per_recipe)
        sizes.append((len(window), len(basis), len(recipes)))

    F = 0.5 * ((2.0 / total_weight) * F + ((2.0 / total_weight) * F).T)
    stats = {
        "metric_time_sec": time.time() - t0,
        "metric_shots": shots,
        "wa_support_count": float(len(specs)),
        "wa_support_size_mean": float(np.mean([x[0] for x in sizes])),
        "wa_basis_mean": float(np.mean([x[1] for x in sizes])),
        "wa_recipes_mean": float(np.mean([x[2] for x in sizes])),
        "wa_global_measurement_reuse": False,
    }
    return F, int(shots), stats


def _random_shadow_schedule(
    n: int,
    snapshots: int,
    rng: np.random.Generator,
) -> list[tuple[tuple[int, ...], int]]:

    if snapshots <= 0:
        raise ValueError("snapshots must be positive")
    counts: dict[tuple[int, ...], int] = {}
    for recipe_arr in rng.integers(0, 3, size=(int(snapshots), int(n))):
        recipe = tuple(int(axis) for axis in recipe_arr)
        counts[recipe] = counts.get(recipe, 0) + 1
    return sorted(counts.items())


def _wa_shadow_coefficients(
    shifted_arr: np.ndarray,
    specs: list[tuple[list[int], float]],
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    snapshots: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
) -> tuple[list[np.ndarray], int, int]:

    rng = np.random.default_rng(int(seed))
    schedule = _random_shadow_schedule(n, snapshots, rng)
    bases = [local_basis(window, len(window)) for window, _weight in specs]
    coefficients = [
        np.zeros((int(shifted_arr.shape[0]), len(basis)), dtype=float)
        for basis in bases
    ]
    basis_meta = [
        [(*required_axes(key, n), 3.0 ** pauli_weight(key)) for key in basis]
        for basis in bases
    ]
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model, n_wires=n, entangler=entangler, rotation_pattern=("Y", "Z")
        )
        if noise_injection == "aer_native"
        else None
    )

    for recipe_idx, (recipe, recipe_shots) in enumerate(schedule):
        qc, params = get_parameterized_hea_measurement_circuit_qiskit(
            model=model,
            n_wires=n,
            depth=depth,
            noise_scope=noise_scope,
            entangler=entangler,
            rotation_pattern=("Y", "Z"),
            insert_noise=(noise_injection == "explicit"),
            measurement_recipe=recipe,
        )
        bind = {
            param: shifted_arr[:, param_idx].astype(float).tolist()
            for param_idx, param in enumerate(params)
        }
        sim = AerSimulator(
            method="statevector",
            seed_simulator=int(_derive_seed(seed, recipe_idx)),
            noise_model=native_noise,
            runtime_parameter_bind_enable=True,
        )
        result = sim.run(
            qc,
            shots=int(recipe_shots),
            memory=True,
            parameter_binds=[bind],
        ).result()
        recipe_arr = np.asarray(recipe, dtype=np.int8)

        compatible_by_spec: list[list[tuple[int, np.ndarray, float]]] = []
        for meta in basis_meta:
            compatible = []
            for basis_idx, (axes, supp, shadow_factor) in enumerate(meta):
                if np.all(recipe_arr[supp] == axes[supp]):
                    compatible.append((basis_idx, supp, float(shadow_factor)))
            compatible_by_spec.append(compatible)

        for shifted_idx in range(int(shifted_arr.shape[0])):
            bits = _bits_from_memory(result.get_memory(shifted_idx), n).astype(np.int8)
            for spec_idx, compatible in enumerate(compatible_by_spec):
                for basis_idx, supp, shadow_factor in compatible:
                    eig = 1 - 2 * bits[:, supp]
                    coefficients[spec_idx][shifted_idx, basis_idx] += (
                        shadow_factor * float(np.sum(np.prod(eig, axis=1)))
                    )

    for coeff in coefficients:
        coeff /= float(snapshots)
    state_preparations = int(shifted_arr.shape[0]) * int(snapshots)
    return coefficients, state_preparations, len(schedule)


def build_wa_qng_shadow_metric(
    theta: np.ndarray,
    *,
    H: dict[PauliKey, float],
    model: PauliLindbladModel,
    n: int,
    depth: int,
    snapshots: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
) -> tuple[np.ndarray, int, dict]:

    theta = np.asarray(theta, dtype=float)
    p_dim = int(theta.size)
    if int(snapshots) < 2:
        raise ValueError("WA-QNG shadow estimation requires at least two snapshots")
    first_count = int(snapshots) // 2
    second_count = int(snapshots) - first_count
    specs = hamiltonian_support_weight_squares(H, n)
    total_weight = float(sum(weight_sq for _window, weight_sq in specs))
    if total_weight <= 0.0:
        raise ValueError("WA-QNG support weights must have positive total mass.")

    shifted = []
    for j in range(p_dim):
        for sign in (+1, -1):
            shifted_theta = theta.copy()
            shifted_theta[j] += sign * math.pi / 2.0
            shifted.append(shifted_theta)
    shifted_arr = np.asarray(shifted, dtype=float)

    t0 = time.time()
    coeff_a, shots_a, recipes_a = _wa_shadow_coefficients(
        shifted_arr,
        specs,
        model=model,
        n=n,
        depth=depth,
        snapshots=first_count,
        seed=_derive_seed(seed, 11),
        entangler=entangler,
        noise_scope=noise_scope,
        noise_injection=noise_injection,
    )
    coeff_b, shots_b, recipes_b = _wa_shadow_coefficients(
        shifted_arr,
        specs,
        model=model,
        n=n,
        depth=depth,
        snapshots=second_count,
        seed=_derive_seed(seed, 29),
        entangler=entangler,
        noise_scope=noise_scope,
        noise_injection=noise_injection,
    )

    F = np.zeros((p_dim, p_dim), dtype=float)
    for spec_idx, (window, weight_sq) in enumerate(specs):
        # The identity coefficient cancels in each parameter-shift difference.
        deriv_a = 0.5 * (coeff_a[spec_idx][0::2] - coeff_a[spec_idx][1::2])
        deriv_b = 0.5 * (coeff_b[spec_idx][0::2] - coeff_b[spec_idx][1::2])
        cross = deriv_a @ deriv_b.T / float(2 ** len(window))
        hs_metric = 0.5 * (cross + cross.T)
        F += float(weight_sq) * hs_metric

    F = (2.0 / total_weight) * F
    F = 0.5 * (F + F.T)
    state_preparations = int(shots_a + shots_b)
    stats = {
        "metric_time_sec": time.time() - t0,
        "metric_shots": state_preparations,
        "wa_shadow_snapshots_per_shifted_state": int(snapshots),
        "wa_shadow_batch_a": first_count,
        "wa_shadow_batch_b": second_count,
        "wa_shadow_unique_recipes_a": int(recipes_a),
        "wa_shadow_unique_recipes_b": int(recipes_b),
        "wa_support_count": float(len(specs)),
        "wa_shadow_global_reuse": True,
    }
    return F, state_preparations, stats


@functools.lru_cache(maxsize=None)
def _dense_hea_gates(n: int, depth: int, entangler: str):
    return dense_bench.MIXED.build_hea_gates(n, depth, entangler)


def _theta_qiskit_to_dense_order(theta: np.ndarray, n: int, depth: int) -> np.ndarray:

    theta = np.asarray(theta, dtype=float)
    expected = 2 * n * depth
    if theta.size != expected:
        raise ValueError(f"expected {expected} parameters, got {theta.size}")
    out = np.empty_like(theta)
    for layer in range(depth):
        qiskit_offset = 2 * n * layer
        dense_offset = 2 * n * layer
        for q in range(n):
            out[dense_offset + q] = theta[qiskit_offset + 2 * q]
            out[dense_offset + n + q] = theta[qiskit_offset + 2 * q + 1]
    return out


def _vector_dense_to_qiskit_order(vector: np.ndarray, n: int, depth: int) -> np.ndarray:

    vector = np.asarray(vector, dtype=float)
    expected = 2 * n * depth
    if vector.size != expected:
        raise ValueError(f"expected {expected} entries, got {vector.size}")
    out = np.empty_like(vector)
    for layer in range(depth):
        qiskit_offset = 2 * n * layer
        dense_offset = 2 * n * layer
        for q in range(n):
            out[qiskit_offset + 2 * q] = vector[dense_offset + q]
            out[qiskit_offset + 2 * q + 1] = vector[dense_offset + n + q]
    return out


@functools.lru_cache(maxsize=None)
def _dense_heisenberg_data(n: int):

    hamiltonian = dense_bench.LOCAL.heisenberg_matrix(dense_bench.MIXED, n)
    groups = []
    for axis in ("X", "Y", "Z"):
        group = np.zeros_like(hamiltonian, dtype=complex)
        for q in range(n - 1):
            label = ["I"] * n
            label[q] = axis
            label[q + 1] = axis
            group += dense_bench.MIXED.pauli_matrix(tuple(label))
        eigenvalues, eigenvectors = np.linalg.eigh(group)
        groups.append((eigenvalues.real, eigenvectors))
    return hamiltonian, tuple(groups)


@functools.lru_cache(maxsize=None)
def _dense_hamiltonian_data(n: int, name: str = "heisenberg"):

    if name == "heisenberg":
        return _dense_heisenberg_data(n)
    members: list[list[tuple[float, tuple[str, ...]]]] = []
    bases: list[list[str]] = []
    for key, coefficient in base.make_paulisum(name, n).items():
        label = tuple(key_to_word_on_wire(key, q) for q in range(n))
        for group, basis in zip(members, bases):
            if all(a == "I" or b == "I" or a == b for a, b in zip(label, basis)):
                group.append((float(coefficient), label))
                basis[:] = [b if b != "I" else a for a, b in zip(label, basis)]
                break
        else:
            members.append([(float(coefficient), label)])
            bases.append(list(label))
    hamiltonian = np.zeros((2**n, 2**n), dtype=complex)
    groups = []
    for group in members:
        operator = sum(
            coefficient * dense_bench.MIXED.pauli_matrix(label) for coefficient, label in group
        )
        hamiltonian = hamiltonian + operator
        eigenvalues, eigenvectors = np.linalg.eigh(operator)
        groups.append((eigenvalues.real, eigenvectors))
    return hamiltonian, tuple(groups)


def _sample_dense_energy(
    rho: np.ndarray,
    shots: int,
    rng: np.random.Generator,
    hamiltonian: str = "heisenberg",
) -> float:

    if shots <= 0:
        raise ValueError("shots must be positive")
    groups = _dense_hamiltonian_data(int(round(math.log2(rho.shape[0]))), hamiltonian)[1]
    counts = [shots // len(groups)] * len(groups)
    for index in range(shots % len(groups)):
        counts[index] += 1
    estimate = 0.0
    for count, (eigenvalues, eigenvectors) in zip(counts, groups):
        if count == 0:
            continue
        rotated = eigenvectors.conj().T @ rho @ eigenvectors
        probabilities = np.maximum(np.real(np.diag(rotated)), 0.0)
        probabilities /= probabilities.sum()
        samples = rng.choice(eigenvalues.size, size=count, p=probabilities)
        estimate += float(np.mean(eigenvalues[samples]))
    return estimate


def _exact_dense_energy(rho: np.ndarray, hamiltonian: str = "heisenberg") -> float:

    matrix = _dense_hamiltonian_data(int(round(math.log2(rho.shape[0]))), hamiltonian)[0]
    return float(np.real(np.trace(rho @ matrix)))


def _dense_objective_and_shot_gradient(
    theta: np.ndarray,
    *,
    n: int,
    depth: int,
    grad_shots: int,
    seed: int,
    entangler: str,
    lmin: float,
    noise_model: str,
    noise_scope: str,
    hamiltonian_name: str = "heisenberg",
) -> tuple[np.ndarray, np.ndarray, float, int]:

    dense_theta = _theta_qiskit_to_dense_order(theta, n, depth)
    hamiltonian = _dense_hamiltonian_data(n, hamiltonian_name)[0]
    rho, exact_energy, dense_gradient = dense_trajectory.state_energy_gradient_adjoint(
        n,
        _dense_hea_gates(n, depth, entangler),
        dense_theta,
        hamiltonian,
        noise=lmin,
        noise_model=noise_model,
        noise_scope=noise_scope,
    )
    exact_gradient = _vector_dense_to_qiskit_order(dense_gradient, n, depth)
    rng = np.random.default_rng(int(seed))
    gradient = exact_gradient.copy()
    for j in range(gradient.size):
        plus = _sample_dense_energy(rho, grad_shots, rng, hamiltonian_name)
        minus = _sample_dense_energy(rho, grad_shots, rng, hamiltonian_name)
        gradient[j] += 0.5 * ((plus - exact_energy) - (minus - exact_energy))
    return rho, gradient, exact_energy, 2 * gradient.size * int(grad_shots)


def _dense_noisy_state(
    theta: np.ndarray,
    *,
    n: int,
    depth: int,
    entangler: str,
    lmin: float,
    noise_model: str,
    noise_scope: str,
) -> np.ndarray:
    dense_theta = _theta_qiskit_to_dense_order(theta, n, depth)
    return dense_bench.MIXED.simulate_rho(
        n,
        _dense_hea_gates(n, depth, entangler),
        dense_theta,
        lmin=lmin,
        noise_model=noise_model,
        noise_scope=noise_scope,
    )


def _sample_noisy_statevector_trajectories(
    shifted_arr: np.ndarray,
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
    bind_batch_size: int,
) -> np.ndarray:

    shifted_arr = np.asarray(shifted_arr, dtype=float)
    if shifted_arr.ndim != 2:
        raise ValueError("shifted_arr must be a two-dimensional array")
    if bind_batch_size <= 0:
        raise ValueError("bind_batch_size must be positive")

    qc, params = get_parameterized_hea_measurement_circuit_qiskit(
        model=model,
        n_wires=n,
        depth=depth,
        noise_scope=noise_scope,
        entangler=entangler,
        rotation_pattern=("Y", "Z"),
        insert_noise=(noise_injection == "explicit"),
        measurement_recipe=None,
    )
    qc = qc.remove_final_measurements(inplace=False)
    qc.save_statevector(pershot=True)
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model, n_wires=n, entangler=entangler, rotation_pattern=("Y", "Z")
        )
        if noise_injection == "aer_native"
        else None
    )

    trajectories = np.empty(
        (int(shifted_arr.shape[0]), 1 << int(n)), dtype=np.complex64
    )
    for batch_idx, start in enumerate(
        range(0, int(shifted_arr.shape[0]), int(bind_batch_size))
    ):
        stop = min(start + int(bind_batch_size), int(shifted_arr.shape[0]))
        batch = shifted_arr[start:stop]
        bind = {
            param: batch[:, param_idx].astype(float).tolist()
            for param_idx, param in enumerate(params)
        }
        sim = AerSimulator(
            method="statevector",
            seed_simulator=int(_derive_seed(seed, batch_idx)),
            noise_model=native_noise,
            runtime_parameter_bind_enable=True,
        )
        result = sim.run(qc, shots=1, parameter_binds=[bind]).result()
        for local_idx, global_idx in enumerate(range(start, stop)):
            saved = result.data(local_idx)["statevector"]
            state = saved[0] if isinstance(saved, list) else saved
            trajectories[global_idx] = np.asarray(state.data, dtype=np.complex64)
    return trajectories


def build_koczor_hs_metric(
    theta: np.ndarray,
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    shots_per_overlap: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
    bind_batch_size: int,
) -> tuple[np.ndarray, int, dict]:

    if shots_per_overlap <= 0:
        raise ValueError("shots_per_overlap must be positive")
    theta = np.asarray(theta, dtype=float)
    p_dim = int(theta.size)
    shifted = []
    t0 = time.time()
    for j in range(p_dim):
        for sign in (+1, -1):
            shifted_theta = theta.copy()
            shifted_theta[j] += sign * math.pi / 2.0
            shifted.append(shifted_theta)
    shifted_arr = np.asarray(shifted, dtype=float)

    rng = np.random.default_rng(int(seed))
    overlap_sum = np.zeros((2 * p_dim, 2 * p_dim), dtype=float)
    for shot_idx in range(int(shots_per_overlap)):
        left = _sample_noisy_statevector_trajectories(
            shifted_arr,
            model=model,
            n=n,
            depth=depth,
            seed=_derive_seed(seed, 100, shot_idx),
            entangler=entangler,
            noise_scope=noise_scope,
            noise_injection=noise_injection,
            bind_batch_size=bind_batch_size,
        )
        right = _sample_noisy_statevector_trajectories(
            shifted_arr,
            model=model,
            n=n,
            depth=depth,
            seed=_derive_seed(seed, 200, shot_idx),
            entangler=entangler,
            noise_scope=noise_scope,
            noise_injection=noise_injection,
            bind_batch_size=bind_batch_size,
        )
        pure_overlaps = np.abs(left.conj() @ right.T) ** 2
        swap_plus_probability = 0.5 * (1.0 + np.clip(pure_overlaps, 0.0, 1.0))
        overlap_sum += np.where(
            rng.random(swap_plus_probability.shape) < swap_plus_probability,
            1.0,
            -1.0,
        )
    overlap_estimates = overlap_sum / float(shots_per_overlap)

    F = np.zeros((p_dim, p_dim), dtype=float)
    for i in range(p_dim):
        for j in range(i + 1):
            opp = overlap_estimates[2 * i, 2 * j]
            opm = overlap_estimates[2 * i, 2 * j + 1]
            omp = overlap_estimates[2 * i + 1, 2 * j]
            omm = overlap_estimates[2 * i + 1, 2 * j + 1]
            value = 0.5 * (opp - opm - omp + omm)
            F[i, j] = F[j, i] = value

    F = 0.5 * (F + F.T)
    overlap_entries = int(p_dim * (p_dim + 1) // 2)
    joint_overlap_shots = 4 * int(shots_per_overlap) * overlap_entries
    state_preparation_shots = 2 * joint_overlap_shots
    stats = {
        "metric_time_sec": time.time() - t0,
        "metric_shots": int(state_preparation_shots),
        "metric_joint_overlap_shots": int(joint_overlap_shots),
        "metric_state_preparation_shots": int(state_preparation_shots),
        "koczor_overlap_entries": overlap_entries,
        "koczor_simulator_trajectory_reuse": True,
        "koczor_bind_batch_size": int(bind_batch_size),
    }
    return F, int(state_preparation_shots), stats


def run_unshifted_recipes(
    theta: np.ndarray,
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    recipes: list[tuple[int, ...]],
    shots_per_recipe: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
) -> list[np.ndarray]:
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model, n_wires=n, entangler=entangler, rotation_pattern=("Y", "Z")
        )
        if noise_injection == "aer_native"
        else None
    )
    circuits = [
        bind_hea_measurement_circuit_qiskit(
            theta,
            model=model,
            n_wires=n,
            depth=depth,
            noise_scope=noise_scope,
            entangler=entangler,
            rotation_pattern=("Y", "Z"),
            insert_noise=(noise_injection == "explicit"),
            measurement_recipe=recipe,
        )
        for recipe in recipes
    ]
    sim = AerSimulator(
        method="statevector",
        seed_simulator=int(seed),
        noise_model=native_noise,
    )
    result = sim.run(circuits, shots=int(shots_per_recipe), memory=True).result()
    return [_bits_from_memory(result.get_memory(i), n).astype(np.int8) for i in range(len(circuits))]


def estimate_B_for_block(
    theta: np.ndarray,
    rows: list[int],
    basis: list[PauliKey],
    recipes: list[tuple[int, ...]],
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    shots_per_recipe: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
) -> np.ndarray:
    shifted = []
    meta = []
    for j in rows:
        for sign in (+1, -1):
            th = theta.copy()
            th[j] += sign * math.pi / 2.0
            shifted.append(th)
            meta.append((j, sign))
    shifted_arr = np.asarray(shifted, dtype=float)
    B = np.zeros((len(rows), len(basis)), dtype=float)
    row_to_idx = {j: i for i, j in enumerate(rows)}
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model, n_wires=n, entangler=entangler, rotation_pattern=("Y", "Z")
        )
        if noise_injection == "aer_native"
        else None
    )
    plus_sums = {j: np.zeros(len(basis), dtype=float) for j in rows}
    minus_sums = {j: np.zeros(len(basis), dtype=float) for j in rows}
    counts = np.zeros(len(basis), dtype=float)
    axes_meta = [required_axes(key, n) for key in basis]
    for ri, recipe in enumerate(recipes):
        qc, params = get_parameterized_hea_measurement_circuit_qiskit(
            model=model,
            n_wires=n,
            depth=depth,
            noise_scope=noise_scope,
            entangler=entangler,
            rotation_pattern=("Y", "Z"),
            insert_noise=(noise_injection == "explicit"),
            measurement_recipe=recipe,
        )
        bind = {param: shifted_arr[:, i].astype(float).tolist() for i, param in enumerate(params)}
        sim = AerSimulator(
            method="statevector",
            seed_simulator=int(_derive_seed(seed, ri)),
            noise_model=native_noise,
            runtime_parameter_bind_enable=True,
        )
        result = sim.run(qc, shots=int(shots_per_recipe), memory=True, parameter_binds=[bind]).result()
        recipe_arr = np.asarray(recipe, dtype=np.int8)
        compatible = []
        for axes, supp in axes_meta:
            compatible.append(bool(np.all(recipe_arr[supp] == axes[supp])))
        compatible_idx = [i for i, ok in enumerate(compatible) if ok]
        if not compatible_idx:
            continue
        counts[compatible_idx] += shots_per_recipe
        for bind_idx, (j, sign) in enumerate(meta):
            bits = _bits_from_memory(result.get_memory(bind_idx), n).astype(np.int8)
            vals = np.zeros(len(basis), dtype=float)
            for bi in compatible_idx:
                _axes, supp = axes_meta[bi]
                eig = 1 - 2 * bits[:, supp]
                vals[bi] = float(np.sum(np.prod(eig, axis=1)))
            if sign > 0:
                plus_sums[j] += vals
            else:
                minus_sums[j] += vals
    counts = np.maximum(counts, 1.0)
    for j in rows:
        B[row_to_idx[j], :] = 0.5 * ((plus_sums[j] / counts) - (minus_sums[j] / counts))
    return B


def hamiltonian_expectation_from_means(H: dict[PauliKey, float], means: dict[PauliKey, float]) -> float:
    return float(sum(float(coeff) * float(means.get(key, 0.0)) for key, coeff in H.items()))


def coverage_for_keys(
    keys: list[PauliKey],
    schedule: list[tuple[tuple[int, ...], int]],
    n: int,
) -> dict[PauliKey, int]:
    coverage = {key: 0 for key in keys}
    axes_meta = {key: required_axes(key, n) for key in keys if key != (0, 0)}
    for recipe, shots in schedule:
        recipe_arr = np.asarray(recipe, dtype=np.int8)
        for key in keys:
            if key == (0, 0):
                coverage[key] += int(shots)
                continue
            axes, supp = axes_meta[key]
            if np.all(recipe_arr[supp] == axes[supp]):
                coverage[key] += int(shots)
    return coverage


def summarize_coverage_by_weight(
    prefix: str,
    coverage: dict[PauliKey, int],
) -> dict[str, float]:
    stats: dict[str, float] = {}
    vals_all = [int(v) for key, v in coverage.items() if key != (0, 0)]
    if vals_all:
        stats[f"{prefix}_global_min_coverage"] = float(np.min(vals_all))
        stats[f"{prefix}_global_median_coverage"] = float(np.median(vals_all))
        stats[f"{prefix}_global_max_coverage"] = float(np.max(vals_all))
    by_weight: dict[int, list[int]] = {}
    for key, val in coverage.items():
        if key == (0, 0):
            continue
        by_weight.setdefault(pauli_weight(key), []).append(int(val))
    for wt, vals in sorted(by_weight.items()):
        stats[f"{prefix}_w{wt}_min_coverage"] = float(np.min(vals))
        stats[f"{prefix}_w{wt}_mean_coverage"] = float(np.mean(vals))
    return stats


def summarize_coverage_samples_by_weight(
    prefix: str,
    samples: list[tuple[PauliKey, int]],
) -> dict[str, float]:

    stats: dict[str, float] = {}
    vals_all = [int(v) for key, v in samples if key != (0, 0)]
    if vals_all:
        stats[f"{prefix}_global_min_coverage"] = float(np.min(vals_all))
        stats[f"{prefix}_global_median_coverage"] = float(np.median(vals_all))
        stats[f"{prefix}_global_mean_coverage"] = float(np.mean(vals_all))
        stats[f"{prefix}_global_max_coverage"] = float(np.max(vals_all))
    by_weight: dict[int, list[int]] = {}
    for key, val in samples:
        if key == (0, 0):
            continue
        by_weight.setdefault(pauli_weight(key), []).append(int(val))
    for wt, vals in sorted(by_weight.items()):
        stats[f"{prefix}_w{wt}_min_coverage"] = float(np.min(vals))
        stats[f"{prefix}_w{wt}_median_coverage"] = float(np.median(vals))
        stats[f"{prefix}_w{wt}_mean_coverage"] = float(np.mean(vals))
    return stats


def hamiltonian_coverage_stats(
    H: dict[PauliKey, float],
    schedule: list[tuple[tuple[int, ...], int]],
    n: int,
) -> dict[str, float]:
    keys = [key for key in H if key != (0, 0)]
    coverage = coverage_for_keys(keys, schedule, n)
    vals = [int(coverage[key]) for key in keys]
    if not vals:
        return {
            "H_min_coverage": 0.0,
            "H_mean_coverage": 0.0,
            "H_max_coverage": 0.0,
        }
    return {
        "H_min_coverage": float(np.min(vals)),
        "H_mean_coverage": float(np.mean(vals)),
        "H_max_coverage": float(np.max(vals)),
    }


def estimate_grad_and_B_for_block_joint(
    theta: np.ndarray,
    rows: list[int],
    basis: list[PauliKey],
    schedule: list[tuple[tuple[int, ...], int]],
    H: dict[PauliKey, float],
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
    min_h_coverage: int = 1,
    simulator: AerSimulator | None = None,
    native_noise_model=None,
    recipe_batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, int, dict]:

    shifted = []
    meta = []
    for j in rows:
        for sign in (+1, -1):
            th = theta.copy()
            th[j] += sign * math.pi / 2.0
            shifted.append(th)
            meta.append((j, sign))
    shifted_arr = np.asarray(shifted, dtype=float)
    row_to_idx = {j: i for i, j in enumerate(rows)}
    B = np.zeros((len(rows), len(basis)), dtype=float)
    grad_rows = np.zeros(len(rows), dtype=float)

    h_keys = sorted(key for key in H if key != (0, 0))
    target_keys = sorted(set(basis).union(h_keys))
    target_axes = {key: required_axes(key, n) for key in target_keys if key != (0, 0)}
    h_coeff = {key: float(H[key]) for key in h_keys}

    native_noise = native_noise_model
    if native_noise is None and noise_injection == "aer_native":
        native_noise = gate_local_pauli_lindblad_noise_model_qiskit(
            model, n_wires=n, entangler=entangler, rotation_pattern=("Y", "Z")
        )
    sim = simulator
    if sim is None:
        sim = AerSimulator(
            method="statevector",
            seed_simulator=int(_derive_seed(seed, 9000)),
            noise_model=native_noise,
            runtime_parameter_bind_enable=True,
        )
    plus_sums = {j: {key: 0.0 for key in target_keys} for j in rows}
    minus_sums = {j: {key: 0.0 for key in target_keys} for j in rows}
    counts = {key: 0 for key in target_keys}

    num_shifts = len(meta)
    for chunk_idx, (shots, items) in enumerate(batched_recipe_chunks(schedule, recipe_batch_size)):
        circuits = []
        parameter_binds = []
        compatible_by_recipe: list[list[PauliKey]] = []
        for _ri, recipe in items:
            qc, params = get_parameterized_hea_measurement_circuit_qiskit(
                model=model,
                n_wires=n,
                depth=depth,
                noise_scope=noise_scope,
                entangler=entangler,
                rotation_pattern=("Y", "Z"),
                insert_noise=(noise_injection == "explicit"),
                measurement_recipe=recipe,
            )
            circuits.append(qc)
            parameter_binds.append({param: shifted_arr[:, i].astype(float).tolist() for i, param in enumerate(params)})

            recipe_arr = np.asarray(recipe, dtype=np.int8)
            compatible = []
            for key in target_keys:
                axes, supp = target_axes[key]
                if np.all(recipe_arr[supp] == axes[supp]):
                    compatible.append(key)
                    counts[key] += int(shots)
            compatible_by_recipe.append(compatible)

        result = sim.run(
            circuits,
            shots=int(shots),
            memory=True,
            parameter_binds=parameter_binds,
            seed_simulator=int(_derive_seed(seed, 9100, chunk_idx, shots, len(items))),
        ).result()

        for recipe_idx, compatible in enumerate(compatible_by_recipe):
            if not compatible:
                continue
            for bind_idx, (j, sign) in enumerate(meta):
                result_idx = recipe_idx * num_shifts + bind_idx
                bits = _bits_from_memory(result.get_memory(result_idx), n).astype(np.int8)
                dest = plus_sums[j] if sign > 0 else minus_sums[j]
                for key in compatible:
                    _axes, supp = target_axes[key]
                    eig = 1 - 2 * bits[:, supp]
                    dest[key] += float(np.sum(np.prod(eig, axis=1)))

    missing_h = [key for key in h_keys if counts.get(key, 0) <= 0]
    missing_b = [key for key in basis if counts.get(key, 0) <= 0]
    if missing_h:
        raise RuntimeError(f"joint schedule has zero Hamiltonian coverage for {len(missing_h)} terms")
    if missing_b:
        raise RuntimeError(f"joint schedule has zero B-score coverage for {len(missing_b)} terms")

    for j in rows:
        ridx = row_to_idx[j]
        for bi, key in enumerate(basis):
            c = max(counts[key], 1)
            B[ridx, bi] = 0.5 * ((plus_sums[j][key] / c) - (minus_sums[j][key] / c))
        plus_E = sum(h_coeff[key] * (plus_sums[j][key] / max(counts[key], 1)) for key in h_keys)
        minus_E = sum(h_coeff[key] * (minus_sums[j][key] / max(counts[key], 1)) for key in h_keys)
        grad_rows[ridx] = 0.5 * (plus_E - minus_E)

    b_cov = coverage_for_keys(basis, schedule, n)
    h_stats = hamiltonian_coverage_stats(H, schedule, n)
    h_min = float(h_stats["H_min_coverage"])
    target_h = float(max(int(min_h_coverage), 0))
    stats = {
        **h_stats,
        **summarize_coverage_by_weight("B", b_cov),
        "H_target_coverage": target_h,
        "H_coverage_meets_target": float(h_min >= target_h),
        "joint_schedule_unique_recipes": float(len(schedule)),
        "joint_schedule_shots_per_row_pair": float(sum(shots for _recipe, shots in schedule)),
    }
    total_shots = int(2 * len(rows) * sum(shots for _recipe, shots in schedule))
    return grad_rows, B, total_shots, stats


def block_specs(n: int, depth: int, k: int, block_radius: int) -> list[dict]:
    specs: list[dict] = []
    for q in range(n):
        lo = max(0, q - block_radius)
        hi = min(n - 1, q + block_radius)
        window = list(range(lo, hi + 1))
        basis = local_basis(window, min(k, len(window)))
        rows = (
            [2 * n * layer + 2 * q for layer in range(depth)]
            + [2 * n * layer + 2 * q + 1 for layer in range(depth)]
        )
        specs.append({"q": q, "window": window, "basis": basis, "rows": rows})
    return specs


def build_block_metrics_joint_grad(
    theta: np.ndarray,
    H: dict[PauliKey, float],
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    k: int,
    block_radius: int,
    shots_A_per_recipe: int,
    shots_B_per_recipe: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
    gamma: float,
    metric_kind: str = "sld",
    joint_min_h_coverage: int,
    recipe_batch_size: int = 16,
) -> tuple[np.ndarray, list[dict], int, dict]:

    specs = block_specs(n, depth, k, block_radius)
    p_dim = int(theta.size)
    grad = np.zeros(p_dim, dtype=float)
    blocks: list[dict] = []
    t0 = time.time()

    windows = [spec["window"] for spec in specs]
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model, n_wires=n, entangler=entangler, rotation_pattern=("Y", "Z")
        )
        if noise_injection == "aer_native"
        else None
    )
    joint_sim = AerSimulator(
        method="statevector",
        seed_simulator=int(_derive_seed(seed, 3000)),
        noise_model=native_noise,
        runtime_parameter_bind_enable=True,
    )
    schedule_A = shared_A_schedule(n, windows, shots_A_per_recipe)
    bits_A = run_schedule(
        theta,
        schedule_A,
        model=model,
        n=n,
        depth=depth,
        seed=_derive_seed(seed, 1000),
        entangler=entangler,
        noise_scope=noise_scope,
        noise_injection=noise_injection,
    )
    A_shots = int(sum(shots for _recipe, shots in schedule_A))

    block_sizes = []
    B_cov_samples: list[tuple[PauliKey, int]] = []
    H_cov_mins = []
    H_cov_means = []
    H_cov_maxs = []
    H_cov_meets = []
    joint_recipe_counts = []
    joint_shots_per_pair = []
    joint_shots = 0
    A_full_cov_all: dict[PauliKey, int] = {}
    A_split1_cov_all: dict[PauliKey, int] = {}
    A_split2_cov_all: dict[PauliKey, int] = {}
    for spec in specs:
        q = int(spec["q"])
        basis = list(spec["basis"])
        rows = list(spec["rows"])
        needed = product_keys(basis)
        means_full, _counts_full = means_counts_from_schedule_bits(needed, schedule_A, bits_A, n)
        means_1, _counts_1 = means_counts_from_schedule_bits(needed, schedule_A, bits_A, n, split=0)
        means_2, _counts_2 = means_counts_from_schedule_bits(needed, schedule_A, bits_A, n, split=1)
        A = A_from_crossfit_means(basis, means_full, means_1, means_2)

        split1_schedule = [(recipe, int(shots) // 2) for recipe, shots in schedule_A]
        split2_schedule = [(recipe, int(shots) - int(shots) // 2) for recipe, shots in schedule_A]
        for key, val in coverage_for_keys(needed, schedule_A, n).items():
            A_full_cov_all[key] = max(A_full_cov_all.get(key, 0), int(val))
        for key, val in coverage_for_keys(needed, split1_schedule, n).items():
            A_split1_cov_all[key] = max(A_split1_cov_all.get(key, 0), int(val))
        for key, val in coverage_for_keys(needed, split2_schedule, n).items():
            A_split2_cov_all[key] = max(A_split2_cov_all.get(key, 0), int(val))

        schedule_j = window_schedule(
            n,
            spec["window"],
            shots_B_per_recipe,
            H=H,
            min_h_coverage=joint_min_h_coverage,
        )
        grad_rows, B, bshots, jstats = estimate_grad_and_B_for_block_joint(
            theta,
            rows,
            basis,
            schedule_j,
            H,
            model=model,
            n=n,
            depth=depth,
            seed=_derive_seed(seed, 2000 + q),
            entangler=entangler,
            noise_scope=noise_scope,
            noise_injection=noise_injection,
            min_h_coverage=joint_min_h_coverage,
            simulator=joint_sim,
            native_noise_model=native_noise,
            recipe_batch_size=recipe_batch_size,
        )
        for ridx, row in enumerate(rows):
            grad[row] = grad_rows[ridx]
        if metric_kind == "sld":
            F = metric_from_AB(A, B, gamma)
        elif metric_kind == "local_hs":
            F = (2.0 ** (1 - len(spec["window"]))) * (B @ B.T)
            F = 0.5 * (F + F.T)
        else:
            raise ValueError(f"unknown block metric kind: {metric_kind}")
        blocks.append({"rows": rows, "F": F})
        block_sizes.append((len(rows), len(basis), 3 ** len(spec["window"])))
        joint_shots += int(bshots)
        H_cov_mins.append(jstats["H_min_coverage"])
        H_cov_means.append(jstats["H_mean_coverage"])
        H_cov_maxs.append(jstats["H_max_coverage"])
        H_cov_meets.append(jstats["H_coverage_meets_target"])
        joint_recipe_counts.append(jstats["joint_schedule_unique_recipes"])
        joint_shots_per_pair.append(jstats["joint_schedule_shots_per_row_pair"])
        for key, val in coverage_for_keys(basis, schedule_j, n).items():
            B_cov_samples.append((key, int(val)))

    total_shots = A_shots + joint_shots
    stats = {
        "metric_time_sec": time.time() - t0,
        "metric_shots": total_shots,
        "A_shots": A_shots,
        "A_unique_recipes": float(len(schedule_A)),
        "joint_grad_B_shots": int(joint_shots),
        "joint_schedule_unique_recipes_mean": float(np.mean(joint_recipe_counts)),
        "joint_schedule_shots_per_row_pair_mean": float(np.mean(joint_shots_per_pair)),
        "recipe_batch_size": float(recipe_batch_size),
        "block_rows_mean": float(np.mean([x[0] for x in block_sizes])),
        "block_basis_mean": float(np.mean([x[1] for x in block_sizes])),
        "block_recipes_mean": float(np.mean([x[2] for x in block_sizes])),
        "H_min_coverage": float(np.min(H_cov_mins)),
        "H_mean_coverage": float(np.mean(H_cov_means)),
        "H_max_coverage": float(np.max(H_cov_maxs)),
        "H_target_coverage": float(joint_min_h_coverage),
        "H_coverage_meets_target": float(np.min(H_cov_meets)),
        **summarize_coverage_by_weight("A_full", A_full_cov_all),
        **summarize_coverage_by_weight("A_split1", A_split1_cov_all),
        **summarize_coverage_by_weight("A_split2", A_split2_cov_all),
        **summarize_coverage_samples_by_weight("B", B_cov_samples),
    }
    return grad, blocks, total_shots, stats


def build_block_metrics(
    theta: np.ndarray,
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    k: int,
    block_radius: int,
    shots_A_per_recipe: int,
    shots_B_per_recipe: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
    gamma: float,
    metric_kind: str = "sld",
) -> tuple[list[dict], int, dict]:
    p = theta.size
    # Match get_parameterized_hea_measurement_circuit_qiskit:
    # for each layer, parameters are ordered by qubit, then by rotation
    # pattern ("Y", "Z"): q0-Y, q0-Z, q1-Y, q1-Z, ...
    rows_by_qubit = {
        q: [2 * n * layer + 2 * q for layer in range(depth)]
        + [2 * n * layer + 2 * q + 1 for layer in range(depth)]
        for q in range(n)
    }
    blocks: list[dict] = []
    shots = 0
    block_sizes = []
    t0 = time.time()
    for q in range(n):
        lo = max(0, q - block_radius)
        hi = min(n - 1, q + block_radius)
        window = list(range(lo, hi + 1))
        basis = local_basis(window, min(k, len(window)))
        recipes = window_recipes(n, window)
        needed = product_keys(basis)
        bits_A = run_unshifted_recipes(
            theta,
            model=model,
            n=n,
            depth=depth,
            recipes=recipes,
            shots_per_recipe=shots_A_per_recipe,
            seed=_derive_seed(seed, 1000 + q),
            entangler=entangler,
            noise_scope=noise_scope,
            noise_injection=noise_injection,
        )
        means = means_from_recipe_bits(needed, recipes, bits_A, n)
        A = A_from_means(basis, means)
        rows = rows_by_qubit[q]
        B = estimate_B_for_block(
            theta,
            rows,
            basis,
            recipes,
            model=model,
            n=n,
            depth=depth,
            shots_per_recipe=shots_B_per_recipe,
            seed=_derive_seed(seed, 2000 + q),
            entangler=entangler,
            noise_scope=noise_scope,
            noise_injection=noise_injection,
        )
        if metric_kind == "sld":
            F = metric_from_AB(A, B, gamma)
        elif metric_kind == "local_hs":
            F = (2.0 ** (1 - len(window))) * (B @ B.T)
            F = 0.5 * (F + F.T)
        else:
            raise ValueError(f"unknown block metric kind: {metric_kind}")
        blocks.append({"rows": rows, "F": F})
        block_sizes.append((len(rows), len(basis), len(recipes)))
        shots += len(recipes) * shots_A_per_recipe
        shots += 2 * len(rows) * len(recipes) * shots_B_per_recipe
    stats = {
        "metric_time_sec": time.time() - t0,
        "metric_shots": shots,
        "block_rows_mean": float(np.mean([x[0] for x in block_sizes])),
        "block_basis_mean": float(np.mean([x[1] for x in block_sizes])),
        "block_recipes_mean": float(np.mean([x[2] for x in block_sizes])),
    }
    return blocks, shots, stats


def build_block_update(
    theta: np.ndarray,
    grad: np.ndarray,
    *,
    model: PauliLindbladModel,
    n: int,
    depth: int,
    k: int,
    block_radius: int,
    shots_A_per_recipe: int,
    shots_B_per_recipe: int,
    seed: int,
    entangler: str,
    noise_scope: str,
    noise_injection: str,
    mu: float,
    gamma: float,
) -> tuple[np.ndarray, int, dict]:
    blocks, shots, stats = build_block_metrics(
        theta,
        model=model,
        n=n,
        depth=depth,
        k=k,
        block_radius=block_radius,
        shots_A_per_recipe=shots_A_per_recipe,
        shots_B_per_recipe=shots_B_per_recipe,
        seed=seed,
        entangler=entangler,
        noise_scope=noise_scope,
        noise_injection=noise_injection,
        gamma=gamma,
    )
    return solve_block_metrics(blocks, grad, mu), shots, stats


def clip(u: np.ndarray, max_norm: float) -> np.ndarray:
    nrm = float(np.linalg.norm(u))
    if max_norm > 0 and nrm > max_norm:
        return u * (max_norm / nrm)
    return u


def parse_float_list(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("empty float list")
    return vals


def plot_curves(records: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = sorted({r["method"] for r in records})
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for method in methods:
        rs = sorted([r for r in records if r["method"] == method], key=lambda x: x["step"])
        ax.plot([r["step"] for r in rs], [r["energy"] for r in rs], marker="o", ms=2.5, label=method)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Noisy Heisenberg energy")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "energy_vs_iteration.png", dpi=180)
    fig.savefig(out_dir / "energy_vs_iteration.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for method in methods:
        rs = sorted([r for r in records if r["method"] == method], key=lambda x: x["step"])
        ax.plot([r["cumulative_shots"] for r in rs], [r["energy"] for r in rs], marker="o", ms=2.5, label=method)
    ax.set_xlabel("Cumulative circuit shots")
    ax.set_ylabel("Noisy Heisenberg energy")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "energy_vs_cumulative_shots.png", dpi=180)
    fig.savefig(out_dir / "energy_vs_cumulative_shots.pdf")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-wires", type=int, default=12)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--methods", default="sgd,adam,block_sld")
    p.add_argument("--hamiltonian", default="heisenberg")
    p.add_argument("--entangler", default="chain")
    p.add_argument("--noise-model", default="local_complete")
    p.add_argument("--noise-scope", default="gate_local")
    p.add_argument("--noise-injection", default="aer_native")
    p.add_argument("--lmin", type=float, default=0.0005)
    p.add_argument("--two-qubit-lmin", type=float, default=-1.0)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--block-radius", type=int, default=1)
    p.add_argument("--metric-refresh", type=int, default=10)
    p.add_argument("--block-refresh-acquisition", choices=("joint", "separate"), default="joint")
    p.add_argument("--shot-accounting", choices=("qwc", "executed"), default="qwc")
    p.add_argument("--hamiltonian-qwc-groups", type=int, default=3)
    p.add_argument(
        "--joint-min-H-coverage",
        dest="joint_min_h_coverage",
        type=int,
        default=-1,
        help=(
            "Minimum effective samples per Hamiltonian Pauli term in the joint "
            "refresh-step g+B schedule. Negative derives the per-group target "
            "ceil(--grad-shots / --hamiltonian-qwc-groups)."
        ),
    )
    p.add_argument("--grad-shots", type=int, default=1536)
    p.add_argument("--energy-shots", type=int, default=1024)
    p.add_argument(
        "--fast-dense-objective",
        action="store_true",
        help=(
            "Use dense adjoint gradients with centered grouped-Hamiltonian "
            "shot noise between metric refreshes. This is a fast pilot mode; "
            "metric estimators remain unchanged."
        ),
    )
    p.add_argument("--shots-A-per-recipe", type=int, default=32)
    p.add_argument("--shots-B-per-recipe", type=int, default=32)
    p.add_argument(
        "--recipe-batch-size",
        type=int,
        default=16,
        help="Number of equal-shot local Pauli recipes submitted per Aer job in joint g+B refreshes.",
    )
    p.add_argument("--lr-sgd", type=float, default=0.25)
    p.add_argument("--lr-adam", type=float, default=0.25)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--lr-block", type=float, default=0.5)
    p.add_argument("--lr-wa", type=float, default=0.5)
    p.add_argument("--lr-koczor", type=float, default=0.5)
    p.add_argument("--wa-shots-per-recipe", type=int, default=64)
    p.add_argument(
        "--wa-shadow-snapshots",
        type=int,
        default=128,
        help=(
            "Total classical-shadow snapshots per shifted state for the "
            "WA-QNG shadow baseline; split into two cross-fit batches."
        ),
    )
    p.add_argument("--koczor-shots-per-overlap", type=int, default=64)
    p.add_argument(
        "--koczor-bind-batch-size",
        type=int,
        default=32,
        help="Shifted circuits submitted per Aer job for trajectory-based Koczor overlaps.",
    )
    p.add_argument("--line-search-factors", default="1.0,0.5,0.25,0.125,0.0")
    p.add_argument("--line-search-shots", type=int, default=0)
    p.add_argument("--mu", type=float, default=0.1)
    p.add_argument("--mu-block", type=float, default=-1.0)
    p.add_argument("--mu-wa", type=float, default=-1.0)
    p.add_argument("--mu-koczor", type=float, default=-1.0)
    p.add_argument("--gamma", type=float, default=0.01)
    p.add_argument("--update-clip", type=float, default=1.0)
    p.add_argument("--theta-scale", type=float, default=0.7)
    p.add_argument("--plot-every", type=int, default=0)
    p.add_argument("--skip-final-plots", action="store_true")
    p.add_argument("--out-dir", default="tmp_results/block_local_sld_12q_d6_50step")
    p.add_argument(
        "--fixed-out-dir",
        action="store_true",
        help="Write directly to --out-dir instead of creating a timestamped child directory.",
    )
    args = p.parse_args()

    base_out_dir = Path(args.out_dir)
    if args.fixed_out_dir:
        out_dir = base_out_dir
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        lmin_label = f"{args.lmin:g}".replace(".", "p").replace("-", "m")
        run_name = (
            f"{stamp}_n{args.n_wires}_d{args.depth}_seed{args.seed}"
            f"_lmin{lmin_label}_k{args.k}"
        )
        out_dir = base_out_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    args.output_base_dir = str(base_out_dir)
    args.run_dir = str(out_dir)
    print(f"writing outputs to {out_dir}", flush=True)
    methods = parse_methods(args.methods)
    H = base.make_paulisum(args.hamiltonian, args.n_wires)
    model = base.make_noise_model(args.noise_model, args.n_wires, args.lmin, args.two_qubit_lmin, args.entangler)
    p_dim = 2 * args.n_wires * args.depth
    theta0 = np.random.default_rng(args.seed).uniform(-args.theta_scale, args.theta_scale, size=p_dim)
    thetas = {m: theta0.copy() for m in methods}
    adam_state = {
        m: {
            "t": 0,
            "m": np.zeros(p_dim, dtype=float),
            "v": np.zeros(p_dim, dtype=float),
        }
        for m in methods
        if m == "adam"
    }
    cached_metrics: dict[str, object] = {}
    cumulative = {m: 0 for m in methods}
    cumulative_executed = {m: 0 for m in methods}
    cumulative_qwc = {m: 0 for m in methods}
    records: list[dict] = []
    line_search_factors = parse_float_list(args.line_search_factors)
    line_search_shots = int(args.line_search_shots) if args.line_search_shots > 0 else int(args.energy_shots)
    if args.joint_min_h_coverage < 0:
        joint_min_h_coverage = int(math.ceil(float(args.grad_shots) / max(int(args.hamiltonian_qwc_groups), 1)))
    else:
        joint_min_h_coverage = int(args.joint_min_h_coverage)
    args.effective_joint_min_H_coverage = joint_min_h_coverage
    mu_block = float(args.mu if args.mu_block < 0.0 else args.mu_block)
    mu_wa = float(args.mu if args.mu_wa < 0.0 else args.mu_wa)
    mu_koczor = float(args.mu if args.mu_koczor < 0.0 else args.mu_koczor)
    args.effective_mu_block = mu_block
    args.effective_mu_wa = mu_wa
    args.effective_mu_koczor = mu_koczor
    args.backend_shot_count_semantics = (
        "noisy_energy_qiskit_cached and noisy_energy_paramshift_grad_qiskit_runtime_bind "
        "return executed total shots split across Hamiltonian groups; cumulative_qwc_shots "
        "rescales those totals by --hamiltonian-qwc-groups for hardware-facing QWC accounting."
    )
    args.objective_estimator = (
        "dense adjoint mean plus centered grouped-Hamiltonian shot noise"
        if args.fast_dense_objective
        else "Qiskit Aer parameter-shift sampling"
    )
    t0 = time.time()

    for method in methods:
        exact_e = None
        if args.fast_dense_objective:
            rho0 = _dense_noisy_state(
                thetas[method],
                n=args.n_wires,
                depth=args.depth,
                entangler=args.entangler,
                lmin=args.lmin,
                noise_model=args.noise_model,
                noise_scope=args.noise_scope,
            )
            e = _sample_dense_energy(
                rho0, args.energy_shots, np.random.default_rng(args.seed * 100000 + 17), args.hamiltonian
            )
            exact_e = _exact_dense_energy(rho0, args.hamiltonian)
            shots = int(args.energy_shots)
        else:
            e, shots = noisy_energy_qiskit_cached(
                thetas[method],
                model,
                args.n_wires,
                args.depth,
                H,
                args.energy_shots,
                seed=args.seed * 100000 + 17,
                entangler=args.entangler,
                noise_scope=args.noise_scope,
                noise_injection=args.noise_injection,
            )
        cumulative_executed[method] += int(shots)
        cumulative_qwc[method] += int(args.hamiltonian_qwc_groups) * int(shots)
        cumulative[method] = cumulative_qwc[method] if args.shot_accounting == "qwc" else cumulative_executed[method]
        rec0 = {
            "step": 0,
            "method": method,
            "energy": e,
            "cumulative_shots": cumulative[method],
            "cumulative_executed_shots": cumulative_executed[method],
            "cumulative_qwc_shots": cumulative_qwc[method],
            "elapsed_sec": time.time() - t0,
        }
        if exact_e is not None:
            rec0["exact_energy"] = exact_e
        records.append(rec0)

    for step in range(1, args.steps + 1):
        for method in methods:
            metric_stats = {}
            exact_e = None
            grad_eval_shots = 0
            refresh_block_metric = (
                method in {"block_sld", "block_sld_ls", "block_local_hs"}
                and (step == 1 or (step - 1) % args.metric_refresh == 0 or method not in cached_metrics)
            )
            if refresh_block_metric and args.block_refresh_acquisition == "joint":
                grad, blocks, joint_shots, metric_stats = build_block_metrics_joint_grad(
                    thetas[method],
                    H,
                    model=model,
                    n=args.n_wires,
                    depth=args.depth,
                    k=args.k,
                    block_radius=args.block_radius,
                    shots_A_per_recipe=args.shots_A_per_recipe,
                    shots_B_per_recipe=args.shots_B_per_recipe,
                    seed=args.seed * 100000 + step * 1000 + 777,
                    entangler=args.entangler,
                    noise_scope=args.noise_scope,
                    noise_injection=args.noise_injection,
                    gamma=args.gamma,
                    metric_kind="local_hs" if method == "block_local_hs" else "sld",
                    joint_min_h_coverage=joint_min_h_coverage,
                    recipe_batch_size=args.recipe_batch_size,
                )
                cached_metrics[method] = blocks
                cumulative_executed[method] += int(joint_shots)
                cumulative_qwc[method] += int(joint_shots)
                metric_stats["block_refresh_acquisition"] = "joint"
                metric_stats["grad_eval_shots"] = 0
            else:
                if args.fast_dense_objective:
                    _rho_grad, grad, _exact_energy, gshots = _dense_objective_and_shot_gradient(
                        thetas[method],
                        n=args.n_wires,
                        depth=args.depth,
                        grad_shots=args.grad_shots,
                        seed=args.seed * 100000 + step * 1000,
                        entangler=args.entangler,
                        lmin=args.lmin,
                        noise_model=args.noise_model,
                        noise_scope=args.noise_scope,
                        hamiltonian_name=args.hamiltonian,
                    )
                else:
                    grad, gshots = noisy_energy_paramshift_grad_qiskit_runtime_bind(
                        thetas[method],
                        model,
                        args.n_wires,
                        args.depth,
                        H,
                        args.grad_shots,
                        seed=args.seed * 100000 + step * 1000,
                        entangler=args.entangler,
                        noise_scope=args.noise_scope,
                        noise_injection=args.noise_injection,
                    )
                grad_eval_shots = int(gshots)
                cumulative_executed[method] += int(gshots)
                cumulative_qwc[method] += int(args.hamiltonian_qwc_groups) * int(gshots)
            if method in {"sgd", "sgd_ls"}:
                direction = grad
                lr = args.lr_sgd
            elif method == "adam":
                state = adam_state[method]
                state["t"] += 1
                beta1 = float(args.adam_beta1)
                beta2 = float(args.adam_beta2)
                state["m"] = beta1 * state["m"] + (1.0 - beta1) * grad
                state["v"] = beta2 * state["v"] + (1.0 - beta2) * (grad * grad)
                m_hat = state["m"] / (1.0 - beta1 ** state["t"])
                v_hat = state["v"] / (1.0 - beta2 ** state["t"])
                direction = m_hat / (np.sqrt(v_hat) + float(args.adam_eps))
                lr = args.lr_adam
                metric_stats = {
                    "adam_t": int(state["t"]),
                    "adam_m_norm": float(np.linalg.norm(state["m"])),
                    "adam_v_norm": float(np.linalg.norm(state["v"])),
                }
            elif method in {"wa_qng", "wa_qng_shared", "wa_qng_shadow"}:
                if step == 1 or (step - 1) % args.metric_refresh == 0 or method not in cached_metrics:
                    if method == "wa_qng":
                        F_wa, mshots, metric_stats = build_wa_qng_metric(
                            thetas[method],
                            H=H,
                            model=model,
                            n=args.n_wires,
                            depth=args.depth,
                            shots_per_recipe=args.wa_shots_per_recipe,
                            seed=args.seed * 100000 + step * 1000 + 1777,
                            entangler=args.entangler,
                            noise_scope=args.noise_scope,
                            noise_injection=args.noise_injection,
                        )
                    elif method == "wa_qng_shared":
                        F_wa, mshots, metric_stats = build_wa_qng_metric_shared(
                            thetas[method],
                            H=H,
                            model=model,
                            n=args.n_wires,
                            depth=args.depth,
                            shots_per_recipe=args.wa_shots_per_recipe,
                            seed=args.seed * 100000 + step * 1000 + 1827,
                            entangler=args.entangler,
                            noise_scope=args.noise_scope,
                            noise_injection=args.noise_injection,
                        )
                    else:
                        F_wa, mshots, metric_stats = build_wa_qng_shadow_metric(
                            thetas[method],
                            H=H,
                            model=model,
                            n=args.n_wires,
                            depth=args.depth,
                            snapshots=args.wa_shadow_snapshots,
                            seed=args.seed * 100000 + step * 1000 + 1877,
                            entangler=args.entangler,
                            noise_scope=args.noise_scope,
                            noise_injection=args.noise_injection,
                        )
                    cached_metrics[method] = F_wa
                    cumulative_executed[method] += int(mshots)
                    cumulative_qwc[method] += int(mshots)
                direction = psd_solve(np.asarray(cached_metrics[method], dtype=float), grad, mu_wa)
                lr = args.lr_wa
            elif method == "koczor_hs":
                if step == 1 or (step - 1) % args.metric_refresh == 0 or method not in cached_metrics:
                    F_hs, mshots, metric_stats = build_koczor_hs_metric(
                        thetas[method],
                        model=model,
                        n=args.n_wires,
                        depth=args.depth,
                        shots_per_overlap=args.koczor_shots_per_overlap,
                        seed=args.seed * 100000 + step * 1000 + 2777,
                        entangler=args.entangler,
                        noise_scope=args.noise_scope,
                        noise_injection=args.noise_injection,
                        bind_batch_size=args.koczor_bind_batch_size,
                    )
                    cached_metrics[method] = F_hs
                    cumulative_executed[method] += int(mshots)
                    cumulative_qwc[method] += int(mshots)
                direction = psd_solve(
                    np.asarray(cached_metrics[method], dtype=float), grad, mu_koczor
                )
                lr = args.lr_koczor
            else:
                if refresh_block_metric and args.block_refresh_acquisition == "separate":
                    blocks, mshots, metric_stats = build_block_metrics(
                        thetas[method],
                        model=model,
                        n=args.n_wires,
                        depth=args.depth,
                        k=args.k,
                        block_radius=args.block_radius,
                        shots_A_per_recipe=args.shots_A_per_recipe,
                        shots_B_per_recipe=args.shots_B_per_recipe,
                        seed=args.seed * 100000 + step * 1000 + 777,
                        entangler=args.entangler,
                        noise_scope=args.noise_scope,
                        noise_injection=args.noise_injection,
                        gamma=args.gamma,
                        metric_kind="local_hs" if method == "block_local_hs" else "sld",
                    )
                    cached_metrics[method] = blocks
                    cumulative_executed[method] += int(mshots)
                    cumulative_qwc[method] += int(mshots)
                    metric_stats["block_refresh_acquisition"] = "separate"
                    metric_stats["grad_eval_shots"] = int(grad_eval_shots)
                direction = solve_block_metrics(cached_metrics[method], grad, mu_block)
                lr = args.lr_block
            if refresh_block_metric and method in {"block_sld", "block_sld_ls", "block_local_hs"}:
                block_lambda_max = max(
                    float(
                        np.linalg.eigvalsh(
                            0.5
                            * (
                                np.asarray(block["F"], dtype=float)
                                + np.asarray(block["F"], dtype=float).T
                            )
                        )[-1]
                    )
                    for block in cached_metrics[method]
                )
                ridge_direction = grad / mu_block
                direction_denominator = float(
                    np.linalg.norm(direction) * np.linalg.norm(ridge_direction)
                )
                metric_stats["block_lambda_max"] = block_lambda_max
                metric_stats["block_lambda_max_over_mu"] = block_lambda_max / mu_block
                metric_stats["block_vs_ridge_cosine"] = (
                    float(np.dot(direction, ridge_direction) / direction_denominator)
                    if direction_denominator > 1e-14
                    else float("nan")
                )
                metric_stats["block_relative_direction_change"] = float(
                    np.linalg.norm(direction - ridge_direction)
                    / max(float(np.linalg.norm(ridge_direction)), 1e-14)
                )
            raw_update_norm = float(np.linalg.norm(direction))
            direction = clip(direction, args.update_clip)
            update_was_clipped = bool(
                args.update_clip > 0 and raw_update_norm > args.update_clip
            )
            selected_lr = lr
            accepted = True
            line_search_trials = 0
            if method in {"sgd_ls", "block_sld_ls"}:
                best_e = math.inf
                best_theta = thetas[method]
                selected_lr = 0.0
                for idx, factor in enumerate(line_search_factors):
                    candidate_lr = lr * factor
                    candidate_theta = thetas[method] - candidate_lr * direction
                    cand_e, cand_shots = noisy_energy_qiskit_cached(
                        candidate_theta,
                        model,
                        args.n_wires,
                        args.depth,
                        H,
                        line_search_shots,
                        seed=(
                            args.seed * 100000
                            + step * 1000
                            + 9000
                            + method_seed_offset(method) * 10
                            + idx
                        ),
                        entangler=args.entangler,
                        noise_scope=args.noise_scope,
                        noise_injection=args.noise_injection,
                    )
                    cumulative_executed[method] += int(cand_shots)
                    cumulative_qwc[method] += int(args.hamiltonian_qwc_groups) * int(cand_shots)
                    line_search_trials += 1
                    if cand_e < best_e:
                        best_e = cand_e
                        best_theta = candidate_theta
                        selected_lr = candidate_lr
                thetas[method] = best_theta
                e = best_e
                eshots = 0
                accepted = selected_lr > 0.0
            else:
                thetas[method] = thetas[method] - lr * direction
                if args.fast_dense_objective:
                    rho_energy = _dense_noisy_state(
                        thetas[method],
                        n=args.n_wires,
                        depth=args.depth,
                        entangler=args.entangler,
                        lmin=args.lmin,
                        noise_model=args.noise_model,
                        noise_scope=args.noise_scope,
                    )
                    e = _sample_dense_energy(
                        rho_energy,
                        args.energy_shots,
                        np.random.default_rng(args.seed * 100000 + step * 1000 + 3),
                        args.hamiltonian,
                    )
                    exact_e = _exact_dense_energy(rho_energy, args.hamiltonian)
                    eshots = int(args.energy_shots)
                else:
                    e, eshots = noisy_energy_qiskit_cached(
                        thetas[method],
                        model,
                        args.n_wires,
                        args.depth,
                        H,
                        args.energy_shots,
                        seed=args.seed * 100000 + step * 1000 + 3,
                        entangler=args.entangler,
                        noise_scope=args.noise_scope,
                        noise_injection=args.noise_injection,
                    )
                cumulative_executed[method] += int(eshots)
                cumulative_qwc[method] += int(args.hamiltonian_qwc_groups) * int(eshots)
            cumulative[method] = cumulative_qwc[method] if args.shot_accounting == "qwc" else cumulative_executed[method]
            rec = {
                "step": step,
                "method": method,
                "energy": e,
                "cumulative_shots": cumulative[method],
                "cumulative_executed_shots": cumulative_executed[method],
                "cumulative_qwc_shots": cumulative_qwc[method],
                "grad_norm": float(np.linalg.norm(grad)),
                "raw_update_norm": raw_update_norm,
                "update_norm": float(np.linalg.norm(direction)),
                "update_was_clipped": update_was_clipped,
                "selected_lr": float(selected_lr),
                "accepted": bool(accepted),
                "line_search_trials": int(line_search_trials),
                "energy_eval_shots": int(eshots),
                "grad_eval_shots": int(grad_eval_shots),
                "elapsed_sec": time.time() - t0,
            }
            if exact_e is not None:
                rec["exact_energy"] = exact_e
            rec.update(metric_stats)
            records.append(rec)
        msg = ", ".join(f"{m}={records[-len(methods)+i]['energy']:.4f}" for i, m in enumerate(methods))
        print(f"step={step}/{args.steps}: {msg}", flush=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_tmp = out_dir / "progress.json"
        raw_tmp.write_text(json.dumps({"args": vars(args), "records": records}, indent=2))
        if args.plot_every > 0 and step % args.plot_every == 0:
            plot_curves(records, out_dir)

    raw_path = out_dir / "block_local_sld_12q_raw.json"
    csv_path = out_dir / "block_local_sld_12q_curves.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps({"args": vars(args), "records": records}, indent=2))
    with csv_path.open("w", newline="") as f:
        fields = sorted({k for r in records for k in r})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    if not args.skip_final_plots:
        plot_curves(records, out_dir)
    print(f"wrote {raw_path}")
    print(f"wrote {csv_path}")
    if not args.skip_final_plots:
        print(f"wrote {out_dir / 'energy_vs_iteration.png'}")
        print(f"wrote {out_dir / 'energy_vs_cumulative_shots.png'}")


if __name__ == "__main__":
    main()
