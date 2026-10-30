from __future__ import annotations

import argparse
import csv
import functools
import itertools
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import pennylane as qml

import small6q_finite_shot_runner as ref
from qng_modular.bitmask import entangler_layer_pairs


PauliKey = ref.PauliKey


def _axis_bits(axis: int) -> tuple[int, int]:
    return ((0, 0), (1, 0), (1, 1), (0, 1))[int(axis)]


def _bits_axis(x: int, z: int) -> int:
    return {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[(int(x), int(z))]


def _compose_axis(left: int, right: int) -> int:
    lx, lz = _axis_bits(left)
    rx, rz = _axis_bits(right)
    return _bits_axis(lx ^ rx, lz ^ rz)


def gate_supports(n: int, depth: int) -> tuple[tuple[int, ...], ...]:
    supports: list[tuple[int, ...]] = []
    for layer in range(depth):
        for q in range(n):
            supports.extend(((q,), (q,)))  # RY and RZ
        supports.extend(tuple(pair) for pair in entangler_layer_pairs(n, layer, "chain"))
    return tuple(supports)


def sample_gate_local_realization(
    supports: tuple[tuple[int, ...], ...],
    eta: float,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...], ...]:

    p_error = 0.5 * (1.0 - math.exp(-2.0 * float(eta)))
    realization: list[tuple[int, ...]] = []
    for support in supports:
        combined = [0] * len(support)
        generators = itertools.product((0, 1, 2, 3), repeat=len(support))
        for generator in generators:
            if all(axis == 0 for axis in generator):
                continue
            if rng.random() >= p_error:
                continue
            for index, axis in enumerate(generator):
                combined[index] = _compose_axis(combined[index], int(axis))
        realization.append(tuple(combined))
    return tuple(realization)


def sample_realization_bank(
    supports: tuple[tuple[int, ...], ...],
    eta: float,
    trajectories: int,
    seed: int,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    rng = np.random.default_rng(int(seed))
    return tuple(sample_gate_local_realization(supports, eta, rng) for _ in range(trajectories))


def apply_axis(axis: int, wire: int) -> None:
    if axis == 1:
        qml.PauliX(wires=wire)
    elif axis == 2:
        qml.PauliY(wires=wire)
    elif axis == 3:
        qml.PauliZ(wires=wire)


def apply_noisy_hea(
    theta: np.ndarray,
    realization: tuple[tuple[int, ...], ...],
    n: int,
    depth: int,
) -> None:
    slot = 0
    parameter = 0
    for layer in range(depth):
        for q in range(n):
            qml.RY(theta[parameter], wires=q)
            parameter += 1
            for axis in realization[slot]:
                apply_axis(axis, q)
            slot += 1

            qml.RZ(theta[parameter], wires=q)
            parameter += 1
            for axis in realization[slot]:
                apply_axis(axis, q)
            slot += 1

        for control, target in entangler_layer_pairs(n, layer, "chain"):
            qml.CNOT(wires=(control, target))
            for axis, wire in zip(realization[slot], (control, target)):
                apply_axis(axis, wire)
            slot += 1
    if slot != len(realization):
        raise RuntimeError(f"consumed {slot} noise slots, expected {len(realization)}")


def pauli_observable(key: PauliKey, n: int):
    factors = []
    for q in range(n):
        word = ref.key_to_word_on_wire(key, q)
        if word == "X":
            factors.append(qml.PauliX(q))
        elif word == "Y":
            factors.append(qml.PauliY(q))
        elif word == "Z":
            factors.append(qml.PauliZ(q))
    if not factors:
        return qml.Identity(0)
    if len(factors) == 1:
        return factors[0]
    return qml.prod(*factors)


class MomentEngine:
    def __init__(self, n: int, depth: int, eta: float, trajectories: int):
        self.n = int(n)
        self.depth = int(depth)
        self.eta = float(eta)
        self.trajectories = int(trajectories)
        self.supports = gate_supports(self.n, self.depth)
        self._qnodes: dict[tuple[PauliKey, ...], object] = {}

    def qnode(self, keys: tuple[PauliKey, ...]):
        if keys in self._qnodes:
            return self._qnodes[keys]
        observables = tuple(pauli_observable(key, self.n) for key in keys)
        device = qml.device("lightning.qubit", wires=self.n, shots=None)

        @qml.qnode(device, interface=None, diff_method=None)
        def circuit(theta, realization):
            apply_noisy_hea(theta, realization, self.n, self.depth)
            return tuple(qml.expval(observable) for observable in observables)

        self._qnodes[keys] = circuit
        return circuit

    def moments(
        self,
        theta: np.ndarray,
        keys: tuple[PauliKey, ...],
        bank: tuple[tuple[tuple[int, ...], ...], ...],
    ) -> dict[PauliKey, float]:
        if not keys:
            return {(0, 0): 1.0}
        circuit = self.qnode(keys)
        values = []
        for realization in bank:
            result = np.asarray(circuit(theta, realization), dtype=float).reshape(-1)
            values.append(result)
        means = np.mean(np.stack(values, axis=0), axis=0)
        out = {key: float(np.clip(value, -1.0, 1.0)) for key, value in zip(keys, means)}
        out[(0, 0)] = 1.0
        return out

    def bank(self, seed: int):
        return sample_realization_bank(self.supports, self.eta, self.trajectories, seed)


def sample_pauli_mean(mean: float, shots: int, rng: np.random.Generator) -> float:
    if shots <= 0:
        raise ValueError("shots must be positive")
    probability = float(np.clip(0.5 * (1.0 + mean), 0.0, 1.0))
    plus = int(rng.binomial(int(shots), probability))
    return float((2 * plus - int(shots)) / int(shots))


def hamiltonian_axis(key: PauliKey, n: int) -> str:
    words = {ref.key_to_word_on_wire(key, q) for q in range(n)} - {"I"}
    return next(iter(words)) if len(words) == 1 else "mixed"


def sample_energy(
    means: dict[PauliKey, float],
    hamiltonian: dict[PauliKey, float],
    shots: int,
    n: int,
    rng: np.random.Generator,
) -> float:
    groups: dict[str, list[tuple[PauliKey, float]]] = {}
    for key, coefficient in hamiltonian.items():
        groups.setdefault(hamiltonian_axis(key, n), []).append((key, float(coefficient)))
    group_names = sorted(groups)
    counts = {name: shots // len(group_names) for name in group_names}
    for name in group_names[: shots % len(group_names)]:
        counts[name] += 1
    estimate = 0.0
    for name in group_names:
        count = max(int(counts[name]), 1)
        for key, coefficient in groups[name]:
            estimate += coefficient * sample_pauli_mean(means[key], count, rng)
    return float(estimate)


def _outcome_signs(width: int) -> tuple[np.ndarray, np.ndarray]:
    outcomes = np.arange(2**width, dtype=np.int64)
    bits = ((outcomes[:, None] >> np.arange(width)) & 1).astype(np.int8)
    return bits, 1.0 - 2.0 * bits


@functools.lru_cache(maxsize=None)
def _cached_outcome_signs(width: int) -> tuple[np.ndarray, np.ndarray]:
    return _outcome_signs(width)


def sample_local_recipe_bits(
    means: dict[PauliKey, float],
    n: int,
    window: list[int],
    local_axes: tuple[int, ...],
    shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    width = len(window)
    local_bits, signs = _cached_outcome_signs(width)
    probabilities = np.zeros(2**width, dtype=float)
    for mask in range(2**width):
        letters = tuple((local_axes[j] + 1) if ((mask >> j) & 1) else 0 for j in range(width))
        key = ref.key_from_letters(window, letters)
        product = np.prod(signs[:, [j for j in range(width) if (mask >> j) & 1]], axis=1) if mask else 1.0
        probabilities += means.get(key, 0.0) * product
    probabilities /= float(2**width)
    probabilities = np.maximum(probabilities, 0.0)
    total = float(probabilities.sum())
    probabilities = probabilities / total if total > 0 else np.full_like(probabilities, 1.0 / len(probabilities))
    sampled = rng.choice(2**width, size=int(shots), p=probabilities)
    full_bits = np.zeros((int(shots), n), dtype=np.int8)
    full_bits[:, window] = local_bits[sampled]
    return full_bits


def sample_window_schedule(
    means: dict[PauliKey, float],
    n: int,
    window: list[int],
    shots_per_recipe: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[tuple[int, ...], int]], list[np.ndarray]]:
    schedule = []
    bits = []
    for local_axes in itertools.product((0, 1, 2), repeat=len(window)):
        recipe = ref.recipe_for_window(n, window, local_axes)
        schedule.append((recipe, int(shots_per_recipe)))
        bits.append(sample_local_recipe_bits(means, n, window, local_axes, shots_per_recipe, rng))
    return schedule, bits


def sampled_window_means(
    population: dict[PauliKey, float],
    basis: list[PauliKey],
    n: int,
    window: list[int],
    shots_per_recipe: int,
    rng: np.random.Generator,
) -> dict[PauliKey, float]:
    schedule, bits = sample_window_schedule(population, n, window, shots_per_recipe, rng)
    keys = ref.product_keys(basis)
    means, _counts = ref.means_counts_from_schedule_bits(keys, schedule, bits, n)
    return means


def sampled_window_A(
    population: dict[PauliKey, float],
    basis: list[PauliKey],
    n: int,
    window: list[int],
    shots_per_recipe: int,
    rng: np.random.Generator,
) -> np.ndarray:
    schedule, bits = sample_window_schedule(population, n, window, shots_per_recipe, rng)
    keys = ref.product_keys(basis)
    full, _ = ref.means_counts_from_schedule_bits(keys, schedule, bits, n)
    split1, _ = ref.means_counts_from_schedule_bits(keys, schedule, bits, n, split=0)
    split2, _ = ref.means_counts_from_schedule_bits(keys, schedule, bits, n, split=1)
    return ref.A_from_crossfit_means(basis, full, split1, split2)


def shadow_mean(mean: float, weight: int, snapshots: int, rng: np.random.Generator) -> float:
    match_probability = 3.0 ** (-int(weight))
    matches = int(rng.binomial(int(snapshots), match_probability))
    if matches == 0:
        return 0.0
    plus_probability = float(np.clip(0.5 * (1.0 + mean), 0.0, 1.0))
    plus = int(rng.binomial(matches, plus_probability))
    signed_sum = 2 * plus - matches
    return float((3.0**int(weight)) * signed_sum / int(snapshots))


def shifted_energy_gradient(
    theta: np.ndarray,
    engine: MomentEngine,
    hamiltonian: dict[PauliKey, float],
    grad_shots: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    p = theta.size
    h_keys = tuple(hamiltonian)
    bank = engine.bank(seed + 1)
    rng = np.random.default_rng(seed + 2)
    gradient = np.zeros(p, dtype=float)
    for j in range(p):
        plus = theta.copy()
        minus = theta.copy()
        plus[j] += np.pi / 2
        minus[j] -= np.pi / 2
        plus_means = engine.moments(plus, h_keys, bank)
        minus_means = engine.moments(minus, h_keys, bank)
        plus_energy = sample_energy(plus_means, hamiltonian, grad_shots, engine.n, rng)
        minus_energy = sample_energy(minus_means, hamiltonian, grad_shots, engine.n, rng)
        gradient[j] = 0.5 * (plus_energy - minus_energy)
    return gradient, int(2 * p * grad_shots)


def block_metric_and_gradient(
    theta: np.ndarray,
    engine: MomentEngine,
    hamiltonian: dict[PauliKey, float],
    depth: int,
    radius: int,
    k: int,
    shots_A: int,
    shots_B: int,
    grad_shots: int,
    gamma: float,
    seed: int,
) -> tuple[np.ndarray, list[dict], int, dict]:
    specs = ref.block_specs(engine.n, depth, k, radius)
    h_keys = tuple(hamiltonian)
    bank = engine.bank(seed + 10)
    rng = np.random.default_rng(seed + 20)
    gradient = np.zeros(theta.size, dtype=float)
    blocks = []

    for spec in specs:
        basis = list(spec["basis"])
        local_keys = tuple(key for key in ref.product_keys(basis) if key != (0, 0))
        all_keys = tuple(dict.fromkeys((*local_keys, *h_keys)))
        population = engine.moments(theta, all_keys, bank)
        A = sampled_window_A(population, basis, engine.n, spec["window"], shots_A, rng)
        B = np.zeros((len(spec["rows"]), len(basis)), dtype=float)
        for row_index, parameter in enumerate(spec["rows"]):
            plus = theta.copy()
            minus = theta.copy()
            plus[parameter] += np.pi / 2
            minus[parameter] -= np.pi / 2
            plus_population = engine.moments(plus, all_keys, bank)
            minus_population = engine.moments(minus, all_keys, bank)
            plus_local = sampled_window_means(
                plus_population, basis, engine.n, spec["window"], shots_B, rng
            )
            minus_local = sampled_window_means(
                minus_population, basis, engine.n, spec["window"], shots_B, rng
            )
            B[row_index] = 0.5 * np.asarray(
                [plus_local[key] - minus_local[key] for key in basis], dtype=float
            )
            plus_energy = sample_energy(plus_population, hamiltonian, grad_shots, engine.n, rng)
            minus_energy = sample_energy(minus_population, hamiltonian, grad_shots, engine.n, rng)
            gradient[parameter] = 0.5 * (plus_energy - minus_energy)
        blocks.append({"rows": list(spec["rows"]), "F": ref.metric_from_AB(A, B, gamma)})

    shared_A = ref.shared_A_schedule(
        engine.n, [list(spec["window"]) for spec in specs], shots_A
    )
    A_shots = int(sum(shots for _recipe, shots in shared_A))
    target = int(math.ceil(grad_shots / 3))
    response_shots = 0
    for spec in specs:
        schedule = ref.window_schedule(
            engine.n,
            list(spec["window"]),
            shots_B,
            H=hamiltonian,
            min_h_coverage=target,
        )
        response_shots += 2 * len(spec["rows"]) * sum(shots for _recipe, shots in schedule)
    total = int(A_shots + response_shots)
    return gradient, blocks, total, {
        "metric_shots": total,
        "A_shots": A_shots,
        "joint_grad_B_shots": int(response_shots),
        "noise_trajectories": engine.trajectories,
        "emulator": "trajectory_moments_local_product_sampling",
    }


def wa_metric_from_independent_shadows(
    theta: np.ndarray,
    engine: MomentEngine,
    hamiltonian: dict[PauliKey, float],
    snapshots: int,
    seed: int,
) -> tuple[np.ndarray, int, dict]:

    n = engine.n
    p = theta.size
    edges = [list(range(q, q + 2)) for q in range(n - 1)]
    bases = [ref.local_basis(edge, 2) for edge in edges]
    union_keys = tuple(dict.fromkeys(key for basis in bases for key in basis))
    responses_a = [np.zeros((p, len(basis)), dtype=float) for basis in bases]
    responses_b = [np.zeros((p, len(basis)), dtype=float) for basis in bases]
    bank = engine.bank(seed + 30)
    rng_a = np.random.default_rng(seed + 40)
    rng_b = np.random.default_rng(seed + 41)

    for parameter in range(p):
        plus = theta.copy()
        minus = theta.copy()
        plus[parameter] += np.pi / 2
        minus[parameter] -= np.pi / 2
        plus_population = engine.moments(plus, union_keys, bank)
        minus_population = engine.moments(minus, union_keys, bank)
        plus_a = {}
        minus_a = {}
        plus_b = {}
        minus_b = {}
        for key in union_keys:
            weight = ref.pauli_weight(key)
            plus_a[key] = shadow_mean(plus_population[key], weight, snapshots, rng_a)
            minus_a[key] = shadow_mean(minus_population[key], weight, snapshots, rng_a)
            plus_b[key] = shadow_mean(plus_population[key], weight, snapshots, rng_b)
            minus_b[key] = shadow_mean(minus_population[key], weight, snapshots, rng_b)
        for edge_index, basis in enumerate(bases):
            responses_a[edge_index][parameter] = 0.5 * np.asarray(
                [plus_a[key] - minus_a[key] for key in basis], dtype=float
            )
            responses_b[edge_index][parameter] = 0.5 * np.asarray(
                [plus_b[key] - minus_b[key] for key in basis], dtype=float
            )

    metric = np.zeros((p, p), dtype=float)
    for response_a, response_b in zip(responses_a, responses_b):
        metric += 0.25 * (
            response_a @ response_b.T + response_b @ response_a.T
        )
    metric /= float(len(edges))
    metric = 0.5 * (metric + metric.T)
    # Two shifts and two independent shadow replicas per parameter.
    shots = int(4 * p * snapshots)
    return metric, shots, {
        "metric_shots": shots,
        "wa_shadow_snapshots_per_replica": int(snapshots),
        "wa_independent_shadow_replicas": 2,
        "wa_gradient_reused": False,
        "noise_trajectories": engine.trajectories,
        "emulator": "trajectory_moments_independent_shadow_overlaps",
    }


def sampled_energy_at_theta(
    theta: np.ndarray,
    engine: MomentEngine,
    hamiltonian: dict[PauliKey, float],
    shots: int,
    seed: int,
) -> float:
    population = engine.moments(theta, tuple(hamiltonian), engine.bank(seed + 50))
    return sample_energy(population, hamiltonian, shots, engine.n, np.random.default_rng(seed + 60))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("sgd", "adam", "block_sld", "wa_qng_shadow"), required=True)
    parser.add_argument("--n-wires", type=int, default=16)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lmin", type=float, default=0.0005)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--mu", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--refresh", type=int, default=10)
    parser.add_argument("--grad-shots", type=int, default=128)
    parser.add_argument("--energy-shots", type=int, default=256)
    parser.add_argument("--shots-A", type=int, default=32)
    parser.add_argument("--shots-B", type=int, default=16)
    parser.add_argument("--wa-snapshots", type=int, default=128)
    parser.add_argument("--noise-trajectories", type=int, default=4)
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(args.n_wires)
    depth = int(args.depth)
    p = 2 * n * depth
    hamiltonian = ref.base.make_paulisum("heisenberg", n)
    engine = MomentEngine(n, depth, args.lmin, args.noise_trajectories)
    checkpoint_path = out_dir / "checkpoint.pkl"

    def save_checkpoint(last_step: int) -> None:
        checkpoint = {
            "last_step": int(last_step),
            "theta": theta,
            "cached_metric": cached_metric,
            "adam_m": adam_m,
            "adam_v": adam_v,
            "cumulative_shots": int(cumulative_shots),
            "records": records,
            "elapsed_sec": float(time.time() - started),
            "args": vars(args),
        }
        temporary = checkpoint_path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(checkpoint, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(checkpoint_path)

    if args.resume and checkpoint_path.exists():
        with checkpoint_path.open("rb") as handle:
            checkpoint = pickle.load(handle)
        previous_args = checkpoint.get("args", {})
        compatibility_keys = (
            "method", "n_wires", "depth", "seed", "lmin", "lr", "mu",
            "gamma", "radius", "k", "refresh", "grad_shots",
            "energy_shots", "shots_A", "shots_B", "wa_snapshots",
            "noise_trajectories", "theta_scale",
        )
        mismatches = [
            key for key in compatibility_keys
            if previous_args.get(key) != getattr(args, key)
        ]
        if mismatches:
            raise ValueError(
                "Cannot resume with changed arguments: " + ", ".join(mismatches)
            )
        theta = np.asarray(checkpoint["theta"], dtype=float)
        cached_metric = checkpoint["cached_metric"]
        adam_m = np.asarray(checkpoint["adam_m"], dtype=float)
        adam_v = np.asarray(checkpoint["adam_v"], dtype=float)
        cumulative_shots = int(checkpoint["cumulative_shots"])
        records = list(checkpoint["records"])
        first_step = int(checkpoint["last_step"]) + 1
        started = time.time() - float(checkpoint.get("elapsed_sec", 0.0))
        print(f"[resume] continuing at step {first_step}", flush=True)
    else:
        theta = np.random.default_rng(args.seed).uniform(
            -args.theta_scale, args.theta_scale, size=p
        )
        cached_metric = None
        adam_m = np.zeros(p, dtype=float)
        adam_v = np.zeros(p, dtype=float)
        cumulative_shots = 0
        records = []
        started = time.time()
        initial_energy = sampled_energy_at_theta(
            theta, engine, hamiltonian, args.energy_shots, 1_000_000 + args.seed
        )
        cumulative_shots += int(args.energy_shots)
        records.append({
            "step": 0,
            "method": args.method,
            "energy": initial_energy,
            "cumulative_executed_shots": cumulative_shots,
            "elapsed_sec": time.time() - started,
        })
        first_step = 1
        save_checkpoint(0)

    for step in range(first_step, args.steps + 1):
        metric_stats = {}
        refresh = args.method in {"block_sld", "wa_qng_shadow"} and ((step - 1) % args.refresh == 0)
        seed = args.seed * 10_000_000 + step * 10_000
        if args.method == "block_sld" and refresh:
            gradient, cached_metric, update_shots, metric_stats = block_metric_and_gradient(
                theta,
                engine,
                hamiltonian,
                depth,
                args.radius,
                args.k,
                args.shots_A,
                args.shots_B,
                args.grad_shots,
                args.gamma,
                seed,
            )
        elif args.method == "wa_qng_shadow" and refresh:
            gradient, gradient_shots = shifted_energy_gradient(
                theta, engine, hamiltonian, args.grad_shots, seed
            )
            cached_metric, metric_shots, metric_stats = wa_metric_from_independent_shadows(
                theta, engine, hamiltonian, args.wa_snapshots, seed
            )
            update_shots = int(gradient_shots + metric_shots)
            metric_stats["gradient_shots"] = int(gradient_shots)
        else:
            gradient, update_shots = shifted_energy_gradient(
                theta, engine, hamiltonian, args.grad_shots, seed
            )

        if args.method == "sgd":
            direction = gradient
        elif args.method == "adam":
            adam_m = 0.9 * adam_m + 0.1 * gradient
            adam_v = 0.999 * adam_v + 0.001 * gradient**2
            mhat = adam_m / (1.0 - 0.9**step)
            vhat = adam_v / (1.0 - 0.999**step)
            direction = mhat / (np.sqrt(vhat) + 1e-8)
        elif args.method == "block_sld":
            direction = ref.solve_block_metrics(cached_metric, gradient, args.mu)
        else:
            direction = ref.psd_solve(cached_metric, gradient, args.mu)

        theta = theta - args.lr * direction
        cumulative_shots += int(update_shots)
        energy = sampled_energy_at_theta(
            theta, engine, hamiltonian, args.energy_shots, seed + 5000
        )
        cumulative_shots += int(args.energy_shots)
        record = {
            "step": step,
            "method": args.method,
            "energy": energy,
            "cumulative_executed_shots": cumulative_shots,
            "grad_norm": float(np.linalg.norm(gradient)),
            "update_norm": float(np.linalg.norm(direction)),
            "metric_refresh": bool(refresh),
            "elapsed_sec": time.time() - started,
        }
        record.update(metric_stats)
        records.append(record)
        payload = {"args": vars(args), "records": records}
        (out_dir / "progress.json").write_text(json.dumps(payload, indent=2) + "\n")
        save_checkpoint(step)
        print(
            f"{args.method} step={step}/{args.steps} E={energy:.6f} "
            f"shots={cumulative_shots} elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    payload = {"args": vars(args), "records": records}
    (out_dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n")
    fields = sorted({key for row in records for key in row})
    with (out_dir / "trajectory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
