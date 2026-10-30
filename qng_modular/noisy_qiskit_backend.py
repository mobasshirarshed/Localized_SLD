"""Qiskit Aer backend for gate-local noisy measurements."""

import hashlib
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, pauli_error

from .bitmask import PauliKey, PauliSum, entangler_layer_pairs, key_to_word_on_wire
from .noise import PauliLindbladModel, pauli_error_probability, pauli_key_to_operators_and_wires


def _derive_seed(base_seed: int, *tags: int) -> int:
    """Derive a reproducible simulator seed from a base seed and integer tags."""
    key = f"{base_seed}:{':'.join(str(t) for t in tags)}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16) % (2**31 - 1)

QiskitChannel = Tuple[Any, List[int]]  # (instruction, qubits)
_CHANNEL_CACHE: Dict[Tuple[int, Tuple[Tuple[PauliKey, float], ...], Optional[Tuple[int, ...]]], Tuple[QiskitChannel, ...]] = {}
_QUANTUM_ERROR_CACHE: Dict[Tuple[int, Tuple[Tuple[PauliKey, float], ...], Tuple[int, ...]], Any] = {}
_AER_NOISE_MODEL_CACHE: Dict[
    Tuple[int, Tuple[Tuple[PauliKey, float], ...], Tuple[str, ...], str],
    NoiseModel,
] = {}
_PARAMETERIZED_MEASUREMENT_CIRCUIT_CACHE: Dict[Tuple[Any, ...], Tuple[QuantumCircuit, Tuple[Any, ...]]] = {}


def _model_cache_key(
    model: PauliLindbladModel,
    active_qubits: Optional[Tuple[int, ...]],
) -> Tuple[int, Tuple[Tuple[PauliKey, float], ...], Optional[Tuple[int, ...]]]:
    active_key = None if active_qubits is None else tuple(sorted(int(q) for q in active_qubits))
    rates_key = tuple(sorted((key, float(rate)) for key, rate in model.rates.items()))
    return model.n_wires, rates_key, active_key


def _rates_cache_key(model: Optional[PauliLindbladModel]) -> Optional[Tuple[int, Tuple[Tuple[PauliKey, float], ...]]]:
    if model is None:
        return None
    return model.n_wires, tuple(sorted((key, float(rate)) for key, rate in model.rates.items()))


def _active_mask(active_qubits: Optional[Tuple[int, ...]]) -> Optional[int]:
    if active_qubits is None:
        return None
    mask = 0
    for q in active_qubits:
        mask |= 1 << int(q)
    return mask


def pauli_lindblad_to_qiskit_channels(
    model: PauliLindbladModel,
    active_qubits: Optional[Tuple[int, ...]] = None,
) -> List[QiskitChannel]:
    """Build (instruction, qubits) pairs implementing one full noise layer.

    Only generators sharing IDENTICAL single-qubit support (the weight-one
    floor case: a qubit's own X/Y/Z generators) are composed into one
    instruction -- safe because same-support Pauli channels commute as
    superoperators (verified by this module's dense-Kraus test). Any
    generator with weight>=2, or without an exact-matching composition
    partner, keeps its own separate instruction on its exact support.
    """
    cache_key = _model_cache_key(model, active_qubits)
    cached = _CHANNEL_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    by_support: Dict[frozenset, List[Tuple[PauliKey, float]]] = defaultdict(list)
    mask = _active_mask(active_qubits)
    for key, rate in model.rates.items():
        if mask is not None and ((key[0] | key[1]) & ~mask):
            continue
        _, wires = pauli_key_to_operators_and_wires(key, model.n_wires)
        by_support[frozenset(wires)].append((key, rate))

    channels: List[QiskitChannel] = []
    for support, entries in by_support.items():
        wires = sorted(support)
        if len(wires) == 1 and len(entries) > 1:
            err = None
            for key, rate in entries:
                word, _ = pauli_key_to_operators_and_wires(key, model.n_wires)
                p = pauli_error_probability(rate)
                this_err = pauli_error([(word, p), ("I", 1.0 - p)])
                err = this_err if err is None else err.compose(this_err)
            channels.append((err.to_instruction(), wires))
        else:
            for key, rate in entries:
                word, w = pauli_key_to_operators_and_wires(key, model.n_wires)
                p = pauli_error_probability(rate)
                err = pauli_error([(word, p), ("I" * len(word), 1.0 - p)])
                channels.append((err.to_instruction(), w))
    _CHANNEL_CACHE[cache_key] = tuple(channels)
    return channels


def _pauli_word_on_active_qubits(
    key: PauliKey,
    n_wires: int,
    active_qubits: Tuple[int, ...],
) -> str:
    return "".join(key_to_word_on_wire(key, q) for q in active_qubits)


def _mul_pauli_letters_ignore_phase(a: str, b: str) -> str:
    if a == "I":
        return b
    if b == "I":
        return a
    if a == b:
        return "I"
    return ({"X", "Y", "Z"} - {a, b}).pop()


def _mul_pauli_words_ignore_phase(a: str, b: str) -> str:
    return "".join(_mul_pauli_letters_ignore_phase(x, y) for x, y in zip(a, b))


def pauli_lindblad_to_quantum_error(
    model: PauliLindbladModel,
    active_qubits: Tuple[int, ...],
) -> Optional[Any]:
    """Return one Qiskit QuantumError for a gate-local Pauli--Lindblad layer.

    The returned error has arity ``len(active_qubits)`` and composes every
    Pauli generator whose support is contained in the active gate support.
    Weight-one terms are padded with identities when attached after a two-qubit
    gate, so the native Aer noise model implements the same gate-local channel
    as the explicit instruction path without inserting those instructions into
    every circuit.
    """
    active_qubits = tuple(sorted(int(q) for q in active_qubits))
    cache_key = _model_cache_key(model, active_qubits)
    cached = _QUANTUM_ERROR_CACHE.get(cache_key)
    if cached is not None:
        return cached

    active_mask = _active_mask(active_qubits)
    identity = "I" * len(active_qubits)
    distribution: Dict[str, float] = {identity: 1.0}
    for key, rate in sorted(model.rates.items()):
        if active_mask is not None and ((key[0] | key[1]) & ~active_mask):
            continue
        p = pauli_error_probability(float(rate))
        if p <= 0.0:
            continue
        word = _pauli_word_on_active_qubits(key, model.n_wires, active_qubits)
        updated: Dict[str, float] = {}
        for existing_word, existing_prob in distribution.items():
            updated[existing_word] = updated.get(existing_word, 0.0) + existing_prob * (1.0 - p)
            product_word = _mul_pauli_words_ignore_phase(existing_word, word)
            updated[product_word] = updated.get(product_word, 0.0) + existing_prob * p
        distribution = updated

    if len(distribution) == 1 and identity in distribution:
        return None

    branches = [(word, prob) for word, prob in distribution.items() if prob > 0.0]
    err = pauli_error(branches)
    _QUANTUM_ERROR_CACHE[cache_key] = err
    return err


def _quantum_error_branch_count(err: Any) -> int:
    """Testing/debug helper: number of Pauli branches in a compact QuantumError."""
    if err is None:
        return 0
    return len(err.to_dict().get("instructions", []))


def gate_local_pauli_lindblad_noise_model_qiskit(
    model: PauliLindbladModel,
    *,
    n_wires: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
) -> NoiseModel:
    """Build an Aer native NoiseModel for gate-local Pauli--Lindblad noise.

    This is intentionally limited to ``noise_scope='gate_local'``. Aer native
    noise attaches errors to the qubits of a named instruction, which matches
    the hardware-like gate-local interpretation. The literal global model
    "apply every register-wide generator after every gate" still uses the
    explicit-instruction reference path.
    """
    if model.n_wires != int(n_wires):
        raise ValueError("model.n_wires must match n_wires.")
    entangler = entangler.lower()
    rot_names = tuple(sorted({rot.lower() for rot in rotation_pattern}))
    if any(rot not in ("x", "y", "z") for rot in rot_names):
        raise ValueError("rotation_pattern must use X/Y/Z only.")

    cache_key = (
        model.n_wires,
        tuple(sorted((key, float(rate)) for key, rate in model.rates.items())),
        rot_names,
        entangler,
    )
    cached = _AER_NOISE_MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    native = NoiseModel()
    one_qubit_gates = tuple(f"r{rot}" for rot in rot_names)
    for q in range(n_wires):
        err = pauli_lindblad_to_quantum_error(model, (q,))
        if err is not None and one_qubit_gates:
            native.add_quantum_error(err, list(one_qubit_gates), [q])

    # Union the pairs used by both brickwork parities (also covers chain and
    # all_to_all, which are layer-invariant) so every CX pair the circuit can
    # actually emit gets its gate-local error attached -- entangler_layer_pairs
    # itself raises on an unknown entangler.
    pairs = set(entangler_layer_pairs(n_wires, 0, entangler)) | set(entangler_layer_pairs(n_wires, 1, entangler))
    for q, r in sorted(pairs):
        err = pauli_lindblad_to_quantum_error(model, (q, r))
        if err is not None:
            native.add_quantum_error(err, ["cx"], [q, r])

    _AER_NOISE_MODEL_CACHE[cache_key] = native
    return native


def build_hea_circuit_qiskit(
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    channels: List[QiskitChannel],
    noise_model: Optional[PauliLindbladModel] = None,
    noise_scope: str = "global",
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    insert_noise: bool = True,
) -> QuantumCircuit:
    """Construct the noisy hardware-efficient ansatz."""
    rot_count = len(rotation_pattern)
    assert theta.size == depth * n_wires * rot_count
    noise_scope = noise_scope.lower()
    if noise_scope not in ("global", "gate_local"):
        raise ValueError("noise_scope must be 'global' or 'gate_local'.")
    if noise_scope == "gate_local" and noise_model is None:
        raise ValueError("noise_model is required when noise_scope='gate_local'.")
    qc = QuantumCircuit(n_wires, n_wires)

    def insert_noise_layer(active_qubits: Tuple[int, ...]) -> None:
        if not insert_noise:
            return
        layer_channels = (
            channels
            if noise_scope == "global"
            else pauli_lindblad_to_qiskit_channels(noise_model, active_qubits=active_qubits)
        )
        for instr, wires in layer_channels:
            qc.append(instr, wires)

    t = 0
    for layer in range(depth):
        for q in range(n_wires):
            for rot in rotation_pattern:
                if rot == "X":
                    qc.rx(float(theta[t]), q)
                elif rot == "Y":
                    qc.ry(float(theta[t]), q)
                elif rot == "Z":
                    qc.rz(float(theta[t]), q)
                else:
                    raise ValueError("rotation_pattern must use X/Y/Z only.")
                insert_noise_layer((q,))
                t += 1

        for c, r in entangler_layer_pairs(n_wires, layer, entangler):
            qc.cx(c, r)
            insert_noise_layer((c, r))

    return qc


def _parameterized_measurement_cache_key(
    *,
    model: Optional[PauliLindbladModel],
    n_wires: int,
    depth: int,
    noise_scope: str,
    entangler: str,
    rotation_pattern: Tuple[str, ...],
    insert_noise: bool,
    measurement_recipe: Optional[Tuple[int, ...]],
) -> Tuple[Any, ...]:
    return (
        int(n_wires),
        int(depth),
        str(noise_scope).lower(),
        str(entangler).lower(),
        tuple(rotation_pattern),
        bool(insert_noise),
        tuple(measurement_recipe) if measurement_recipe is not None else None,
        _rates_cache_key(model) if insert_noise else None,
    )


def get_parameterized_hea_measurement_circuit_qiskit(
    *,
    model: Optional[PauliLindbladModel],
    n_wires: int,
    depth: int,
    noise_scope: str = "global",
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    insert_noise: bool = True,
    measurement_recipe: Optional[Tuple[int, ...]] = None,
) -> Tuple[QuantumCircuit, Tuple[Any, ...]]:
    """Return a cached parameterized HEA circuit skeleton and parameters.

    This is the circuit-construction fast path for repeated energy/gradient
    evaluations. It preserves the same gate/noise interleaving as
    ``build_hea_circuit_qiskit`` but stores Qiskit ``Parameter`` objects in the
    rotation angles. Callers bind numeric theta values with
    ``bind_hea_measurement_circuit_qiskit``.
    """
    rot_count = len(rotation_pattern)
    noise_scope = noise_scope.lower()
    entangler = entangler.lower()
    if noise_scope not in ("global", "gate_local"):
        raise ValueError("noise_scope must be 'global' or 'gate_local'.")
    if noise_scope == "gate_local" and model is None:
        raise ValueError("noise_model is required when noise_scope='gate_local'.")
    if any(rot not in ("X", "Y", "Z") for rot in rotation_pattern):
        raise ValueError("rotation_pattern must use X/Y/Z only.")
    if measurement_recipe is not None and len(measurement_recipe) != int(n_wires):
        raise ValueError("measurement_recipe length must equal n_wires.")

    cache_key = _parameterized_measurement_cache_key(
        model=model,
        n_wires=n_wires,
        depth=depth,
        noise_scope=noise_scope,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
        insert_noise=insert_noise,
        measurement_recipe=measurement_recipe,
    )
    cached = _PARAMETERIZED_MEASUREMENT_CIRCUIT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    params = tuple(ParameterVector("theta", length=depth * n_wires * rot_count))
    qc = QuantumCircuit(n_wires, n_wires)
    global_channels = pauli_lindblad_to_qiskit_channels(model) if (insert_noise and noise_scope == "global" and model is not None) else []

    def insert_noise_layer(active_qubits: Tuple[int, ...]) -> None:
        if not insert_noise:
            return
        layer_channels = (
            global_channels
            if noise_scope == "global"
            else pauli_lindblad_to_qiskit_channels(model, active_qubits=active_qubits)
        )
        for instr, wires in layer_channels:
            qc.append(instr, wires)

    t = 0
    for layer in range(depth):
        for q in range(n_wires):
            for rot in rotation_pattern:
                if rot == "X":
                    qc.rx(params[t], q)
                elif rot == "Y":
                    qc.ry(params[t], q)
                elif rot == "Z":
                    qc.rz(params[t], q)
                else:
                    raise ValueError("rotation_pattern must use X/Y/Z only.")
                insert_noise_layer((q,))
                t += 1

        for c, r in entangler_layer_pairs(n_wires, layer, entangler):
            qc.cx(c, r)
            insert_noise_layer((c, r))

    if measurement_recipe is not None:
        _apply_basis_change_qiskit(qc, np.array(measurement_recipe, dtype=np.int8), n_wires)
    qc.measure(range(n_wires), range(n_wires))

    out = (qc, params)
    _PARAMETERIZED_MEASUREMENT_CIRCUIT_CACHE[cache_key] = out
    return out


def bind_hea_measurement_circuit_qiskit(
    theta: np.ndarray,
    *,
    model: Optional[PauliLindbladModel],
    n_wires: int,
    depth: int,
    noise_scope: str = "global",
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    insert_noise: bool = True,
    measurement_recipe: Optional[Tuple[int, ...]] = None,
) -> QuantumCircuit:
    """Bind numeric theta values into a cached parameterized measurement circuit."""
    theta = np.asarray(theta, dtype=float)
    expected = int(depth) * int(n_wires) * len(rotation_pattern)
    if theta.size != expected:
        raise ValueError(f"theta has size {theta.size}, expected {expected}.")
    qc, params = get_parameterized_hea_measurement_circuit_qiskit(
        model=model,
        n_wires=n_wires,
        depth=depth,
        noise_scope=noise_scope,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
        insert_noise=insert_noise,
        measurement_recipe=measurement_recipe,
    )
    return qc.assign_parameters({param: float(theta[i]) for i, param in enumerate(params)}, inplace=False)


def make_statevector_simulator(seed: int, noise_model: Optional[NoiseModel] = None) -> AerSimulator:
    """Return an Aer statevector simulator with a fixed seed."""
    return AerSimulator(method="statevector", seed_simulator=int(seed), noise_model=noise_model)


def assert_ran_statevector(result) -> None:
    """Reject silent fallback to a different Aer method."""
    for idx, exp_result in enumerate(result.results):
        metadata = exp_result.metadata
        method = metadata.get("method")
        if method != "statevector":
            raise RuntimeError(
                f"Aer did not run in statevector mode for circuit {idx} "
                f"(used '{method}' instead)."
            )


def _apply_basis_change_qiskit(qc: QuantumCircuit, recipes_row: np.ndarray, n_wires: int) -> None:
    """Apply the X/Y/Z product-measurement recipe encoded by 0/1/2."""
    for q in range(n_wires):
        b = int(recipes_row[q])
        if b == 0:
            qc.h(q)
        elif b == 1:
            qc.sdg(q)
            qc.h(q)


def _bits_from_memory(mem: List[str], n_wires: int) -> np.ndarray:
    """Convert Qiskit's little-endian strings to a shots-by-qubits array."""
    out = np.empty((len(mem), n_wires), dtype=np.int8)
    for i, bitstr in enumerate(mem):
        for q in range(n_wires):
            out[i, q] = int(bitstr[-1 - q])
    return out


def collect_shadows_noisy_qiskit(
    theta: np.ndarray,
    model: PauliLindbladModel,
    n_wires: int,
    depth: int,
    Nshots: int,
    seed: int = 0,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    noise_scope: str = "global",
    max_recipe_groups: Optional[int] = None,
    noise_injection: str = "explicit",
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect noisy product-Pauli snapshots, batching identical recipes."""
    noise_injection = noise_injection.lower()
    if noise_injection not in ("explicit", "aer_native"):
        raise ValueError("noise_injection must be 'explicit' or 'aer_native'.")
    if noise_injection == "aer_native" and noise_scope != "gate_local":
        raise ValueError("noise_injection='aer_native' currently supports only noise_scope='gate_local'.")

    rng = np.random.default_rng(seed)
    Nshots = int(Nshots)
    if max_recipe_groups is not None and max_recipe_groups > 0 and max_recipe_groups < Nshots:
        n_groups = int(max_recipe_groups)
        recipe_rows = rng.integers(0, 3, size=(n_groups, n_wires), dtype=np.int8)
        group_counts = _split_shots(Nshots, n_groups)
        groups: Dict[Tuple[int, ...], int] = defaultdict(int)
        for i in range(n_groups):
            if group_counts[i] > 0:
                groups[tuple(recipe_rows[i].tolist())] += int(group_counts[i])
    else:
        recipes = rng.integers(0, 3, size=(Nshots, n_wires), dtype=np.int8)
        groups: Dict[Tuple[int, ...], int] = defaultdict(int)
        for r in recipes:
            groups[tuple(r.tolist())] += 1

    channels = pauli_lindblad_to_qiskit_channels(model) if noise_injection == "explicit" else []
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model,
            n_wires=n_wires,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        if noise_injection == "aer_native"
        else None
    )

    circuits_by_count: Dict[int, List[QuantumCircuit]] = defaultdict(list)
    recipes_by_count: Dict[int, List[np.ndarray]] = defaultdict(list)
    for recipe_tuple, count in groups.items():
        recipe_row = np.array(recipe_tuple, dtype=np.int8)
        qc = build_hea_circuit_qiskit(
            theta,
            n_wires,
            depth,
            channels,
            noise_model=model,
            noise_scope=noise_scope,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            insert_noise=(noise_injection == "explicit"),
        )
        _apply_basis_change_qiskit(qc, recipe_row, n_wires)
        qc.measure(range(n_wires), range(n_wires))
        circuits_by_count[int(count)].append(qc)
        recipes_by_count[int(count)].append(recipe_row)

    bits_list = []
    recipes_list = []
    for batch_idx, (count, circuits) in enumerate(circuits_by_count.items()):
        sim = make_statevector_simulator(seed=_derive_seed(seed, batch_idx), noise_model=native_noise)
        result = sim.run(circuits, shots=int(count), memory=True).result()
        assert_ran_statevector(result)
        for circuit_idx, recipe_row in enumerate(recipes_by_count[count]):
            mem = result.get_memory(circuit_idx)
            bits_list.append(_bits_from_memory(mem, n_wires))
            recipes_list.append(np.tile(recipe_row, (int(count), 1)))

    bits = np.vstack(bits_list)
    recipes_out = np.vstack(recipes_list)
    perm = rng.permutation(bits.shape[0])
    return bits[perm].astype(np.int8), recipes_out[perm].astype(np.int8)


# Noisy energy and parameter-shift gradients


def _term_recipe(key: PauliKey, n_wires: int) -> Tuple[int, ...]:
    """Measurement recipe (0=X,1=Y,2=Z/I) a single Hamiltonian term needs.

    This helper is intentionally term-local: identity positions are filled with
    the default Z basis.  Hamiltonian estimation should not group by exact
    values of this tuple, because identities are compatible with any local
    basis.  Use ``_group_hamiltonian_terms`` for QWC-compatible grouping.
    """
    recipe = []
    for q in range(n_wires):
        word = key_to_word_on_wire(key, q)
        if word == "X":
            recipe.append(0)
        elif word == "Y":
            recipe.append(1)
        else:  # "I" or "Z"
            recipe.append(2)
    return tuple(recipe)


def _word_to_recipe_value(word: str) -> Optional[int]:
    if word == "X":
        return 0
    if word == "Y":
        return 1
    if word == "Z":
        return 2
    if word == "I":
        return None
    raise ValueError(f"Unsupported Pauli letter {word!r}.")


def _qwc_compatible_and_merge(recipe: List[int], key: PauliKey, n_wires: int) -> Optional[List[int]]:
    """Return the merged QWC recipe if ``key`` fits, else ``None``.

    ``recipe`` uses -1 for qubits that are still unconstrained by the current
    group.  A Pauli term is qubit-wise commuting with the group exactly when,
    on every qubit, either the term is identity, the group is unconstrained, or
    the non-identity letters match.
    """
    merged = list(recipe)
    for q in range(n_wires):
        required = _word_to_recipe_value(key_to_word_on_wire(key, q))
        if required is None:
            continue
        if merged[q] == -1:
            merged[q] = required
        elif merged[q] != required:
            return None
    return merged


def _group_hamiltonian_terms(H_paulisum: PauliSum, n_wires: int) -> Dict[Tuple[int, ...], List[Tuple[PauliKey, float]]]:
    """Greedily group Hamiltonian terms into qubit-wise commuting recipes.

    The old exact-recipe grouping treated identity locations as fixed Z-basis
    measurements.  For a Heisenberg chain this incorrectly split all ``XX``
    bonds into separate groups, even though they can be measured in one all-X
    setting.  Here identities are wildcards: a term can join a group whenever
    every overlapping non-identity letter agrees.  Unconstrained qubits are
    filled with Z in the final recipe to preserve the existing 0/1/2 convention.
    """
    open_groups: List[Tuple[List[int], List[Tuple[PauliKey, float]]]] = []
    for key, coeff in H_paulisum.items():
        placed = False
        for idx, (recipe, terms) in enumerate(open_groups):
            merged = _qwc_compatible_and_merge(recipe, key, n_wires)
            if merged is not None:
                open_groups[idx] = (merged, terms + [(key, coeff)])
                placed = True
                break
        if not placed:
            merged = _qwc_compatible_and_merge([-1] * n_wires, key, n_wires)
            assert merged is not None
            open_groups.append((merged, [(key, coeff)]))

    groups: Dict[Tuple[int, ...], List[Tuple[PauliKey, float]]] = {}
    for recipe, terms in open_groups:
        final_recipe = tuple(2 if basis == -1 else basis for basis in recipe)
        if final_recipe in groups:
            groups[final_recipe].extend(terms)
        else:
            groups[final_recipe] = list(terms)
    return groups


def _term_eigenvalue_products(key: PauliKey, bits_batch: np.ndarray, n_wires: int) -> np.ndarray:
    """Return the measured eigenvalue of one Pauli term for every shot."""
    prod = np.ones(bits_batch.shape[0], dtype=float)
    for q in range(n_wires):
        if key_to_word_on_wire(key, q) != "I":
            prod *= 1.0 - 2.0 * bits_batch[:, q].astype(float)
    return prod


def _split_shots(total: int, n_groups: int) -> List[int]:
    """Split a total shot budget as evenly as possible across groups."""
    base = total // n_groups
    remainder = total - base * n_groups
    return [base + (1 if i < remainder else 0) for i in range(n_groups)]


def noisy_energy_qiskit(
    theta: np.ndarray,
    model: PauliLindbladModel,
    n_wires: int,
    depth: int,
    H_paulisum: PauliSum,
    Nshots: int,
    seed: int = 0,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    noise_scope: str = "global",
    noise_injection: str = "explicit",
) -> Tuple[float, int]:
    """Noisy energy estimate via real per-shot measurement (no exact-
    expectation shortcut). `Nshots` is the TOTAL shot budget, split across
    the Hamiltonian's measurement groups (see _split_shots) -- the returned
    shot_count always equals the actual total shots spent."""
    noise_injection = noise_injection.lower()
    if noise_injection not in ("explicit", "aer_native"):
        raise ValueError("noise_injection must be 'explicit' or 'aer_native'.")
    if noise_injection == "aer_native" and noise_scope != "gate_local":
        raise ValueError("noise_injection='aer_native' currently supports only noise_scope='gate_local'.")

    groups = _group_hamiltonian_terms(H_paulisum, n_wires)
    group_shots = _split_shots(int(Nshots), len(groups))
    channels = pauli_lindblad_to_qiskit_channels(model) if noise_injection == "explicit" else []
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model,
            n_wires=n_wires,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        if noise_injection == "aer_native"
        else None
    )

    energy = 0.0
    total_shots = 0
    for gi, ((recipe, terms), n_shots_group) in enumerate(zip(groups.items(), group_shots)):
        if n_shots_group <= 0:
            continue
        qc = build_hea_circuit_qiskit(
            theta,
            n_wires,
            depth,
            channels,
            noise_model=model,
            noise_scope=noise_scope,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            insert_noise=(noise_injection == "explicit"),
        )
        _apply_basis_change_qiskit(qc, np.array(recipe, dtype=np.int8), n_wires)
        qc.measure(range(n_wires), range(n_wires))

        sim = make_statevector_simulator(seed=_derive_seed(seed, gi), noise_model=native_noise)
        result = sim.run(qc, shots=n_shots_group, memory=True).result()
        assert_ran_statevector(result)
        bits_batch = _bits_from_memory(result.get_memory(), n_wires)

        for key, coeff in terms:
            vals = _term_eigenvalue_products(key, bits_batch, n_wires)
            energy += coeff * float(np.mean(vals))
        total_shots += n_shots_group

    return float(energy), total_shots


def noisy_energy_qiskit_cached(
    theta: np.ndarray,
    model: PauliLindbladModel,
    n_wires: int,
    depth: int,
    H_paulisum: PauliSum,
    Nshots: int,
    seed: int = 0,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    noise_scope: str = "global",
    noise_injection: str = "explicit",
) -> Tuple[float, int]:
    """Same estimator as ``noisy_energy_qiskit``, but binds theta into cached
    parameterized circuit skeletons instead of rebuilding the HEA circuit for
    every measurement group.

    This is an additive fast path: the public un-cached function remains the
    reference implementation.
    """
    noise_injection = noise_injection.lower()
    if noise_injection not in ("explicit", "aer_native"):
        raise ValueError("noise_injection must be 'explicit' or 'aer_native'.")
    if noise_injection == "aer_native" and noise_scope != "gate_local":
        raise ValueError("noise_injection='aer_native' currently supports only noise_scope='gate_local'.")

    groups = _group_hamiltonian_terms(H_paulisum, n_wires)
    group_shots = _split_shots(int(Nshots), len(groups))
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model,
            n_wires=n_wires,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        if noise_injection == "aer_native"
        else None
    )

    energy = 0.0
    total_shots = 0
    for gi, ((recipe, terms), n_shots_group) in enumerate(zip(groups.items(), group_shots)):
        if n_shots_group <= 0:
            continue
        qc = bind_hea_measurement_circuit_qiskit(
            theta,
            model=model,
            n_wires=n_wires,
            depth=depth,
            noise_scope=noise_scope,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            insert_noise=(noise_injection == "explicit"),
            measurement_recipe=tuple(recipe),
        )
        sim = make_statevector_simulator(seed=_derive_seed(seed, gi), noise_model=native_noise)
        result = sim.run(qc, shots=n_shots_group, memory=True).result()
        assert_ran_statevector(result)
        bits_batch = _bits_from_memory(result.get_memory(), n_wires)

        for key, coeff in terms:
            vals = _term_eigenvalue_products(key, bits_batch, n_wires)
            energy += coeff * float(np.mean(vals))
        total_shots += n_shots_group

    return float(energy), total_shots


def noisy_energy_paramshift_grad_qiskit(
    theta: np.ndarray,
    model: PauliLindbladModel,
    n_wires: int,
    depth: int,
    H_paulisum: PauliSum,
    Nshots_per_eval: int,
    seed: int = 0,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    shift: float = np.pi / 2,
    noise_scope: str = "global",
    noise_injection: str = "explicit",
) -> Tuple[np.ndarray, int]:
    """Standard parameter-shift gradient, with real per-shot measurement
    noise throughout (Nshots_per_eval is the total shot budget for ONE
    shifted evaluation, itself split across measurement groups) --
    shot_count = 2 * p * Nshots_per_eval is exact total-shot accounting.

    Uses the SAME seed_simulator for the theta+shift and theta-shift runs of
    a given parameter as a variance-reduction HEURISTIC (not a proven
    common-random-numbers guarantee -- Aer's RNG stream entangles noise-
    realization draws with measurement-collapse draws, see the plan). This
    module's tests explicitly check whether it helps rather than assuming it
    does.
    """
    noise_injection = noise_injection.lower()
    if noise_injection not in ("explicit", "aer_native"):
        raise ValueError("noise_injection must be 'explicit' or 'aer_native'.")
    if noise_injection == "aer_native" and noise_scope != "gate_local":
        raise ValueError("noise_injection='aer_native' currently supports only noise_scope='gate_local'.")

    if abs(2.0 * np.sin(shift)) <= 1e-12:
        raise ValueError("parameter-shift denominator is numerically zero.")

    theta = np.asarray(theta, dtype=float)
    p = theta.size
    denom = 2.0 * np.sin(shift)
    groups = list(_group_hamiltonian_terms(H_paulisum, n_wires).items())
    group_shots = _split_shots(int(Nshots_per_eval), len(groups))
    channels = pauli_lindblad_to_qiskit_channels(model) if noise_injection == "explicit" else []
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model,
            n_wires=n_wires,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        if noise_injection == "aer_native"
        else None
    )

    circuits_by_count: Dict[int, List[QuantumCircuit]] = defaultdict(list)
    meta_by_count: Dict[int, List[Tuple[int, int, List[Tuple[PauliKey, float]]]]] = defaultdict(list)
    for j in range(p):
        for sign in (+1, -1):
            theta_shifted = theta.copy()
            theta_shifted[j] += sign * shift
            for (recipe, terms), n_shots_group in zip(groups, group_shots):
                if n_shots_group <= 0:
                    continue
                qc = build_hea_circuit_qiskit(
                    theta_shifted,
                    n_wires,
                    depth,
                    channels,
                    noise_model=model,
                    noise_scope=noise_scope,
                    entangler=entangler,
                    rotation_pattern=rotation_pattern,
                    insert_noise=(noise_injection == "explicit"),
                )
                _apply_basis_change_qiskit(qc, np.array(recipe, dtype=np.int8), n_wires)
                qc.measure(range(n_wires), range(n_wires))
                count = int(n_shots_group)
                circuits_by_count[count].append(qc)
                meta_by_count[count].append((j, sign, terms))

    e_plus = np.zeros(p, dtype=float)
    e_minus = np.zeros(p, dtype=float)
    for batch_idx, (count, circuits) in enumerate(circuits_by_count.items()):
        sim = make_statevector_simulator(seed=_derive_seed(seed, batch_idx), noise_model=native_noise)
        result = sim.run(circuits, shots=int(count), memory=True).result()
        assert_ran_statevector(result)
        for circuit_idx, (j, sign, terms) in enumerate(meta_by_count[count]):
            bits_batch = _bits_from_memory(result.get_memory(circuit_idx), n_wires)
            contribution = 0.0
            for key, coeff in terms:
                vals = _term_eigenvalue_products(key, bits_batch, n_wires)
                contribution += coeff * float(np.mean(vals))
            if sign > 0:
                e_plus[j] += contribution
            else:
                e_minus[j] += contribution

    grad = (e_plus - e_minus) / denom
    shot_count = 2 * p * int(Nshots_per_eval)
    return grad, shot_count


def noisy_energy_paramshift_grad_qiskit_cached(
    theta: np.ndarray,
    model: PauliLindbladModel,
    n_wires: int,
    depth: int,
    H_paulisum: PauliSum,
    Nshots_per_eval: int,
    seed: int = 0,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    shift: float = np.pi / 2,
    noise_scope: str = "global",
    noise_injection: str = "explicit",
) -> Tuple[np.ndarray, int]:
    """Cached-skeleton variant of ``noisy_energy_paramshift_grad_qiskit``.

    The number of shifted circuits and shot accounting are unchanged. The
    speedup target is Python-side circuit construction: every shifted circuit
    is produced by binding theta values into a cached parameterized circuit
    skeleton for the corresponding measurement recipe.
    """
    noise_injection = noise_injection.lower()
    if noise_injection not in ("explicit", "aer_native"):
        raise ValueError("noise_injection must be 'explicit' or 'aer_native'.")
    if noise_injection == "aer_native" and noise_scope != "gate_local":
        raise ValueError("noise_injection='aer_native' currently supports only noise_scope='gate_local'.")

    if abs(2.0 * np.sin(shift)) <= 1e-12:
        raise ValueError("parameter-shift denominator is numerically zero.")

    theta = np.asarray(theta, dtype=float)
    p = theta.size
    denom = 2.0 * np.sin(shift)
    groups = list(_group_hamiltonian_terms(H_paulisum, n_wires).items())
    group_shots = _split_shots(int(Nshots_per_eval), len(groups))
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model,
            n_wires=n_wires,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        if noise_injection == "aer_native"
        else None
    )

    circuits_by_count: Dict[int, List[QuantumCircuit]] = defaultdict(list)
    meta_by_count: Dict[int, List[Tuple[int, int, List[Tuple[PauliKey, float]]]]] = defaultdict(list)
    for j in range(p):
        for sign in (+1, -1):
            theta_shifted = theta.copy()
            theta_shifted[j] += sign * shift
            for (recipe, terms), n_shots_group in zip(groups, group_shots):
                if n_shots_group <= 0:
                    continue
                qc = bind_hea_measurement_circuit_qiskit(
                    theta_shifted,
                    model=model,
                    n_wires=n_wires,
                    depth=depth,
                    noise_scope=noise_scope,
                    entangler=entangler,
                    rotation_pattern=rotation_pattern,
                    insert_noise=(noise_injection == "explicit"),
                    measurement_recipe=tuple(recipe),
                )
                count = int(n_shots_group)
                circuits_by_count[count].append(qc)
                meta_by_count[count].append((j, sign, terms))

    e_plus = np.zeros(p, dtype=float)
    e_minus = np.zeros(p, dtype=float)
    for batch_idx, (count, circuits) in enumerate(circuits_by_count.items()):
        sim = make_statevector_simulator(seed=_derive_seed(seed, batch_idx), noise_model=native_noise)
        result = sim.run(circuits, shots=int(count), memory=True).result()
        assert_ran_statevector(result)
        for circuit_idx, (j, sign, terms) in enumerate(meta_by_count[count]):
            bits_batch = _bits_from_memory(result.get_memory(circuit_idx), n_wires)
            contribution = 0.0
            for key, coeff in terms:
                vals = _term_eigenvalue_products(key, bits_batch, n_wires)
                contribution += coeff * float(np.mean(vals))
            if sign > 0:
                e_plus[j] += contribution
            else:
                e_minus[j] += contribution

    grad = (e_plus - e_minus) / denom
    shot_count = 2 * p * int(Nshots_per_eval)
    return grad, shot_count


def noisy_energy_paramshift_grad_qiskit_runtime_bind(
    theta: np.ndarray,
    model: PauliLindbladModel,
    n_wires: int,
    depth: int,
    H_paulisum: PauliSum,
    Nshots_per_eval: int,
    seed: int = 0,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    shift: float = np.pi / 2,
    noise_scope: str = "global",
    noise_injection: str = "explicit",
) -> Tuple[np.ndarray, int]:
    """Parameter-shift gradient using Aer runtime parameter binding.

    This is the strongest circuit-construction fast path currently implemented:
    for each Hamiltonian measurement recipe, we build one cached
    parameterized circuit and pass all 2*p shifted theta values through
    ``parameter_binds`` in one Aer run. The estimator and shot accounting match
    ``noisy_energy_paramshift_grad_qiskit``; only circuit construction and
    Aer submission layout change.
    """
    noise_injection = noise_injection.lower()
    if noise_injection not in ("explicit", "aer_native"):
        raise ValueError("noise_injection must be 'explicit' or 'aer_native'.")
    if noise_injection == "aer_native" and noise_scope != "gate_local":
        raise ValueError("noise_injection='aer_native' currently supports only noise_scope='gate_local'.")

    if abs(2.0 * np.sin(shift)) <= 1e-12:
        raise ValueError("parameter-shift denominator is numerically zero.")

    theta = np.asarray(theta, dtype=float)
    p = theta.size
    denom = 2.0 * np.sin(shift)
    groups = list(_group_hamiltonian_terms(H_paulisum, n_wires).items())
    group_shots = _split_shots(int(Nshots_per_eval), len(groups))
    native_noise = (
        gate_local_pauli_lindblad_noise_model_qiskit(
            model,
            n_wires=n_wires,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        if noise_injection == "aer_native"
        else None
    )

    e_plus = np.zeros(p, dtype=float)
    e_minus = np.zeros(p, dtype=float)

    shifted_thetas = []
    shifted_meta: List[Tuple[int, int]] = []
    for j in range(p):
        for sign in (+1, -1):
            theta_shifted = theta.copy()
            theta_shifted[j] += sign * shift
            shifted_thetas.append(theta_shifted)
            shifted_meta.append((j, sign))
    shifted_array = np.asarray(shifted_thetas, dtype=float)

    for gi, ((recipe, terms), n_shots_group) in enumerate(zip(groups, group_shots)):
        if n_shots_group <= 0:
            continue
        qc, params = get_parameterized_hea_measurement_circuit_qiskit(
            model=model,
            n_wires=n_wires,
            depth=depth,
            noise_scope=noise_scope,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            insert_noise=(noise_injection == "explicit"),
            measurement_recipe=tuple(recipe),
        )
        parameter_bind = {
            param: shifted_array[:, i].astype(float).tolist()
            for i, param in enumerate(params)
        }
        sim = AerSimulator(
            method="statevector",
            seed_simulator=int(_derive_seed(seed, gi)),
            noise_model=native_noise,
            runtime_parameter_bind_enable=True,
        )
        result = sim.run(
            qc,
            shots=int(n_shots_group),
            memory=True,
            parameter_binds=[parameter_bind],
        ).result()
        assert_ran_statevector(result)
        for bind_idx, (j, sign) in enumerate(shifted_meta):
            bits_batch = _bits_from_memory(result.get_memory(bind_idx), n_wires)
            contribution = 0.0
            for key, coeff in terms:
                vals = _term_eigenvalue_products(key, bits_batch, n_wires)
                contribution += coeff * float(np.mean(vals))
            if sign > 0:
                e_plus[j] += contribution
            else:
                e_minus[j] += contribution

    grad = (e_plus - e_minus) / denom
    shot_count = 2 * p * int(Nshots_per_eval)
    return grad, shot_count
