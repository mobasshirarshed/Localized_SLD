from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from qng_modular.bitmask import key_X, key_Y, key_Z
from qng_modular.noise import PauliLindbladModel


def _two_site_key(key_fn, i: int, j: int):
    left, right = key_fn(i), key_fn(j)
    return left[0] | right[0], left[1] | right[1]


def make_tfim_paulisum(n_wires: int):
    terms = {
        (0, key_Z(i)[1] | key_Z(i + 1)[1]): 1.0
        for i in range(n_wires - 1)
    }
    for i in range(n_wires):
        terms[key_X(i)] = 0.5
    return terms


def make_heisenberg_paulisum(
    n_wires: int,
    jx: float = 1.0,
    jy: float = 1.0,
    jz: float = 1.0,
    hz: float = 0.0,
):
    terms = {}
    for i in range(n_wires - 1):
        terms[_two_site_key(key_X, i, i + 1)] = jx
        terms[_two_site_key(key_Y, i, i + 1)] = jy
        terms[_two_site_key(key_Z, i, i + 1)] = jz
    if hz:
        for i in range(n_wires):
            terms[key_Z(i)] = hz
    return terms


def make_paulisum(name: str, n_wires: int):
    if name == "tfim":
        return make_tfim_paulisum(n_wires)
    if name == "heisenberg":
        return make_heisenberg_paulisum(n_wires)
    raise ValueError("Hamiltonian must be 'tfim' or 'heisenberg'.")


def make_noise_model(
    name: str,
    n_wires: int,
    one_qubit_rate: float,
    two_qubit_rate: float,
    entangler: str = "chain",
) -> PauliLindbladModel:
    if name == "weight_one_floor":
        return PauliLindbladModel.weight_one_floor(n_wires, lmin=one_qubit_rate)
    if name != "local_complete":
        raise ValueError(f"Unsupported noise model {name!r}.")
    rate_2q = one_qubit_rate if two_qubit_rate < 0 else two_qubit_rate
    if entangler == "all_to_all":
        pairs = tuple(
            (i, j) for i in range(n_wires) for j in range(i + 1, n_wires)
        )
    else:
        pairs = tuple((i, i + 1) for i in range(n_wires - 1))
    return PauliLindbladModel.local_complete(
        n_wires,
        one_qubit_rate=one_qubit_rate,
        two_qubit_rate=rate_2q,
        pairs=pairs,
    )


def heisenberg_matrix(
    mixed_module,
    n_wires: int,
    jx: float = 1.0,
    jy: float = 1.0,
    jz: float = 1.0,
    hz: float = 0.0,
) -> np.ndarray:
    matrix = np.zeros((2**n_wires, 2**n_wires), dtype=complex)
    for i in range(n_wires - 1):
        for axis, coefficient in (("X", jx), ("Y", jy), ("Z", jz)):
            label = ["I"] * n_wires
            label[i] = label[i + 1] = axis
            matrix += coefficient * mixed_module.pauli_matrix(tuple(label))
    if hz:
        for i in range(n_wires):
            label = ["I"] * n_wires
            label[i] = "Z"
            matrix += hz * mixed_module.pauli_matrix(tuple(label))
    return (matrix + matrix.conj().T) / 2


def gradient_from_tangents(
    hamiltonian: np.ndarray, tangents: list[np.ndarray]
) -> np.ndarray:
    return np.asarray(
        [np.trace(hamiltonian @ tangent).real for tangent in tangents],
        dtype=float,
    )
