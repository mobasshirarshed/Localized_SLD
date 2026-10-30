"""Dense Pauli matrices used by the small-system diagnostics."""

from __future__ import annotations

import numpy as np

from .bitmask import PauliKey


_I = np.array([[1, 0], [0, 1]], dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def pauli_key_to_dense_matrix(key: PauliKey, n_wires: int) -> np.ndarray:
    x_mask, z_mask = key
    factors = []
    for wire in range(n_wires):
        bits = ((x_mask >> wire) & 1, (z_mask >> wire) & 1)
        factors.append({(0, 0): _I, (1, 0): _X, (1, 1): _Y, (0, 1): _Z}[bits])
    matrix = factors[0]
    for factor in factors[1:]:
        matrix = np.kron(matrix, factor)
    return matrix
