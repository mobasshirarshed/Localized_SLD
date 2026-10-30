import heapq
from typing import Dict, List, Optional, Tuple

import numpy as np


PauliKey = Tuple[int, int]
PauliSum = Dict[PauliKey, float]


def popcount(x: int) -> int:
    return int.bit_count(x)


def popcount_array(v: np.ndarray) -> np.ndarray:
    """Vectorized Hamming weight (popcount) for a numpy array of non-negative integers.

    Uses the parallel bit-counting algorithm; works for values up to 2^64-1.
    Returns an int32 array of the same shape as *v*.
    """
    v = np.asarray(v, dtype=np.uint64)
    v = v - ((v >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    v = (v * np.uint64(0x0101010101010101)) >> np.uint64(56)
    return v.astype(np.int32)


def pauli_product_batch(
    keys1: List[PauliKey],
    keys2: List[PauliKey],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Pauli product for paired lists of keys.

    Returns (x3, z3, phase_sign, commutes) as numpy arrays of length len(keys1).
    phase_sign is +1 or -1 (real part of the full complex phase i^e).
    commutes[i] is True iff keys1[i] and keys2[i] commute.
    """
    x1 = np.array([k[0] for k in keys1], dtype=np.uint64)
    z1 = np.array([k[1] for k in keys1], dtype=np.uint64)
    x2 = np.array([k[0] for k in keys2], dtype=np.uint64)
    z2 = np.array([k[1] for k in keys2], dtype=np.uint64)

    x3 = x1 ^ x2
    z3 = z1 ^ z2

    a = popcount_array(x1 & z1)
    b = popcount_array(x2 & z2)
    c = popcount_array(z1 & x2)
    d = popcount_array(x3 & z3)
    e = (a + b + 2 * c - d) % 4
    # phase = i^e; real part is cos(e*pi/2) ∈ {1, 0, -1, 0}
    phase_sign = np.where(e == 0, np.int8(1), np.where(e == 2, np.int8(-1), np.int8(0)))

    comm_bits = (x1 & z2) ^ (z1 & x2)
    commutes = (popcount_array(comm_bits) % 2) == 0

    return x3, z3, phase_sign, commutes


def pauli_commutes(k1: PauliKey, k2: PauliKey) -> bool:
    x1, z1 = k1
    x2, z2 = k2
    return (popcount((x1 & z2) ^ (z1 & x2)) % 2) == 0


def pauli_mul(k1: PauliKey, k2: PauliKey) -> Tuple[PauliKey, complex]:
    x1, z1 = k1
    x2, z2 = k2
    x3 = x1 ^ x2
    z3 = z1 ^ z2

    a = popcount(x1 & z1)
    b = popcount(x2 & z2)
    c = popcount(z1 & x2)
    d = popcount(x3 & z3)

    e = (a + b + 2 * c - d) % 4
    phase = (1j) ** e
    return (x3, z3), phase


def add_term(S: PauliSum, key: PauliKey, coeff: float, tol: float = 0.0) -> None:
    if abs(coeff) <= tol:
        return
    S[key] = S.get(key, 0.0) + float(coeff)
    if abs(S[key]) <= tol:
        S.pop(key, None)


def paulisum_mul_complex(A: PauliSum, B: PauliSum) -> Dict[PauliKey, complex]:
    C: Dict[PauliKey, complex] = {}
    for k1, c1 in A.items():
        for k2, c2 in B.items():
            k3, phase = pauli_mul(k1, k2)
            C[k3] = C.get(k3, 0.0 + 0.0j) + (c1 * c2 * phase)
    return C


def complex_to_real_paulisum(C: Dict[PauliKey, complex], tol: float = 1e-10) -> PauliSum:
    R: PauliSum = {}
    for k, v in C.items():
        if abs(v.imag) > tol:
            raise ValueError(f"Imag coefficient {v} for key {k}. Use symmetrization first.")
        add_term(R, k, float(v.real), tol=tol)
    return R


def symmetrized_product_paulisum(A: PauliSum, B: PauliSum) -> PauliSum:
    AB = paulisum_mul_complex(A, B)
    BA = paulisum_mul_complex(B, A)

    Sym: Dict[PauliKey, complex] = {}
    for k, v in AB.items():
        Sym[k] = Sym.get(k, 0.0 + 0.0j) + 0.5 * v
    for k, v in BA.items():
        Sym[k] = Sym.get(k, 0.0 + 0.0j) + 0.5 * v

    return complex_to_real_paulisum(Sym)


def key_X(q: int) -> PauliKey:
    return (1 << q, 0)


def key_Z(q: int) -> PauliKey:
    return (0, 1 << q)


def key_Y(q: int) -> PauliKey:
    return (1 << q, 1 << q)


def key_to_word_on_wire(key: PauliKey, q: int) -> str:
    x, z = key
    xb = (x >> q) & 1
    zb = (z >> q) & 1
    if xb == 0 and zb == 0:
        return "I"
    if xb == 1 and zb == 0:
        return "X"
    if xb == 1 and zb == 1:
        return "Y"
    return "Z"


def pauli_weight(key: PauliKey) -> int:
    x, z = key
    return popcount(x | z)


def truncate_paulisum_k_local(S: PauliSum, k_local: Optional[int]) -> PauliSum:
    if k_local is None:
        return S
    out: PauliSum = {}
    for key, coeff in S.items():
        if pauli_weight(key) <= k_local:
            out[key] = coeff
    return out


def truncate_paulisum_max_terms(S: PauliSum, max_terms: Optional[int]) -> PauliSum:
    if max_terms is None or len(S) <= max_terms:
        return S
    items = heapq.nlargest(max_terms, S.items(), key=lambda kv: abs(kv[1]))
    return dict(items)


def truncate_paulisum_support_mask(S: PauliSum, allowed_mask: int) -> PauliSum:
    out: PauliSum = {}
    for key, coeff in S.items():
        x, z = key
        support = x | z
        if (support & ~allowed_mask) == 0:
            out[key] = coeff
    return out


def entangler_layer_pairs(n_wires: int, layer: int, entangler: str) -> List[Tuple[int, int]]:
    """CX/entangling qubit pairs for one HEA layer. Single source of truth for
    chain/brickwork/all_to_all topology, shared by every gate-list and circuit
    builder (pennylane + qiskit)."""
    if entangler == "chain":
        return [(q, q + 1) for q in range(n_wires - 1)]
    if entangler == "brickwork":
        start = 0 if layer % 2 == 0 else 1
        return [(q, q + 1) for q in range(start, n_wires - 1, 2)]
    if entangler == "all_to_all":
        return [(i, j) for i in range(n_wires) for j in range(i + 1, n_wires)]
    raise ValueError("entangler must be 'chain', 'brickwork', or 'all_to_all'.")
