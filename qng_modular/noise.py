import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .bitmask import (
    PauliKey,
    key_X,
    key_Y,
    key_Z,
    key_to_word_on_wire,
    pauli_commutes,
    pauli_weight,
)

_IDENTITY: PauliKey = (0, 0)


@dataclass(frozen=True)
class PauliLindbladModel:
    """Gate-independent Pauli-Lindblad noise: L(rho) = sum_a rate_a (P_a rho P_a - rho).

    ``rates`` holds arbitrary Pauli generators P_a (any weight) mapped to their
    rate lambda_a. Weight-one floor models, depolarizing noise, and learned
    sparse higher-weight models are all just different ways of populating this
    one dict.
    """

    n_wires: int
    rates: Dict[PauliKey, float]

    def __post_init__(self) -> None:
        if self.n_wires <= 0:
            raise ValueError("n_wires must be positive.")
        max_mask = (1 << self.n_wires) - 1
        for key, rate in self.rates.items():
            if rate < 0.0:
                raise ValueError(f"Rate for generator {key} must be >= 0, got {rate}.")
            if key == _IDENTITY:
                raise ValueError("Identity is not a valid Lindblad generator.")
            x, z = key
            support = x | z
            if support > max_mask or support < 0:
                raise ValueError(
                    f"Generator {key} has support outside n_wires={self.n_wires}."
                )

    def lambda_of(self, key: PauliKey, active_mask: Optional[int] = None) -> float:
        """lambda(Q) = sum of rates for generators anticommuting with Q.

        If active_mask is provided, only Lindblad generators whose support is
        contained in active_mask are included. This implements gate-local
        noise layers: after a gate on qubits S, only generators supported on
        S fire. With active_mask=None, the full register-wide channel is used.
        """
        total = 0.0
        for gen_key, rate in self.rates.items():
            if active_mask is not None and ((gen_key[0] | gen_key[1]) & ~active_mask):
                continue
            if not pauli_commutes(gen_key, key):
                total += rate
        return total

    def fidelity(self, key: PauliKey, active_mask: Optional[int] = None) -> float:
        """f_Q = exp(-2 lambda(Q)); f_I = 1 by convention."""
        if key == _IDENTITY:
            return 1.0
        return math.exp(-2.0 * self.lambda_of(key, active_mask=active_mask))

    def min_weight_one_rate(self) -> float:
        """Check the weight-one floor (Assumption 2) and return lambda_min.

        Raises if the model does not contain all 3*n_wires weight-one Paulis
        (X_i, Y_i, Z_i for every qubit i).
        """
        weight_one_keys = {key for key in self.rates if pauli_weight(key) == 1}
        n_expected = 3 * self.n_wires
        if len(weight_one_keys) < n_expected:
            raise ValueError(
                "Model does not satisfy the weight-one floor: expected "
                f"{n_expected} distinct weight-one generators (X_i, Y_i, Z_i for "
                f"every qubit), found {len(weight_one_keys)}."
            )
        return min(self.rates[key] for key in weight_one_keys)

    @staticmethod
    def weight_one_floor(n_wires: int, lmin: float) -> "PauliLindbladModel":
        """Uniform weight-one floor model: every X_i, Y_i, Z_i at rate lmin."""
        if lmin < 0.0:
            raise ValueError("lmin must be >= 0.")
        rates: Dict[PauliKey, float] = {}
        for q in range(n_wires):
            rates[key_X(q)] = lmin
            rates[key_Y(q)] = lmin
            rates[key_Z(q)] = lmin
        return PauliLindbladModel(n_wires=n_wires, rates=rates)

    @staticmethod
    def local_complete(
        n_wires: int,
        one_qubit_rate: float,
        two_qubit_rate: Optional[float] = None,
        pairs: Optional[Tuple[Tuple[int, int], ...]] = None,
    ) -> "PauliLindbladModel":
        """Gate-local complete Pauli--Lindblad model up to two-qubit gates.

        The model contains all non-identity one-qubit Pauli generators
        ``X_i,Y_i,Z_i`` and all two-qubit Pauli generators
        ``A_i B_j`` with ``A,B in {X,Y,Z}`` for each listed pair.  Therefore a
        one-qubit active noise layer sees ``4^1-1 = 3`` generators, while a
        two-qubit active noise layer sees ``3 + 3 + 9 = 4^2-1 = 15``
        generators.  This is intended for ``noise_scope='gate_local'``.

        If ``pairs`` is omitted, all unordered pairs are included.  HEA
        runners usually pass nearest-neighbor pairs only, matching the actual
        two-qubit gates and avoiding unnecessary all-to-all model size.
        """
        if one_qubit_rate < 0.0:
            raise ValueError("one_qubit_rate must be >= 0.")
        if two_qubit_rate is None:
            two_qubit_rate = one_qubit_rate
        if two_qubit_rate < 0.0:
            raise ValueError("two_qubit_rate must be >= 0.")

        rates = dict(PauliLindbladModel.weight_one_floor(n_wires, one_qubit_rate).rates)
        axes = (key_X, key_Y, key_Z)
        if pairs is None:
            pairs = tuple((i, j) for i in range(n_wires) for j in range(i + 1, n_wires))

        for q, r in pairs:
            q = int(q)
            r = int(r)
            if q == r:
                raise ValueError("two-qubit Pauli generator pair cannot use the same qubit twice.")
            if not (0 <= q < n_wires and 0 <= r < n_wires):
                raise ValueError(f"pair {(q, r)} is outside n_wires={n_wires}.")
            for key_a in axes:
                ka = key_a(q)
                for key_b in axes:
                    kb = key_b(r)
                    key = (ka[0] | kb[0], ka[1] | kb[1])
                    rates[key] = rates.get(key, 0.0) + float(two_qubit_rate)

        return PauliLindbladModel(n_wires=n_wires, rates=rates)

    @staticmethod
    def depolarizing(n_wires: int, p: float) -> "PauliLindbladModel":
        """Single-qubit depolarizing noise at rate p on every qubit (Lemma 1).

        f_Q = (1 - 4p/3)^wt(Q). Requires 0 <= p < 3/4 (p=3/4 sends the
        equivalent lambda_min to +infinity; p>3/4 is not a valid depolarizing
        probability).
        """
        if not (0.0 <= p < 0.75):
            raise ValueError("depolarizing rate p must satisfy 0 <= p < 3/4.")
        lmin = -0.25 * math.log(1.0 - 4.0 * p / 3.0)
        return PauliLindbladModel.weight_one_floor(n_wires, lmin)

    @staticmethod
    def from_single_qubit_rates(
        n_wires: int,
        rates_by_qubit_axis: Dict[Tuple[int, str], float],
    ) -> "PauliLindbladModel":
        """Non-uniform weight-one model from {(qubit, 'X'/'Y'/'Z'): rate}."""
        rates: Dict[PauliKey, float] = {}
        for (q, axis), rate in rates_by_qubit_axis.items():
            if axis == "X":
                key = key_X(q)
            elif axis == "Y":
                key = key_Y(q)
            elif axis == "Z":
                key = key_Z(q)
            else:
                raise ValueError(f"axis must be 'X', 'Y', or 'Z', got {axis!r}.")
            rates[key] = rates.get(key, 0.0) + float(rate)
        return PauliLindbladModel(n_wires=n_wires, rates=rates)


def pauli_key_to_operators_and_wires(key: PauliKey, n_wires: int) -> Tuple[str, list]:
    """Convert a PauliKey into (operators_string, wires) for qml.PauliError.

    E.g. a key with X on qubit 0 and Z on qubit 2 becomes ("XZ", [0, 2]).
    """
    wires = []
    letters = []
    for q in range(n_wires):
        word = key_to_word_on_wire(key, q)
        if word != "I":
            wires.append(q)
            letters.append(word)
    return "".join(letters), wires


def pauli_error_probability(rate: float) -> float:
    """Equivalent single-Pauli-error probability for one exponentiated generator.

    exp(rate * (P.P - I)) = ((1+e^{-2 rate})/2) I-branch + ((1-e^{-2 rate})/2) P-branch,
    so a two-Kraus-operator channel {sqrt(1-p) I, sqrt(p) P} with
    p = (1 - exp(-2*rate)) / 2 reproduces this exactly. This is the
    reference construction used to cross-check ``PauliLindbladModel.fidelity``
    against dense/Kraus simulation -- it is *not* the same as passing
    ``rate`` directly as a PauliError probability.
    """
    return (1.0 - math.exp(-2.0 * rate)) / 2.0
