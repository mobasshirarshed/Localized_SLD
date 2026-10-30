#!/usr/bin/env python3
"""Dense small-system routines for mixed-state SLD calculations."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


@dataclass(frozen=True)
class Gate:
    kind: str
    qubits: tuple[int, ...]
    theta_index: int | None = None
    axis: str | None = None


def kron_all(mats: Iterable[np.ndarray]) -> np.ndarray:
    out = np.array([[1.0]], dtype=complex)
    for mat in mats:
        out = np.kron(out, mat)
    return out


def pauli_matrix(label: tuple[str, ...]) -> np.ndarray:
    return kron_all(PAULI[a] for a in label)


def one_qubit_pauli_label(n: int, q: int, axis: str) -> tuple[str, ...]:
    label = ["I"] * n
    label[q] = axis
    return tuple(label)


def one_qubit_gate(n: int, q: int, axis: str, theta: float) -> np.ndarray:
    sigma = PAULI[axis]
    local = math.cos(theta / 2.0) * I2 - 1j * math.sin(theta / 2.0) * sigma
    return kron_all(local if i == q else I2 for i in range(n))


def cnot_gate(n: int, control: int, target: int) -> np.ndarray:
    dim = 2**n
    out = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        bits = [(x >> (n - 1 - q)) & 1 for q in range(n)]
        if bits[control]:
            bits[target] ^= 1
        y = 0
        for bit in bits:
            y = (y << 1) | bit
        out[y, x] = 1.0
    return out


def build_hea_gates(n: int, depth: int, entangler: str) -> list[Gate]:
    gates: list[Gate] = []
    tidx = 0
    for _layer in range(depth):
        for q in range(n):
            gates.append(Gate("rot", (q,), theta_index=tidx, axis="Y"))
            tidx += 1
        for q in range(n):
            gates.append(Gate("rot", (q,), theta_index=tidx, axis="Z"))
            tidx += 1
        if entangler == "chain":
            for q in range(n - 1):
                gates.append(Gate("cx", (q, q + 1)))
        elif entangler == "all_to_all":
            for c in range(n):
                for t in range(c + 1, n):
                    gates.append(Gate("cx", (c, t)))
        else:
            raise ValueError(f"unknown entangler: {entangler}")
    return gates


def gate_unitary(n: int, gate: Gate, theta: np.ndarray) -> np.ndarray:
    if gate.kind == "rot":
        assert gate.theta_index is not None and gate.axis is not None
        return one_qubit_gate(n, gate.qubits[0], gate.axis, float(theta[gate.theta_index]))
    if gate.kind == "cx":
        return cnot_gate(n, gate.qubits[0], gate.qubits[1])
    raise ValueError(gate.kind)


def local_noise_labels(
    n: int,
    active_qubits: tuple[int, ...],
    *,
    noise_scope: str,
    noise_model: str,
) -> list[tuple[str, ...]]:
    if noise_scope == "global":
        active_qubits = tuple(range(n))
    elif noise_scope != "gate_local":
        raise ValueError(f"unknown noise_scope: {noise_scope}")

    labels: list[tuple[str, ...]] = []
    if noise_model == "weight_one_floor":
        for q in active_qubits:
            for axis in ("X", "Y", "Z"):
                labels.append(one_qubit_pauli_label(n, q, axis))
    elif noise_model == "local_complete":
        for letters in itertools.product(("I", "X", "Y", "Z"), repeat=len(active_qubits)):
            if all(a == "I" for a in letters):
                continue
            label = ["I"] * n
            for q, axis in zip(active_qubits, letters):
                label[q] = axis
            labels.append(tuple(label))
    else:
        raise ValueError(f"unknown noise_model: {noise_model}")
    return labels


def apply_pauli_lindblad(
    a: np.ndarray,
    labels: list[tuple[str, ...]],
    rate: float,
) -> np.ndarray:
    """Apply exp[lambda(P . P - id)] for each listed Pauli generator."""
    out = a
    p_error = (1.0 - math.exp(-2.0 * rate)) / 2.0
    keep = 1.0 - p_error
    for label in labels:
        pmat = pauli_matrix(label)
        out = keep * out + p_error * (pmat @ out @ pmat)
    return (out + out.conj().T) / 2.0


def simulate_rho(
    n: int,
    gates: list[Gate],
    theta: np.ndarray,
    *,
    lmin: float,
    noise_scope: str,
    noise_model: str,
) -> np.ndarray:
    psi0 = np.zeros((2**n, 1), dtype=complex)
    psi0[0, 0] = 1.0
    rho = psi0 @ psi0.conj().T
    for gate in gates:
        u = gate_unitary(n, gate, theta)
        rho = u @ rho @ u.conj().T
        labels = local_noise_labels(
            n,
            gate.qubits,
            noise_scope=noise_scope,
            noise_model=noise_model,
        )
        rho = apply_pauli_lindblad(rho, labels, lmin)
    return rho / np.trace(rho).real


def exact_tangents_param_shift(
    n: int,
    gates: list[Gate],
    theta: np.ndarray,
    *,
    lmin: float,
    noise_scope: str,
    noise_model: str,
) -> list[np.ndarray]:
    p = int(sum(g.kind == "rot" for g in gates))
    tangents: list[np.ndarray] = []
    for j in range(p):
        tp = theta.copy()
        tm = theta.copy()
        tp[j] += math.pi / 2.0
        tm[j] -= math.pi / 2.0
        rho_p = simulate_rho(
            n, gates, tp, lmin=lmin, noise_scope=noise_scope, noise_model=noise_model
        )
        rho_m = simulate_rho(
            n, gates, tm, lmin=lmin, noise_scope=noise_scope, noise_model=noise_model
        )
        xj = (rho_p - rho_m) / 2.0
        tangents.append((xj + xj.conj().T) / 2.0)
    return tangents


def damped_generators(
    n: int,
    gates: list[Gate],
    theta: np.ndarray,
    *,
    lmin: float,
    noise_scope: str,
    noise_model: str,
) -> list[np.ndarray]:
    param_gate_positions = {
        g.theta_index: i for i, g in enumerate(gates) if g.kind == "rot"
    }
    out: list[np.ndarray] = []
    for j in range(len(param_gate_positions)):
        pos = param_gate_positions[j]
        gate_j = gates[pos]
        assert gate_j.axis is not None
        # Our circuit convention is U(theta)=exp(-i theta P/2)=exp(i theta H),
        # hence H=-P/2 and the pure tangent is i[H_prop, rho].
        h_label = one_qubit_pauli_label(n, gate_j.qubits[0], gate_j.axis)
        dgen = -0.5 * pauli_matrix(h_label)

        labels_j = local_noise_labels(
            n,
            gate_j.qubits,
            noise_scope=noise_scope,
            noise_model=noise_model,
        )
        dgen = apply_pauli_lindblad(dgen, labels_j, lmin)

        for future_gate in gates[pos + 1 :]:
            u = gate_unitary(n, future_gate, theta)
            # Forward-push the generator so that, at zero noise,
            # X_j = i[D_j, rho_out].
            dgen = u @ dgen @ u.conj().T
            labels = local_noise_labels(
                n,
                future_gate.qubits,
                noise_scope=noise_scope,
                noise_model=noise_model,
            )
            dgen = apply_pauli_lindblad(dgen, labels, lmin)
        out.append((dgen + dgen.conj().T) / 2.0)
    return out


def pauli_basis_upto_weight(n: int, k: int) -> list[tuple[str, ...]]:
    basis: list[tuple[str, ...]] = []
    for letters in itertools.product(("I", "X", "Y", "Z"), repeat=n):
        wt = sum(a != "I" for a in letters)
        if 1 <= wt <= k:
            basis.append(tuple(letters))
    return basis


def sld_qfim_exact(
    rho: np.ndarray,
    tangents: list[np.ndarray],
    *,
    denom_cutoff: float,
) -> np.ndarray:
    evals, evecs = np.linalg.eigh(rho)
    xs = [evecs.conj().T @ x @ evecs for x in tangents]
    p = len(tangents)
    f = np.zeros((p, p), dtype=float)
    for j in range(p):
        for l in range(j, p):
            val = 0.0 + 0.0j
            for m, pm in enumerate(evals):
                for n_, pn in enumerate(evals):
                    den = pm + pn
                    if den > denom_cutoff:
                        val += 2.0 * xs[j][m, n_] * xs[l][n_, m] / den
            f[j, l] = f[l, j] = float(np.real(val))
    return (f + f.T) / 2.0


def projected_sld_metric(
    rho: np.ndarray,
    tangents: list[np.ndarray],
    basis: list[tuple[str, ...]],
    *,
    rcond: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pmats = [pauli_matrix(label) for label in basis]
    means = np.array([np.trace(rho @ pmat).real for pmat in pmats])
    r = len(pmats)
    a = np.zeros((r, r), dtype=float)
    for u, pu in enumerate(pmats):
        for v, pv in enumerate(pmats[: u + 1]):
            # A_uv = Re Tr rho (P_u-<P_u>I)(P_v-<P_v>I).
            val = np.trace(rho @ (pu @ pv)).real - means[u] * means[v]
            a[u, v] = a[v, u] = val
    b = np.zeros((len(tangents), r), dtype=float)
    for j, xj in enumerate(tangents):
        for u, pu in enumerate(pmats):
            b[j, u] = np.trace(xj @ pu).real
    ap = np.linalg.pinv((a + a.T) / 2.0, rcond=rcond)
    f = b @ ap @ b.T
    return (f + f.T) / 2.0, a, b


def damped_projected_sld_metric(
    rho: np.ndarray,
    dgens: list[np.ndarray],
    basis: list[tuple[str, ...]],
    a_pinv: np.ndarray,
) -> np.ndarray:
    pmats = [pauli_matrix(label) for label in basis]
    b = np.zeros((len(dgens), len(pmats)), dtype=float)
    for j, dgen in enumerate(dgens):
        yj = 1j * (dgen @ rho - rho @ dgen)
        yj = (yj + yj.conj().T) / 2.0
        for u, pu in enumerate(pmats):
            b[j, u] = np.trace(yj @ pu).real
    f = b @ a_pinv @ b.T
    return (f + f.T) / 2.0


def covariance_surrogate(rho: np.ndarray, dgens: list[np.ndarray]) -> np.ndarray:
    p = len(dgens)
    means = [np.trace(rho @ d).real for d in dgens]
    f = np.zeros((p, p), dtype=float)
    for j in range(p):
        for l in range(j, p):
            cov = np.trace(rho @ (dgens[j] @ dgens[l])) - means[j] * means[l]
            f[j, l] = f[l, j] = float(4.0 * np.real(cov))
    return (f + f.T) / 2.0


def rel_errors(f: np.ndarray, ref: np.ndarray, *, eig_ridge: float) -> dict[str, float]:
    diff = f - ref
    ref_op = max(float(np.linalg.norm(ref, ord=2)), 1e-14)
    ref_fro = max(float(np.linalg.norm(ref, ord="fro")), 1e-14)
    lam = np.sort(np.linalg.eigvalsh(f + eig_ridge * np.eye(f.shape[0])))
    lam_ref = np.sort(np.linalg.eigvalsh(ref + eig_ridge * np.eye(ref.shape[0])))
    eig_den = max(float(np.linalg.norm(lam_ref)), 1e-14)
    return {
        "rel_op": float(np.linalg.norm(diff, ord=2) / ref_op),
        "rel_fro": float(np.linalg.norm(diff, ord="fro") / ref_fro),
        "eig_l2": float(np.linalg.norm(lam - lam_ref) / eig_den),
    }


def min_eig(a: np.ndarray) -> float:
    return float(np.min(np.linalg.eigvalsh((a + a.T) / 2.0)))


def summarize(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "sem": float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0,
    }


def run_one(args: argparse.Namespace, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    gates = build_hea_gates(args.n_wires, args.depth, args.entangler)
    p = int(sum(g.kind == "rot" for g in gates))
    theta = rng.uniform(-args.theta_scale, args.theta_scale, size=p)

    rho = simulate_rho(
        args.n_wires,
        gates,
        theta,
        lmin=args.lmin,
        noise_scope=args.noise_scope,
        noise_model=args.noise_model,
    )
    tangents = exact_tangents_param_shift(
        args.n_wires,
        gates,
        theta,
        lmin=args.lmin,
        noise_scope=args.noise_scope,
        noise_model=args.noise_model,
    )
    dgens = damped_generators(
        args.n_wires,
        gates,
        theta,
        lmin=args.lmin,
        noise_scope=args.noise_scope,
        noise_model=args.noise_model,
    )

    f_exact = sld_qfim_exact(rho, tangents, denom_cutoff=args.denom_cutoff)
    f_cov = covariance_surrogate(rho, dgens)
    out: dict = {
        "seed": seed,
        "n_wires": args.n_wires,
        "depth": args.depth,
        "p": p,
        "rho_min_eig": min_eig(rho),
        "exact_sld_norm_op": float(np.linalg.norm(f_exact, ord=2)),
        "current_cov_errors": rel_errors(f_cov, f_exact, eig_ridge=args.eig_ridge),
        "k": {},
    }

    prev_proj = None
    for k in range(1, args.n_wires + 1):
        basis = pauli_basis_upto_weight(args.n_wires, k)
        f_proj, a, _b = projected_sld_metric(rho, tangents, basis, rcond=args.rcond)
        a_pinv = np.linalg.pinv((a + a.T) / 2.0, rcond=args.rcond)
        f_damped = damped_projected_sld_metric(rho, dgens, basis, a_pinv)
        entry = {
            "basis_size": len(basis),
            "projected_vs_exact": rel_errors(f_proj, f_exact, eig_ridge=args.eig_ridge),
            "damped_vs_exact": rel_errors(f_damped, f_exact, eig_ridge=args.eig_ridge),
            "damped_vs_projected": rel_errors(f_damped, f_proj, eig_ridge=args.eig_ridge),
            "min_eig_projected": min_eig(f_proj),
            "min_eig_exact_minus_projected": min_eig(f_exact - f_proj),
        }
        if prev_proj is not None:
            entry["min_eig_projected_minus_previous"] = min_eig(f_proj - prev_proj)
        prev_proj = f_proj
        out["k"][str(k)] = entry
    return out


def print_summary(results: list[dict]) -> None:
    print("dense local-SLD projection check")
    print(
        f"runs={len(results)} n={results[0]['n_wires']} depth={results[0]['depth']} "
        f"p={results[0]['p']}"
    )
    print(
        "rho_min_eig: "
        f"{summarize([r['rho_min_eig'] for r in results])}"
    )
    for name in ("rel_op", "rel_fro", "eig_l2"):
        s = summarize([r["current_cov_errors"][name] for r in results])
        print(f"current_cov vs exact SLD {name}: {s['mean']:.4g} ± {s['sem']:.2g} sem")

    for k in sorted(results[0]["k"], key=int):
        print(f"k={k}, basis_size={results[0]['k'][k]['basis_size']}")
        for block in ("projected_vs_exact", "damped_vs_exact", "damped_vs_projected"):
            parts = []
            for metric in ("rel_op", "rel_fro", "eig_l2"):
                s = summarize([r["k"][k][block][metric] for r in results])
                parts.append(f"{metric}={s['mean']:.4g}±{s['sem']:.2g}")
            print(f"{block}: " + ", ".join(parts))
        lo_exact = summarize([r["k"][k]["min_eig_exact_minus_projected"] for r in results])
        lo_psd = summarize([r["k"][k]["min_eig_projected"] for r in results])
        print(
            "Loewner checks: "
            f"min eig(F_exact-F_k)={lo_exact['mean']:.3e}±{lo_exact['sem']:.1e}, "
            f"min eig(F_k)={lo_psd['mean']:.3e}±{lo_psd['sem']:.1e}"
        )
        if "min_eig_projected_minus_previous" in results[0]["k"][k]:
            lo_nested = summarize(
                [r["k"][k]["min_eig_projected_minus_previous"] for r in results]
            )
            print(
                f"nested: min eig(F_k-F_prev)="
                f"{lo_nested['mean']:.3e}±{lo_nested['sem']:.1e}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-wires", type=int, default=3)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--entangler", choices=["chain", "all_to_all"], default="chain")
    parser.add_argument(
        "--noise-model",
        choices=["weight_one_floor", "local_complete"],
        default="weight_one_floor",
    )
    parser.add_argument("--noise-scope", choices=["gate_local", "global"], default="gate_local")
    parser.add_argument("--lmin", type=float, default=0.01)
    parser.add_argument("--theta-scale", type=float, default=0.7)
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument("--rcond", type=float, default=1e-10)
    parser.add_argument("--eig-ridge", type=float, default=1e-10)
    parser.add_argument("--out-json", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.n_wires > 3:
        raise SystemExit("This dense diagnostic is intended for n<=3.")
    results = [run_one(args, seed) for seed in seeds]
    print_summary(results)
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
        print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
