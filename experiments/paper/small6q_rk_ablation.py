from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS_ROOT = HERE.parent
PACKAGE_ROOT = EXPERIMENTS_ROOT.parent
SHARED_ROOT = EXPERIMENTS_ROOT / "shared"
sys.path.insert(0, str(SHARED_ROOT))
sys.path.insert(0, str(EXPERIMENTS_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT))

import small6q_finite_shot_runner as runner
import small6q_no_shadow_metric_benchmark as bench
from qng_modular.bitmask import PauliKey
from qng_modular.matrices import pauli_key_to_dense_matrix


def parse_ints(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def dense_local_pauli_means(rho: np.ndarray, n_local: int) -> dict[PauliKey, float]:
    keys = runner.local_basis(list(range(n_local)), n_local)
    means: dict[PauliKey, float] = {(0, 0): 1.0}
    for key in keys:
        matrix = pauli_key_to_dense_matrix(key, n_local)
        means[key] = float(np.real(np.trace(rho @ matrix)))
    return means


def projected_block(
    rho_w: np.ndarray,
    tangents_w: list[np.ndarray],
    *,
    k: int,
) -> np.ndarray:
    n_local = int(round(np.log2(rho_w.shape[0])))
    basis = runner.local_basis(list(range(n_local)), min(k, n_local))
    means = dense_local_pauli_means(rho_w, n_local)
    A = runner.A_from_means(basis, means)
    matrices = [pauli_key_to_dense_matrix(key, n_local) for key in basis]
    B = np.zeros((len(tangents_w), len(basis)), dtype=float)
    for row, tangent in enumerate(tangents_w):
        B[row] = [float(np.real(np.trace(tangent @ matrix))) for matrix in matrices]
    return runner.metric_from_AB(A, B, gamma=0.0)


def block_local_score_metric(
    rho: np.ndarray,
    tangents: list[np.ndarray],
    p_qubits: list[int],
    *,
    n: int,
    radius: int,
    k: int | None,
    denom_cutoff: float,
) -> np.ndarray:
    p = len(tangents)
    out = np.zeros((p, p), dtype=float)
    for q in range(n):
        rows = [j for j, parameter_qubit in enumerate(p_qubits) if parameter_qubit == q]
        window = tuple(range(max(0, q - radius), min(n, q + radius + 1)))
        rho_w = bench.partial_trace_keep(rho, window, n)
        tangents_w = [bench.partial_trace_keep(tangents[j], window, n) for j in rows]
        if k is None:
            block = bench.MIXED.sld_qfim_exact(
                rho_w, tangents_w, denom_cutoff=denom_cutoff
            )
        else:
            block = projected_block(rho_w, tangents_w, k=k)
        out[np.ix_(rows, rows)] = block
    return (out + out.T) / 2.0


def recipe_covers_key(recipe: tuple[int, ...], key: PauliKey, n: int) -> bool:
    if key == (0, 0):
        return True
    axes, support = runner.required_axes(key, n)
    return bool(np.all(np.asarray(recipe, dtype=np.int8)[support] == axes[support]))


def greedy_recipe_cover(keys: list[PauliKey], n: int) -> int:
    uncovered = {key for key in keys if key != (0, 0)}
    if not uncovered:
        return 0
    candidates = list(itertools.product((0, 1, 2), repeat=n))
    covered_by = {
        recipe: {key for key in uncovered if recipe_covers_key(recipe, key, n)}
        for recipe in candidates
    }
    count = 0
    while uncovered:
        recipe = max(candidates, key=lambda item: len(covered_by[item] & uncovered))
        newly_covered = covered_by[recipe] & uncovered
        if not newly_covered:
            raise RuntimeError("No product-Pauli recipe covers the remaining observables.")
        uncovered -= newly_covered
        count += 1
    return count


def gram_expectation_keys(basis: list[PauliKey]) -> list[PauliKey]:

    keys = {(0, 0)}
    keys.update(basis)
    for a in basis:
        for b in basis:
            product, phase = runner.pauli_mul(a, b)
            if abs(float(np.imag(phase))) < 1e-12:
                keys.add(product)
    return sorted(keys)


def independent_block_settings(
    *,
    n: int,
    depth: int,
    radius: int,
    k: int | None,
) -> tuple[int, int, int]:
    a_total = 0
    b_total = 0
    block_size = 2 * depth
    for q in range(n):
        window_size = min(n - 1, q + radius) - max(0, q - radius) + 1
        cutoff = window_size if k is None else min(k, window_size)
        basis = runner.local_basis(list(range(window_size)), cutoff)
        a_keys = gram_expectation_keys(basis)
        a_recipes = greedy_recipe_cover(a_keys, window_size)
        b_recipes = greedy_recipe_cover(basis, window_size)
        a_total += a_recipes
        b_total += 2 * block_size * b_recipes
    return a_total, b_total, a_total + b_total


def mean_sem(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    sem = float(np.std(array, ddof=1) / np.sqrt(array.size)) if array.size > 1 else 0.0
    return mean, sem


def aggregate(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["radius"]), str(row["cutoff_label"]))].append(row)
    out: list[dict] = []
    for (radius, cutoff_label), subset in sorted(grouped.items()):
        record = {
            "radius": radius,
            "cutoff_label": cutoff_label,
            "cutoff_order": int(subset[0]["cutoff_order"]),
            "n_seeds": len(subset),
            "A_settings": int(subset[0]["A_settings"]),
            "B_settings": int(subset[0]["B_settings"]),
            "metric_settings_per_refresh": int(subset[0]["metric_settings_per_refresh"]),
            "modeled_100_update_shots": int(subset[0]["modeled_100_update_shots"]),
        }
        for key in ("relative_operator_error", "relative_frobenius_error", "direction_cosine"):
            record[f"{key}_mean"], record[f"{key}_sem"] = mean_sem(
                [float(row[key]) for row in subset]
            )
        out.append(record)
    return sorted(out, key=lambda row: (row["radius"], row["cutoff_order"]))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: list[dict], output: Path, noise: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    styles = {
        0: {"color": "0.70", "marker": "^", "linestyle": ":"},
        1: {"color": "0.35", "marker": "s", "linestyle": "--"},
        2: {"color": "black", "marker": "o", "linestyle": "-"},
    }
    labels = ["1", "2", "3", "full"]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0))
    for radius in sorted({int(row["radius"]) for row in summary}):
        rows = sorted(
            [row for row in summary if int(row["radius"]) == radius],
            key=lambda row: int(row["cutoff_order"]),
        )
        style = styles[radius]
        axes[0].errorbar(
            x,
            [row["relative_operator_error_mean"] for row in rows],
            yerr=[row["relative_operator_error_sem"] for row in rows],
            capsize=2,
            linewidth=1.4,
            markersize=4,
            label=rf"$r={radius}$",
            **style,
        )
        axes[1].errorbar(
            x,
            [row["direction_cosine_mean"] for row in rows],
            yerr=[row["direction_cosine_sem"] for row in rows],
            capsize=2,
            linewidth=1.4,
            markersize=4,
            label=rf"$r={radius}$",
            **style,
        )
        axes[2].plot(
            x,
            np.asarray([row["modeled_100_update_shots"] for row in rows]) / 1e6,
            linewidth=1.4,
            markersize=4,
            label=rf"$r={radius}$",
            **style,
        )

    axes[0].set_title("(a) Metric error")
    axes[0].set_ylabel(r"$\|F_{\rm blk}^{(r,k_S)}-F^{\rm SLD}\|_{\rm op}/\|F^{\rm SLD}\|_{\rm op}$")
    axes[0].set_ylim(bottom=0)
    axes[1].set_title("(b) Update agreement")
    axes[1].set_ylabel("Cosine with full-SLD direction")
    axes[1].set_ylim(0.94, 1.005)
    axes[2].set_title("(c) Modeled acquisition cost")
    axes[2].set_ylabel("100-update state preparations (millions)")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel(r"Score cutoff $k_S$")
        ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        frameon=False,
    )
    fig.suptitle(rf"Six qubits, depth four, noise rate $\eta={noise:g}$", y=0.99, fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.86, bottom=0.27, wspace=0.38)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-wires", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.005)
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--radii", default="0,1,2")
    parser.add_argument("--cutoffs", default="1,2,3")
    parser.add_argument("--mu", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--refresh-period", type=int, default=10)
    parser.add_argument("--shots-per-setting", type=int, default=1000)
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument("--out-dir", default="small6q_rk_ablation_results")
    args = parser.parse_args()

    if args.n_wires > 6:
        raise SystemExit("This exact dense ablation is intended for n<=6.")
    seeds = parse_ints(args.seeds)
    radii = parse_ints(args.radii)
    cutoffs = parse_ints(args.cutoffs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gates = bench.MIXED.build_hea_gates(args.n_wires, args.depth, "chain")
    p_qubits = bench.parameter_qubits(gates)
    p = len(p_qubits)
    hamiltonian = bench.LOCAL.heisenberg_matrix(bench.MIXED, args.n_wires)
    n_refreshes = (args.steps - 1) // args.refresh_period + 1
    gradient_settings = 2 * p

    settings: dict[tuple[int, str], tuple[int, int, int, int]] = {}
    for radius in radii:
        for cutoff_label, cutoff in [(str(value), value) for value in cutoffs] + [("full", None)]:
            a_count, b_count, metric_count = independent_block_settings(
                n=args.n_wires,
                depth=args.depth,
                radius=radius,
                k=cutoff,
            )
            modeled_shots = args.shots_per_setting * (
                args.steps * gradient_settings + n_refreshes * metric_count
            )
            settings[(radius, cutoff_label)] = (
                a_count,
                b_count,
                metric_count,
                modeled_shots,
            )

    raw: list[dict] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        theta = rng.uniform(-args.theta_scale, args.theta_scale, size=p)
        rho = bench.MIXED.simulate_rho(
            args.n_wires,
            gates,
            theta,
            lmin=args.noise,
            noise_model="local_complete",
            noise_scope="gate_local",
        )
        tangents = bench.MIXED.exact_tangents_param_shift(
            args.n_wires,
            gates,
            theta,
            lmin=args.noise,
            noise_model="local_complete",
            noise_scope="gate_local",
        )
        gradient = bench.LOCAL.gradient_from_tangents(hamiltonian, tangents)
        full_sld = bench.MIXED.sld_qfim_exact(
            rho, tangents, denom_cutoff=args.denom_cutoff
        )
        reference_direction = bench.regularized_direction(full_sld, gradient, args.mu)

        for radius in radii:
            exact_local = block_local_score_metric(
                rho,
                tangents,
                p_qubits,
                n=args.n_wires,
                radius=radius,
                k=None,
                denom_cutoff=args.denom_cutoff,
            )
            metric_by_label = {"full": exact_local}
            for cutoff in cutoffs:
                metric_by_label[str(cutoff)] = block_local_score_metric(
                    rho,
                    tangents,
                    p_qubits,
                    n=args.n_wires,
                    radius=radius,
                    k=cutoff,
                    denom_cutoff=args.denom_cutoff,
                )

            max_window = max(
                min(args.n_wires - 1, q + radius) - max(0, q - radius) + 1
                for q in range(args.n_wires)
            )
            complete_label = str(max_window) if max_window in cutoffs else None
            if complete_label is not None:
                recovery_error = bench.rel_norm(
                    metric_by_label[complete_label], exact_local, 2
                )
                if recovery_error > 1e-7:
                    raise RuntimeError(
                        f"Complete-score recovery failed for r={radius}: {recovery_error}"
                    )

            for cutoff_order, cutoff_label in enumerate(
                [str(value) for value in cutoffs] + ["full"], start=1
            ):
                metric = metric_by_label[cutoff_label]
                direction = bench.regularized_direction(metric, gradient, args.mu)
                a_count, b_count, metric_count, modeled_shots = settings[
                    (radius, cutoff_label)
                ]
                raw.append(
                    {
                        "seed": seed,
                        "noise": args.noise,
                        "radius": radius,
                        "cutoff_label": cutoff_label,
                        "cutoff_order": cutoff_order,
                        "relative_operator_error": bench.rel_norm(metric, full_sld, 2),
                        "relative_frobenius_error": bench.rel_norm(
                            metric, full_sld, "fro"
                        ),
                        "direction_cosine": bench.cosine(direction, reference_direction),
                        "A_settings": a_count,
                        "B_settings": b_count,
                        "metric_settings_per_refresh": metric_count,
                        "modeled_100_update_shots": modeled_shots,
                    }
                )
        print(f"completed seed={seed}", flush=True)

    summary = aggregate(raw)
    write_csv(out_dir / "raw_records.csv", raw)
    write_csv(out_dir / "summary.csv", summary)
    (out_dir / "raw_records.json").write_text(json.dumps(raw, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    metadata = {
        **vars(args),
        "seeds": seeds,
        "radii": radii,
        "cutoffs": cutoffs,
        "finite_shots": False,
        "metric_reference": "exact global mixed-state SLD-QFIM",
        "full_score_label": "exact reduced-state SLD block",
        "resource_model": (
            "greedy target-aware product-Pauli cover; independent parameter blocks; "
            "uniform shots per setting"
        ),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    plot(summary, out_dir / "radius_score_ablation", args.noise)
    print(f"Wrote results to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
