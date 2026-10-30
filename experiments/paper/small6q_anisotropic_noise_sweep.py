from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import concurrent.futures
import csv
import json
import math
import sys
import time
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

import small6q_anisotropic_noise_check as aniso
import small6q_approximation_quality as aq
import small6q_no_shadow_metric_benchmark as bench
import small6q_rk_ablation as rk

METHODS = ("local_sld", "wa_qng", "koczor_hs")
EIGENVALUE_KEYS = ("localization_min_eigenvalue", "score_min_eigenvalue")


def parse_ints(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def parse_floats(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sem(values: list[float]) -> float:
    return float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0


PROFILE_KINDS = ("random", "heavy_tail", "z_biased", "spatial")


def make_profile(kind: str, n: int, mean_rate: float, seed: int) -> dict[tuple[str, ...], float]:

    if kind == "random":
        return aniso.random_rate_profile(n, mean_rate, seed)
    rng = np.random.default_rng(seed)
    letter_weight = {"X": 1.0, "Y": 1.0, "Z": 10.0}
    rates: dict[tuple[str, ...], float] = {}

    def group(labels: list[tuple[str, ...]], site_scale: float = 1.0) -> None:
        if kind == "heavy_tail":
            multipliers = rng.lognormal(0.0, 1.0, size=len(labels))
        elif kind == "z_biased":
            multipliers = np.array(
                [np.prod([letter_weight[c] for c in label if c != "I"]) for label in labels]
            )
        elif kind == "spatial":
            multipliers = np.ones(len(labels))
        else:
            raise ValueError(f"unknown profile kind {kind!r}")
        multipliers = multipliers / float(np.mean(multipliers))
        for label, multiplier in zip(labels, multipliers):
            rates[label] = float(mean_rate * site_scale * multiplier)

    for q in range(n):
        labels = [bench.MIXED.one_qubit_pauli_label(n, q, axis) for axis in ("X", "Y", "Z")]
        group(labels, site_scale=(1.75 if q % 2 == 0 else 0.25) if kind == "spatial" else 1.0)
    for q in range(n - 1):
        labels = []
        for left in ("X", "Y", "Z"):
            for right in ("X", "Y", "Z"):
                label = ["I"] * n
                label[q], label[q + 1] = left, right
                labels.append(tuple(label))
        group(labels)
    return rates


def run_trial(job: dict) -> dict:

    n, depth, mu = job["n"], job["depth"], job["mu"]
    cutoff = job["denom_cutoff"]
    gates = bench.MIXED.build_hea_gates(n, depth, "chain")
    parameter_qubits = bench.parameter_qubits(gates)
    hamiltonian = bench.LOCAL.heisenberg_matrix(bench.MIXED, n)
    terms = bench.heisenberg_terms(n)

    rates = make_profile(job.get("profile_kind", "random"), n, job["rate"], job["profile_seed"])
    theta = np.random.default_rng(job["parameter_seed"]).uniform(
        -job["theta_scale"], job["theta_scale"], size=len(parameter_qubits)
    )
    rho = aniso.simulate_rho(n, gates, theta, rates)
    tangents = aniso.exact_tangents(n, gates, theta, rates)
    gradient = bench.LOCAL.gradient_from_tangents(hamiltonian, tangents)
    full_sld = bench.MIXED.sld_qfim_exact(rho, tangents, denom_cutoff=cutoff)
    reference_direction = bench.regularized_direction(full_sld, gradient, mu)

    base = {
        "noise": job["rate"],
        "profile_seed": job["profile_seed"],
        "parameter_seed": job["parameter_seed"],
    }
    baselines = {
        "local_sld": bench.local_sld_block_metric(
            rho, tangents, parameter_qubits, n=n, radius=1, denom_cutoff=cutoff
        ),
        "wa_qng": bench.wa_qng_metric(rho, tangents, terms, n=n),
        "koczor_hs": bench.hs_metric(tangents),
    }
    baseline_rows = []
    for method in METHODS:
        metric = baselines[method]
        direction = bench.regularized_direction(metric, gradient, mu)
        baseline_rows.append(
            {
                **base,
                "method": method,
                "rel_op": bench.rel_norm(metric, full_sld, 2),
                "direction_cos": bench.cosine(direction, reference_direction),
            }
        )

    hierarchy_rows = []
    if job["hierarchy"]:
        global_bd = aq.block_diagonal_reference(full_sld, parameter_qubits, n)
        full_norm = max(np.linalg.norm(full_sld, ord=2), 1e-14)
        cross_error = float(np.linalg.norm(full_sld - global_bd, ord=2) / full_norm)
        for radius in job["radii"]:
            exact_local = rk.block_local_score_metric(
                rho, tangents, parameter_qubits, n=n, radius=radius, k=None, denom_cutoff=cutoff
            )
            exact_local_direction = bench.regularized_direction(exact_local, gradient, mu)
            localization_difference = global_bd - exact_local
            localization_error = float(np.linalg.norm(localization_difference, ord=2) / full_norm)
            localization_min = float(
                np.min(np.linalg.eigvalsh(0.5 * (localization_difference + localization_difference.T)))
            )
            metrics = {"full": exact_local}
            for value in job["cutoffs"]:
                metrics[str(value)] = rk.block_local_score_metric(
                    rho, tangents, parameter_qubits, n=n, radius=radius, k=value, denom_cutoff=cutoff
                )
            labels = [str(value) for value in job["cutoffs"]] + ["full"]
            for order, label in enumerate(labels, start=1):
                metric = metrics[label]
                score_difference = exact_local - metric
                score_min = float(
                    np.min(np.linalg.eigvalsh(0.5 * (score_difference + score_difference.T)))
                )
                direction = bench.regularized_direction(metric, gradient, mu)
                a_settings, b_settings, total_settings = job["setting_counts"][(radius, label)]
                hierarchy_rows.append(
                    {
                        "profile_seed": job["profile_seed"],
                        "seed": job["parameter_seed"],
                        "radius": radius,
                        "cutoff_label": label,
                        "cutoff_order": order,
                        "cross_block_error": cross_error,
                        "localization_error": localization_error,
                        "score_error": float(np.linalg.norm(score_difference, ord=2) / full_norm),
                        "total_error": aq.relative_norm(metric, full_sld, full_sld),
                        "direction_cosine": bench.cosine(direction, reference_direction),
                        "direction_cosine_to_exact_local": bench.cosine(direction, exact_local_direction),
                        "localization_min_eigenvalue": localization_min,
                        "score_min_eigenvalue": score_min,
                        "A_settings": a_settings,
                        "B_settings": b_settings,
                        "metric_settings_per_refresh": total_settings,
                    }
                )
    return {"baseline": baseline_rows, "hierarchy": hierarchy_rows}


def summarize_baseline(rows: list[dict]) -> tuple[list[dict], list[dict]]:

    by_theta: dict[tuple, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    by_profile: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        by_theta[(row["method"], row["noise"])][row["parameter_seed"]].append(row)
        by_profile[(row["method"], row["noise"], row["profile_seed"])].append(row)

    summary = []
    for (method, noise), thetas in sorted(by_theta.items(), key=lambda item: (item[0][1], item[0][0])):
        per_theta = {
            key: [float(np.mean([r[key] for r in group])) for _t, group in sorted(thetas.items())]
            for key in ("rel_op", "direction_cos")
        }
        profile_means = {
            key: [
                float(np.mean([r[key] for r in group]))
                for (m, x, _p), group in by_profile.items()
                if m == method and x == noise
            ]
            for key in ("rel_op", "direction_cos")
        }
        summary.append(
            {
                "method": method,
                "noise": noise,
                "n_theta": len(thetas),
                "n_profiles": len({r["profile_seed"] for g in thetas.values() for r in g}),
                "rel_op_mean": float(np.mean(per_theta["rel_op"])),
                "rel_op_sem": sem(per_theta["rel_op"]),
                "rel_op_profile_min": min(profile_means["rel_op"]),
                "rel_op_profile_max": max(profile_means["rel_op"]),
                "direction_cos_mean": float(np.mean(per_theta["direction_cos"])),
                "direction_cos_sem": sem(per_theta["direction_cos"]),
                "direction_cos_profile_min": min(profile_means["direction_cos"]),
                "direction_cos_profile_max": max(profile_means["direction_cos"]),
            }
        )
    per_profile = [
        {
            "method": method,
            "noise": noise,
            "profile_seed": profile,
            "n_theta": len(group),
            "rel_op_mean": float(np.mean([r["rel_op"] for r in group])),
            "direction_cos_mean": float(np.mean([r["direction_cos"] for r in group])),
        }
        for (method, noise, profile), group in sorted(
            by_profile.items(), key=lambda item: (item[0][1], item[0][0], item[0][2])
        )
    ]
    return summary, per_profile


def summarize_hierarchy(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    numeric = (
        "cross_block_error",
        "localization_error",
        "score_error",
        "total_error",
        "direction_cosine",
        "direction_cosine_to_exact_local",
    )
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["seed"], row["radius"], row["cutoff_label"])].append(row)
    averaged = []
    for (_seed, _radius, _label), group in grouped.items():
        item = dict(group[0])
        for key in numeric:
            item[key] = float(np.mean([r[key] for r in group]))
        for key in EIGENVALUE_KEYS:
            item[key] = float(np.min([r[key] for r in group]))
        averaged.append(item)
    summary = aq.aggregate(averaged)

    per_profile_groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        per_profile_groups[(row["profile_seed"], row["radius"], row["cutoff_label"])].append(row)
    per_profile = [
        {
            "profile_seed": profile,
            "radius": radius,
            "cutoff_label": label,
            "n_theta": len(group),
            **{key: float(np.mean([r[key] for r in group])) for key in numeric},
        }
        for (profile, radius, label), group in sorted(per_profile_groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2]))
    ]
    return summary, per_profile


def render(out: Path, hierarchy_rate: float, have_hierarchy: bool) -> None:
    baseline_path = out / "baseline_summary.csv"
    for monochrome in (False, True):
        aq.plot_baseline_comparison(
            baseline_path,
            out / "anisotropic_baseline_approximation_quality",
            monochrome=monochrome,
            xlabel=r"Mean noise rate $\bar\eta$",
        )
    if have_hierarchy:
        summary = json.loads((out / "hierarchy_summary.json").read_text())
        title = rf"Random noise profiles: $n=6$, $d=4$, $\bar\eta={hierarchy_rate:g}$"
        for monochrome in (False, True):
            aq.plot(
                summary,
                out / "anisotropic_locality_score_hierarchy",
                hierarchy_rate,
                monochrome=monochrome,
                title=title,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-wires", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--rates", default="0,0.0005,0.001,0.002,0.005", help="mean rates for the baseline sweep")
    parser.add_argument("--profile-seeds", default="101,202,303")
    parser.add_argument("--parameter-seeds", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--hierarchy-rate", type=float, default=0.005, help="mean rate of the hierarchy study; negative skips it")
    parser.add_argument("--radii", default="0,1,2")
    parser.add_argument("--cutoffs", default="1,2,3")
    parser.add_argument("--mu", type=float, default=0.1)
    parser.add_argument("--theta-scale", type=float, default=0.35)
    parser.add_argument("--denom-cutoff", type=float, default=1e-12)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", default="small6q_anisotropic_noise_results")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.n_wires > 6:
        raise SystemExit("The exact dense reference is restricted to n <= 6.")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rates = parse_floats(args.rates)
    profile_seeds = parse_ints(args.profile_seeds)
    parameter_seeds = parse_ints(args.parameter_seeds)
    radii = parse_ints(args.radii)
    cutoffs = parse_ints(args.cutoffs)
    do_hierarchy = args.hierarchy_rate >= 0
    if do_hierarchy and not any(math.isclose(args.hierarchy_rate, r) for r in rates):
        rates.append(args.hierarchy_rate)

    if args.plot_only:
        render(out, args.hierarchy_rate, (out / "hierarchy_summary.json").exists())
        print(f"rendered figures from {out.resolve()}")
        return

    # Checks that the random-profile simulator is the uniform model when the profile is flat and
    # that every profile preserves the total rate on each gate support.
    gates = bench.MIXED.build_hea_gates(args.n_wires, args.depth, "chain")
    parameter_qubits = bench.parameter_qubits(gates)
    theta_check = np.random.default_rng(1).uniform(-args.theta_scale, args.theta_scale, size=len(parameter_qubits))
    used_labels = set()
    for gate in gates:
        used_labels.update(
            bench.MIXED.local_noise_labels(args.n_wires, gate.qubits, noise_scope="gate_local", noise_model="local_complete")
        )
    eta_check = 0.005
    flat = {label: eta_check for label in used_labels}
    uniform_gap = float(
        np.max(
            np.abs(
                aniso.simulate_rho(args.n_wires, gates, theta_check, flat)
                - bench.MIXED.simulate_rho(
                    args.n_wires, gates, theta_check, lmin=eta_check,
                    noise_model="local_complete", noise_scope="gate_local",
                )
            )
        )
    )
    total_rate_gap = 0.0
    profile_ranges = {}
    for seed in profile_seeds:
        profile = aniso.random_rate_profile(args.n_wires, eta_check, seed)
        for q in range(args.n_wires - 1):
            labels = bench.MIXED.local_noise_labels(
                args.n_wires, (q, q + 1), noise_scope="gate_local", noise_model="local_complete"
            )
            total_rate_gap = max(total_rate_gap, abs(sum(profile[label] for label in labels) - eta_check * len(labels)))
        profile_ranges[str(seed)] = {
            "min_over_mean": float(min(profile.values()) / eta_check),
            "max_over_mean": float(max(profile.values()) / eta_check),
        }
    print(f"check: flat profile vs uniform channel, max |drho| = {uniform_gap:.2e}; "
          f"total-rate gap per support = {total_rate_gap:.2e}", flush=True)
    if uniform_gap > 1e-12 or total_rate_gap > 1e-12:
        raise SystemExit("random-profile simulator failed its consistency checks")

    setting_counts = {
        (radius, label): rk.independent_block_settings(
            n=args.n_wires, depth=args.depth, radius=radius, k=cutoff
        )
        for radius in radii
        for label, cutoff in [(str(v), v) for v in cutoffs] + [("full", None)]
    }
    jobs = []
    for rate in rates:
        # At zero noise every profile is the same channel, so one profile is enough.
        for profile_seed in (profile_seeds[:1] if rate == 0 else profile_seeds):
            for parameter_seed in parameter_seeds:
                jobs.append(
                    {
                        "n": args.n_wires, "depth": args.depth, "mu": args.mu,
                        "denom_cutoff": args.denom_cutoff, "theta_scale": args.theta_scale,
                        "rate": rate, "profile_seed": profile_seed, "parameter_seed": parameter_seed,
                        "hierarchy": do_hierarchy and math.isclose(rate, args.hierarchy_rate),
                        "radii": radii, "cutoffs": cutoffs, "setting_counts": setting_counts,
                    }
                )
    print(f"{len(jobs)} trials on {args.workers} workers", flush=True)

    baseline_rows: list[dict] = []
    hierarchy_rows: list[dict] = []
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_trial, job): job for job in jobs}
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            result = future.result()
            baseline_rows.extend(result["baseline"])
            hierarchy_rows.extend(result["hierarchy"])
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} trials done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    baseline_rows.sort(key=lambda r: (r["noise"], r["profile_seed"], r["parameter_seed"], r["method"]))
    baseline_summary, baseline_by_profile = summarize_baseline(baseline_rows)
    write_csv(out / "baseline_records.csv", baseline_rows)
    write_csv(out / "baseline_summary.csv", baseline_summary)
    write_csv(out / "baseline_by_profile.csv", baseline_by_profile)

    metadata = {
        "n_wires": args.n_wires,
        "depth": args.depth,
        "rates": rates,
        "profile_seeds": profile_seeds,
        "parameter_seeds": parameter_seeds,
        "mu": args.mu,
        "theta_scale": args.theta_scale,
        "radii": radii,
        "cutoffs": cutoffs,
        "hierarchy_rate": args.hierarchy_rate if do_hierarchy else None,
        "finite_shots": False,
        "rate_design": "independent uniform multipliers in [0.25,1.75], normalized to preserve total one-body and edge rates",
        "zero_rate_profiles": "one profile only (all profiles are the same noiseless channel)",
        "error_bars": "SEM over parameter seeds of the profile-averaged value",
        "check_flat_profile_vs_uniform_max_abs": uniform_gap,
        "check_total_rate_per_support_max_abs": total_rate_gap,
        "profile_rate_range_over_mean": profile_ranges,
        "reference": "exact global mixed-state SLD-QFIM",
        "normalization": "hierarchy residual operator norms divided by ||F_SLD||_op",
    }
    if do_hierarchy:
        hierarchy_rows.sort(key=lambda r: (r["profile_seed"], r["seed"], r["radius"], r["cutoff_order"]))
        hierarchy_summary, hierarchy_by_profile = summarize_hierarchy(hierarchy_rows)
        write_csv(out / "hierarchy_records.csv", hierarchy_rows)
        write_csv(out / "hierarchy_summary.csv", hierarchy_summary)
        (out / "hierarchy_summary.json").write_text(json.dumps(hierarchy_summary, indent=2))
        write_csv(out / "hierarchy_by_profile.csv", hierarchy_by_profile)
        metadata["min_localization_eigenvalue_all_trials"] = min(r["localization_min_eigenvalue"] for r in hierarchy_rows)
        metadata["min_score_eigenvalue_all_trials"] = min(r["score_min_eigenvalue"] for r in hierarchy_rows)
    (out / "sweep_metadata.json").write_text(json.dumps(metadata, indent=2))

    render(out, args.hierarchy_rate, do_hierarchy)

    print("\nbaseline vs full SLD (mean +/- SEM over parameter seeds):")
    for row in baseline_summary:
        print(
            f"  rate={row['noise']:<7g} {row['method']:<10} "
            f"rel_op={row['rel_op_mean']:.4f} +/- {row['rel_op_sem']:.4f} "
            f"[profiles {row['rel_op_profile_min']:.4f}-{row['rel_op_profile_max']:.4f}]  "
            f"cos={row['direction_cos_mean']:.4f} +/- {row['direction_cos_sem']:.4f}"
        )
    print(f"\nwrote outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
