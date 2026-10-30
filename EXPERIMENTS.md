# Experiment-to-code map

Only the scripts in the first two tables are intended as user-facing entry
points. The remaining files are shared implementation modules used by those
entry points.

## Submitted-paper experiments

| Result | Entry point |
|---|---|
| Population metric quality | `experiments/paper/small6q_approximation_quality.py` |
| Radius and score hierarchy | `experiments/paper/small6q_rk_ablation.py` |
| Nonuniform Pauli rates | `experiments/paper/small6q_anisotropic_noise_sweep.py` |
| Heisenberg noise-strength control | `experiments/paper/run_heisenberg_noise_sweep.py` |
| TFIM control | `experiments/paper/run_tfim_control.py` |
| 12-qubit Heisenberg benchmark | `experiments/paper/run_12q_heisenberg.py` |
| 16-qubit Heisenberg follow-up | `experiments/paper/run_16q_heisenberg.py` |
| Finite-shot aggregation and plots | `experiments/paper/plot_finite_shot_results.py` |

## Follow-up analyses

| Result | Entry point |
|---|---|
| SLD/local-HS population ablation | `experiments/followup/small6q_sld_local_hs_ablation.py` |
| SLD/local-HS finite-shot ablation | `experiments/followup/run_sld_local_hs_finite_ablation.py`, `experiments/followup/aggregate_sld_local_hs_finite_ablation.py` |
| All-to-all score-space ablation | `experiments/followup/small6q_alltoall_score_ablation.py` |
| Finite-shot metric fidelity | `experiments/followup/finite_shot_metric_fidelity_6q.py` |
| Curvature diagnostic | `experiments/followup/small6q_curvature_diagnostic.py`, `experiments/followup/run_small6q_curvature_refreshes.py`, `experiments/followup/aggregate_small6q_curvature_refreshes.py` |

## Shared implementation files

The main entry points import the following files. They are not additional
experiments:

- `experiments/shared/experiment_models.py`
- `experiments/shared/small6q_finite_shot_runner.py`
- `experiments/shared/fast16q_finite_shot_runner.py`
- `experiments/shared/small6q_no_shadow_metric_benchmark.py`
- `experiments/shared/small6q_100iter_cumulative.py`
- `experiments/shared/small6q_anisotropic_noise_check.py`
- `experiments/shared/block_local_diagnostics.py`

Reusable metric, noise, and Pauli utilities are collected in
`qng_modular/`, including the dense mixed-state SLD routines in
`qng_modular/mixed_sld.py`.

The 6- and 12-qubit runner uses Qiskit Aer shot simulation with gate-local
Pauli--Lindblad noise. The 16-qubit follow-up samples Pauli-noise trajectories
and draws finite-shot estimators from the resulting Pauli moments. Parameter
derivatives use the parameter-shift rule in both cases.

Confidence bands produced by `plot_finite_shot_results.py` are pointwise
two-sided 95% Student-t intervals over independent seeds. The shot-budget
panel is restricted to the largest cumulative executed-shot budget reached by
every displayed method.
