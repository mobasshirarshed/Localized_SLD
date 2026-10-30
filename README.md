# Block-local SLD quantum natural gradient

Code for the population and finite-shot experiments in the paper. Entry
points are in `experiments/paper/` and `experiments/followup/`. Their shared
experiment code is in `experiments/shared/`, while reusable numerical
utilities are in `qng_modular/`.

## Setup

We used Python 3.13 with the package versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/smoke_test.py
```

The dense population calculations are intended for the six-qubit examples.
The 12- and 16-qubit runs are substantially more expensive and are best run
on a multicore machine.

## Finite-shot experiments

The following commands run the configurations used for the 12-qubit study
and the 16-qubit follow-up. Every method and seed is stored separately.

```bash
python experiments/paper/run_12q_heisenberg.py --out-dir results_12q
python experiments/paper/run_16q_heisenberg.py --workers 4 --out-dir results_16q
```

For a quick check, use one seed and no optimization steps:

```bash
python experiments/paper/run_12q_heisenberg.py \
  --seeds 1 --steps 0 --methods sgd --out-dir results_12q_smoke
python experiments/paper/run_16q_heisenberg.py \
  --seeds 2 --steps 0 --methods sgd --out-dir results_16q_smoke
```

Each wrapper generates the summary CSV files and the iteration and matched-shot
plots after all requested runs finish. Existing results can be replotted with:

```bash
python experiments/paper/plot_finite_shot_results.py results_12q
python experiments/paper/plot_finite_shot_results.py results_16q
```

The 12-qubit experiments use shot-based Qiskit Aer simulation. For the
16-qubit study, we sample Pauli-noise trajectories and draw the finite-shot
estimators from the resulting Pauli moments. This avoids simulating every
measurement shot separately. Both implementations use the same
Pauli--Lindblad model, parameter-shift derivatives, and circuit-shot
accounting.

## Population studies and ablations

See `EXPERIMENTS.md` for the entry point corresponding to each result.

## Shot accounting

One circuit shot denotes one state preparation and measurement. Each state
preparation in a two-copy overlap measurement is counted separately.
Cumulative budgets include energy, gradient, and metric measurements. At a
block-local metric refresh, the shifted response measurements are also used
for the gradient, so a second gradient batch is not counted.

Each output JSON records the command-line configuration and random seed. The
16-qubit runner also writes a checkpoint after every iteration and resumes
when the same output directory is used again.
