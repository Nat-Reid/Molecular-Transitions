# Molecular-Transitions

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Run (vacuum, the default)

Run every command from the repo root. Results are written to `outputs/vacuum/`.

This first set of commands runs the full atom NEB. Some initial paths might not converge, if that is the case, just close out the animation and all paths wil be saved.

The next script will plot the resulting paths along with their corresponding time minimized discrete OM action from [Lee et al](https://arxiv.org/abs/1610.02652)
```bash
# Full-coordinate NEB paths -> outputs/vacuum/initial_paths, relaxed_paths
python experiments/relax_paths.py
python experiments/plot_relaxed_paths.py      # relaxed_paths_om_action.png
```

The same method is run in the coarse variables using a finite difference approximation of torsion taken from the precomputed potential energy surface stored in `Z_vacuum.txt`. Here the OM action is calculated using individually relaxed images at each point in a path and is non-physical
```bash
# Coarse (phi, psi) string paths -> outputs/vacuum/coarse_relaxed_paths
python experiments/relax_coarse_MSM.py
python experiments/plot_coarse_relaxed_paths.py   # coarse_relaxed_paths_om_action.png
```

For comparison to actual dynamics, a long langevin integration can be run which records transition paths and plots them. A run of 1e8 steps observed about 60 transitions and took an hour to run on my machine.
```bash
# Long Langevin run: <name> <n_steps>; --plot is required
python experiments/long_integration.py run1 1e8 --plot   # run1_transitions.{dcd,txt}
```

Notes:
- `relax_paths.py` and `relax_coarse_MSM.py` relax the paths and animate in a plot window. Paths are saved only after you close it.
- To use implicit solvent, prefix any command with `ADP_SOLVENT=implicit`. Results then go to `outputs/implicit/`.
