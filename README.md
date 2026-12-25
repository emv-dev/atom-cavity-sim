# atom-cavity-sim

[![CI](https://github.com/emv-dev/atom-cavity-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/emv-dev/atom-cavity-sim/actions/workflows/ci.yml)

Open quantum system simulation of **N three-level atoms coupled to a driven, lossy optical
cavity**, written with [QuTiP](https://qutip.org). I built it during my PhD in experimental
atomic physics at MIT to study how the light leaking out of a cavity depends on the
collective spin state of the atoms inside it.

![Intracavity photon number vs drive detuning for four atoms](docs/sweep_N4.png)

## The model

Each atom has two ground states `|u>`, `|d>` and an excited state `|e>`; the cavity mode is
truncated to three Fock states. In the interaction picture

```
H(t) = g cos(wt) (a nu† + h.c.) - i g sin(wt) (a mu† - h.c.) + Λ (e^{iδt} a + h.c.)
```

with collective operators `nu = Σ_j |u><e|_j` and `mu = Σ_j |d><e|_j`. Cavity decay (κ) and
spontaneous emission (Γ) enter as Lindblad collapse operators, and the master equation is
integrated with `qutip.mesolve`. The output is the steady-state intracavity photon number,
plus optional time traces of the spin moments ⟨S_x⟩, ⟨S_y⟩, ⟨S_z⟩, their squares, and the
von Neumann entropy.

Implementation notes:

- The time dependence is written as a sum of constant operators times scalar coefficients,
  so QuTiP builds the Liouvillian once instead of on every solver step.
- Parameter sweeps run in parallel with a process pool.
- The test suite checks the solver against the analytic coherent state of an empty driven
  cavity, and checks that this QuTiP 5 port reproduces results saved by the original
  QuTiP 4 code to six significant figures.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

One simulation (rates in units of κ):

```bash
atom-cavity run -d 0.0 -N 4 --scale 1 --kappa 1 --gamma 0.36 -g 3.7 --omega 10 --drive 0.1 -o run.csv
```

A parallel sweep over drive detuning, with a plot:

```bash
atom-cavity sweep --detuning-range -12 1 131 -N 4 --scale 1 --kappa 1 --gamma 0.36 \
    -g 3.7 --omega 10 --drive 0.1 --spin y -o sweep.csv --workers 8 --plot
```

`--spin` sets the initial state with one letter per atom (`u`, `d`, `x`, `y`), or a single
letter for all of them, so `--spin udud` prepares alternating up and down spins.

From Python:

```python
from atom_cavity import Parameters, simulate

result = simulate(Parameters(n_atoms=2, detuning=0.0, kappa=1, gamma=0.36, g=3.7,
                             omega=10, drive=0.1, scale=1), keep_traces=True)
result["intracavity_photon_number"], result["sz"]
```

## Layout

| Path | What it is |
| --- | --- |
| `atom_cavity/simulation.py` | Operators, Hamiltonian and master-equation solve |
| `atom_cavity/cli.py` | `run` and parallel `sweep` commands |
| `notebooks/` | Original exploratory notebooks for one, two and many atoms (QuTiP 4 API) |
| `examples/sweep_N4_spin_y.csv` | A saved sweep, used as a regression reference |
| `tests/` | Physics and regression tests |

```bash
pytest -q
```
