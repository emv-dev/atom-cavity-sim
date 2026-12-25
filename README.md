# atom-cavity-sim

[![CI](https://github.com/emv-dev/atom-cavity-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/emv-dev/atom-cavity-sim/actions/workflows/ci.yml)

Open quantum system simulation of **N three-level atoms coupled to a driven, lossy optical
cavity**, written with [QuTiP](https://qutip.org). I built it during my PhD in experimental
atomic physics at MIT to study how the light leaking out of a cavity depends on the
collective spin state of the atoms inside it.

![A drive of strength Λ enters a cavity holding N atoms; photons leak out at rate κ. Each atom's two ground states couple to one excited state through the cavity mode, with couplings g cos ωt and g sin ωt](docs/level_diagram.png)

## The model

Each atom has two ground states `|u>` and `|d>` and an excited state `|e>`. Both transitions
couple to the same cavity mode `a`, with a coupling that rotates between them at frequency ω,
and a weak laser drives the cavity. In the interaction picture

```
H(t) = g cos(ωt) (a ν† + h.c.)  -  i g sin(ωt) (a μ† - h.c.)  +  Λ (e^{iδt} a + h.c.)
```

with collective operators `ν = Σ_j |u><e|_j` and `μ = Σ_j |d><e|_j`. Photons leave the cavity
at rate κ and excited atoms decay into `|u>` at rate Γ; both are Lindblad collapse operators, and the master
equation is integrated with `qutip.mesolve`. The cavity is truncated at two photons, which is
plenty for the weak drive used here.

**Units.** Everything is measured in units of the cavity decay rate: κ = 1, `g = 3.7` means
g = 3.7 κ, and times are in 1/κ. `Parameters.from_rates(kappa, ...)` converts rates given in
physical units.

The headline output is the steady-state intracavity photon number (the mean of ⟨a†a⟩ after
three cavity lifetimes). With `keep_traces=True` you also get the time traces of the
collective spin, its second moments, and the von Neumann entropy:

![Photon number rising to a steady state with fast oscillations at the rotation frequency, while the collective spin slowly decays and the entropy grows](docs/traces.png)

Sweeping the drive detuning gives the cavity's transmission spectrum with the atoms inside:

![Intracavity photon number against drive detuning for four atoms](docs/sweep_N4.png)

## Install

```bash
pip install -e ".[dev]"
```

## Usage

One simulation (any parameter left out uses the defaults in `Parameters`):

```bash
atom-cavity run -d 0.0 -N 4 -g 3.7 --gamma 0.36 --omega 10 --drive 0.1 -o run.csv
```

A parallel sweep over the drive detuning, with a plot:

```bash
atom-cavity sweep --detuning-range -12 1 131 -N 4 --spin y -o sweep.csv --workers 8 --plot
```

`--spin` sets the initial state with one letter per atom (`u`, `d`, `x`, `y`), or a single
letter for all of them, so `--spin udud` prepares alternating up and down spins.
`--cooperativity C` sets g from C = 4g²/(κΓ) instead of giving `-g`.

From Python:

```python
from atom_cavity import Parameters, simulate

result = simulate(Parameters(n_atoms=2, detuning=-0.5), keep_traces=True)
result.photon_number  # steady-state ⟨a†a⟩
result.traces["sz"]  # ⟨S_z⟩(t); also "t", "sx", "sy", "photons", "entropy", ...
result.to_row()  # flat dict of parameters and output, as written to CSV
```

## Layout

| Path | What it is |
| --- | --- |
| `atom_cavity/simulation.py` | `Parameters`, operators, Hamiltonian, collapse operators and the solve |
| `atom_cavity/cli.py` | `run` and parallel `sweep` commands |
| `docs/make_figures.py` | Regenerates the figures in this README |
| `notebooks/` | Original exploratory notebooks for one, two and many atoms (QuTiP 4 API) |
| `examples/sweep_N4_spin_y.csv` | A sweep saved by the original scripts, kept as a regression reference |
| `tests/` | Physics, regression and CLI tests |

## Tests

```bash
pytest -q
```

The tests check the operator algebra, compare an empty driven cavity with its analytic
coherent state, check that traces stay physical, and confirm that this version reproduces a
photon number saved by the original QuTiP 4 scripts to six significant figures. (Those
scripts measured time in units of 2π/(10κ), which is what `LEGACY_TIME_UNIT` converts.)
