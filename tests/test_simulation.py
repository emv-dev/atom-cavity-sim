from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atom_cavity import Parameters, initial_spin_state, simulate
from atom_cavity.cli import main

EXAMPLE = Path(__file__).parent.parent / "examples" / "sweep_N4_spin_y.csv"


def unit_params(**overrides):
    """Parameters in units of kappa, matching examples/sweep_N4_spin_y.csv."""
    base = {"n_atoms": 1, "kappa": 1.0, "gamma": 0.36, "g": 3.7, "omega": 10.0, "drive": 0.1, "scale": 1.0}
    return Parameters(**{"duration": 60, **base, **overrides})


def test_spin_state_letters():
    up = initial_spin_state("u", 2)
    assert up.shape == (9, 1)
    assert initial_spin_state("ud", 2).norm() == pytest.approx(1)
    assert initial_spin_state("y", 3) == initial_spin_state("yyy", 3)
    with pytest.raises(ValueError):
        initial_spin_state("uq", 2)
    with pytest.raises(ValueError):
        initial_spin_state("ud", 3)


@pytest.mark.parametrize("delta", [0.0, 0.5, -1.0])
def test_empty_cavity_matches_coherent_state(delta):
    """With g = 0 the cavity holds a coherent state with |alpha|^2 = L^2 / (k^2/4 + d^2)."""
    result = simulate(unit_params(g=0.0, detuning=delta, duration=200, steps=400))
    expected = 0.1**2 / (0.25 + delta**2)
    assert result["intracavity_photon_number"] == pytest.approx(expected, rel=0.03)


def test_traces_are_physical():
    result = simulate(unit_params(detuning=0.2, duration=20), keep_traces=True)
    assert np.all(result["photons"] >= -1e-9)
    assert np.all(np.abs(result["sz"]) <= 0.5 + 1e-9)
    assert result["entropy"][0] == pytest.approx(0, abs=1e-9)


def test_reproduces_original_qutip4_results():
    """The QuTiP 5 port matches a result saved by the original QuTiP 4 code."""
    row = pd.read_csv(EXAMPLE).iloc[0]
    result = simulate(unit_params(n_atoms=int(row.N), detuning=row.detuning, duration=row.Tmax))
    assert result["intracavity_photon_number"] == pytest.approx(row.intracavity_photon_number, rel=1e-6)


def test_cli_run_and_sweep_write_csv(tmp_path):
    out = tmp_path / "out.csv"
    common = "-N 1 --scale 1 --kappa 1 --gamma 0.36 -g 3.7 --omega 10 --drive 0.1".split()
    main(["run", "-d", "0.1", *common, "-o", str(out)])
    main(["sweep", "--detuning-range", "-1", "1", "3", "--workers", "2", "--plot", *common, "-o", str(out)])
    table = pd.read_csv(out)
    assert len(table) == 4
    assert out.with_suffix(".png").exists()
