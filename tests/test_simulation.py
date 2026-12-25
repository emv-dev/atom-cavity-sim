from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import qutip

from atom_cavity import (
    LEGACY_TIME_UNIT,
    Parameters,
    build_operators,
    coupling_from_cooperativity,
    initial_spin_state,
    simulate,
)
from atom_cavity.cli import main

EXAMPLE = Path(__file__).parent.parent / "examples" / "sweep_N4_spin_y.csv"


def test_spin_state_letters():
    assert initial_spin_state("u", 2).shape == (9, 1)
    assert initial_spin_state("ud", 2).norm() == pytest.approx(1)
    assert initial_spin_state("y", 3) == initial_spin_state("yyy", 3)
    with pytest.raises(ValueError):
        initial_spin_state("uq", 2)
    with pytest.raises(ValueError):
        initial_spin_state("ud", 3)


def test_operators_have_the_expected_algebra():
    ops = build_operators(n_atoms=2, max_photons=2)
    # Collective spin of two spin-1/2s: [Sx, Sy] = i Sz.
    assert (ops.sx * ops.sy - ops.sy * ops.sx - 1j * ops.sz).norm() == pytest.approx(0, abs=1e-12)
    up_up = qutip.tensor(initial_spin_state("uu", 2), qutip.basis(3, 0))
    assert qutip.expect(ops.sz, up_up) == pytest.approx(1.0)
    one_photon = qutip.tensor(initial_spin_state("dd", 2), qutip.basis(3, 1))
    assert qutip.expect(ops.a.dag() * ops.a, one_photon) == pytest.approx(1.0)


def test_cooperativity_and_unit_conversion():
    g = coupling_from_cooperativity(20, gamma=0.36)
    assert Parameters(g=g, gamma=0.36).cooperativity == pytest.approx(20)
    kappa = 2 * np.pi * 80e3  # rad/s
    p = Parameters.from_rates(
        kappa, g=3.7 * kappa, gamma=0.36 * kappa, detuning=-kappa, duration=10 / kappa, n_atoms=2
    )
    assert (p.g, p.gamma, p.detuning, p.duration, p.n_atoms) == pytest.approx((3.7, 0.36, -1.0, 10.0, 2))


@pytest.mark.parametrize("delta", [0.0, 0.5, -1.0])
def test_empty_cavity_matches_coherent_state(delta):
    """With g = 0 the cavity holds a coherent state with |alpha|^2 = drive^2 / (1/4 + delta^2)."""
    result = simulate(
        Parameters(n_atoms=1, g=0.0, detuning=delta, duration=200 * LEGACY_TIME_UNIT, steps=400)
    )
    assert result.photon_number == pytest.approx(0.1**2 / (0.25 + delta**2), rel=0.03)


def test_traces_are_physical():
    result = simulate(Parameters(n_atoms=1, detuning=0.2, duration=20 * LEGACY_TIME_UNIT), keep_traces=True)
    traces = result.traces
    assert np.all(traces["photons"] >= -1e-9)
    assert np.all(np.abs(traces["sz"]) <= 0.5 + 1e-9)
    assert traces["entropy"][0] == pytest.approx(0, abs=1e-9)
    assert len(traces["t"]) == len(traces["sx^2"]) == 100


def test_reproduces_original_qutip4_results():
    """This version matches a photon number saved by the original QuTiP 4 scripts."""
    row = pd.read_csv(EXAMPLE).iloc[0]
    params = Parameters(
        n_atoms=int(row.N),
        g=row.g,
        gamma=row.Gamma,
        omega=row.omega,
        drive=row.Lambda,
        detuning=row.detuning,
        duration=row.Tmax * LEGACY_TIME_UNIT,
        spin_state=row.spin_state,
    )
    assert simulate(params).photon_number == pytest.approx(row.intracavity_photon_number, rel=1e-6)


def test_cli_run_and_sweep_write_csv(tmp_path):
    out = tmp_path / "out.csv"
    main(["run", "-d", "0.1", "-N", "1", "-o", str(out)])
    main(["sweep", "--detuning-range", "-1", "1", "3", "--workers", "2", "--plot", "-N", "1", "-o", str(out)])
    table = pd.read_csv(out)
    assert len(table) == 4
    assert {"n_atoms", "g", "detuning", "photon_number"} <= set(table.columns)
    assert out.with_suffix(".png").exists()


def test_cli_cooperativity_sets_g(tmp_path):
    out = tmp_path / "c.csv"
    main(["run", "-d", "0", "-N", "1", "--cooperativity", "20", "--gamma", "0.36", "-T", "5", "-o", str(out)])
    assert pd.read_csv(out).g[0] == pytest.approx(coupling_from_cooperativity(20, 0.36))
