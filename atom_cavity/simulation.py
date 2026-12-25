"""Open-system simulation of N three-level atoms coupled to a driven optical cavity.

Each atom has two ground states ``|u>``, ``|d>`` and one excited state ``|e>``.
The cavity is truncated to its lowest three Fock states. In the interaction
picture the Hamiltonian is

    H(t) = g cos(wt) (a nu^dag + h.c.) - i g sin(wt) (a mu^dag - h.c.)
           + Lambda (e^{i delta t} a + h.c.)

where ``nu = sum_j |u><e|_j`` and ``mu = sum_j |d><e|_j``. Cavity decay
(``kappa``) and spontaneous emission (``Gamma``) enter as Lindblad operators,
and the master equation is integrated with QuTiP's ``mesolve``.

All rates are divided by ``scale`` before integrating, so with
``scale=kappa`` (the default) times are in units of the cavity lifetime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import qutip

# Default experimental parameters (angular frequencies, s^-1).
GAMMA_SI = 180e3 / 2 / np.pi
KAPPA_SI = 500e3 / 2 / np.pi
ETA = 20
OMEGA_SI = 10 * KAPPA_SI
LAMBDA_SI = 0.1 * KAPPA_SI


def coupling_from_cooperativity(eta: float, gamma: float, kappa: float) -> float:
    """Single-atom coupling g for a given cooperativity eta = 4 g^2 / (kappa Gamma)."""
    return 2 * np.pi * np.sqrt(4 * eta * gamma * kappa)


G_SI = coupling_from_cooperativity(ETA, GAMMA_SI, KAPPA_SI)

SPIN_STATES = "udxy"


@dataclass
class Parameters:
    """Inputs of one simulation run. Rates are in the same units as ``scale``."""

    n_atoms: int = 3
    detuning: float = 0.0
    gamma: float = GAMMA_SI
    kappa: float = KAPPA_SI
    g: float = G_SI
    omega: float = OMEGA_SI
    drive: float = LAMBDA_SI
    scale: float = KAPPA_SI
    duration: float = 60.0
    spin_state: str = "y"
    steps: int = 100


def _collective(op: qutip.Qobj, identity: qutip.Qobj, n_atoms: int) -> qutip.Qobj:
    """Sum of a single-atom operator acting on each of ``n_atoms`` atoms."""
    total = 0 * qutip.tensor(*[identity] * n_atoms)
    for i in range(n_atoms):
        factors = [identity] * n_atoms
        factors[i] = op
        total = total + qutip.tensor(*factors)
    return total


def initial_spin_state(spec: str, n_atoms: int) -> qutip.Qobj:
    """Product state built from one letter per atom.

    ``u`` and ``d`` are the ground states, ``x`` is (u - d)/sqrt(2) and
    ``y`` is (u - i d)/sqrt(2). A single letter is applied to every atom,
    so ``"y"`` and ``"yyyy"`` are equivalent for four atoms.
    """
    spec = spec.strip().lower()
    if len(spec) == 1:
        spec = spec * n_atoms
    if len(spec) != n_atoms or any(c not in SPIN_STATES for c in spec):
        raise ValueError(f"spin state {spec!r} must be one letter or {n_atoms} letters from {SPIN_STATES!r}")
    u, d = qutip.basis(3, 0), qutip.basis(3, 1)
    single = {
        "u": u,
        "d": d,
        "x": (u - d) / np.sqrt(2),
        "y": (u - 1j * d) / np.sqrt(2),
    }
    return qutip.tensor(*[single[c] for c in spec])


def simulate(params: Parameters, keep_traces: bool = False) -> dict:
    """Run one master-equation simulation and return a flat dict of results.

    The headline output is ``intracavity_photon_number``: the mean of
    <a^dag a> after three cavity lifetimes. With ``keep_traces=True`` the
    time traces of the spin moments, photon number and entropy are included
    as numpy arrays.
    """
    n = params.n_atoms
    u, d, e = (qutip.basis(3, k) for k in range(3))
    id_atom = qutip.qeye(3)
    id_cav = qutip.qeye(3)
    id_atoms = qutip.tensor(*[id_atom] * n)

    def on_atoms(op):
        return qutip.tensor(_collective(op, id_atom, n), id_cav)

    sz = on_atoms((u * u.dag() - d * d.dag()) / 2)
    sx = on_atoms((u * d.dag() + d * u.dag()) / 2)
    sy = on_atoms((u * d.dag() - d * u.dag()) / (2j))
    nu = on_atoms(u * e.dag())
    mu = on_atoms(d * e.dag())
    a = qutip.tensor(id_atoms, qutip.destroy(3))

    s = params.scale
    g = params.g / s
    kappa = params.kappa / s
    gamma = params.gamma / s
    omega = params.omega / s
    delta = params.detuning / s
    drive = params.drive / s

    # H(t) as a sum of constant operators times scalar time dependences.
    hamiltonian = [
        [g * (a * nu.dag() + a.dag() * nu), lambda t: np.cos(omega * t)],
        [g * (-1j * a * mu.dag() + 1j * a.dag() * mu), lambda t: np.sin(omega * t)],
        [drive * (a + a.dag()), lambda t: np.cos(delta * t)],
        [1j * drive * (a - a.dag()), lambda t: np.sin(delta * t)],
    ]

    psi0 = qutip.tensor(initial_spin_state(params.spin_state, n), qutip.basis(3, 0))
    rho0 = psi0 * psi0.dag()
    times = np.linspace(0, params.duration * 2 * np.pi / kappa / 10, params.steps)

    e_ops = {
        "sx": sx,
        "sy": sy,
        "sz": sz,
        "sx^2": sx * sx,
        "sy^2": sy * sy,
        "sz^2": sz * sz,
        "photons": a.dag() * a,
    }
    result = qutip.mesolve(
        qutip.QobjEvo(hamiltonian),
        rho0,
        times,
        [np.sqrt(kappa) * a, np.sqrt(gamma) * nu],
        e_ops=e_ops,
        options={"nsteps": 120_000, "store_states": keep_traces},
    )
    photons = np.real(result.e_data["photons"])

    out = {
        "N": n,
        "detuning": delta,
        "g": g,
        "kappa": kappa,
        "Gamma": gamma,
        "omega": omega,
        "Lambda": drive,
        "scale": s,
        "Tmax": params.duration,
        "intracavity_photon_number": float(np.mean(photons[times > 3 / kappa])),
        "spin_state": params.spin_state,
    }
    if keep_traces:
        out["t"] = times
        out.update({name: np.real(values) for name, values in result.e_data.items()})
        out["entropy"] = np.array([qutip.entropy_vn(rho) for rho in result.states])
    return out


def parameters_dict(params: Parameters) -> dict:
    return asdict(params)
