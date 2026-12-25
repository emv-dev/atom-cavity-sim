"""Open-system simulation of N three-level atoms coupled to a driven optical cavity.

The model
---------
Each atom has two ground states ``|u>`` and ``|d>`` and one excited state ``|e>``.
Both ground states couple to ``|e>`` through the same cavity mode ``a``, with a coupling
that rotates at frequency ``omega`` between the two transitions, and the cavity is driven
by a weak laser of strength ``drive`` detuned by ``detuning``. In the interaction picture

    H(t) = g cos(omega t) (a nu^dag + h.c.)
         - i g sin(omega t) (a mu^dag - h.c.)
         + drive (e^{i detuning t} a + h.c.)

with the collective lowering operators ``nu = sum_j |u><e|_j`` and ``mu = sum_j |d><e|_j``.
Photons leak out of the cavity at rate ``kappa`` and the atoms decay at rate ``gamma``;
both enter as Lindblad collapse operators, and QuTiP's ``mesolve`` integrates the master
equation.

Units
-----
Everything is measured in units of the cavity decay rate: ``kappa = 1``, rates such as
``g`` and ``gamma`` are given as multiples of kappa, and times are in units of ``1/kappa``.
:meth:`Parameters.from_rates` converts rates given in any physical unit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import qutip

SPIN_LETTERS = "udxy"
SETTLE_TIME = 3.0  # cavity lifetimes skipped before averaging the photon number
SOLVER_MAX_STEPS = 120_000

# The original scripts measured time in units of 2*pi / (10 kappa); "Tmax = 60" in the
# saved data means 60 of those units. Multiply by this to get times in units of 1/kappa.
LEGACY_TIME_UNIT = 2 * np.pi / 10


def coupling_from_cooperativity(cooperativity: float, gamma: float = 1.0, kappa: float = 1.0) -> float:
    """Single-atom coupling g for a cooperativity C = 4 g^2 / (kappa gamma)."""
    return float(np.sqrt(cooperativity * kappa * gamma) / 2)


@dataclass
class Parameters:
    """Inputs of one run. Rates are multiples of the cavity decay rate kappa; times are in 1/kappa.

    The defaults are the values behind ``examples/sweep_N4_spin_y.csv``.
    """

    n_atoms: int = 3
    g: float = 3.7  # atom-cavity coupling
    gamma: float = 0.36  # atomic spontaneous emission rate
    omega: float = 10.0  # rotation frequency of the coupling between the two transitions
    drive: float = 0.1  # cavity drive strength (Lambda)
    detuning: float = 0.0  # drive detuning from the cavity (delta)
    duration: float = 60 * LEGACY_TIME_UNIT  # simulated time
    steps: int = 100  # number of saved time points
    spin_state: str = "y"  # see initial_spin_state()
    max_photons: int = 2  # cavity Fock space is truncated to 0..max_photons

    @classmethod
    def from_rates(cls, kappa: float, **rates_and_options) -> Parameters:
        """Build parameters from rates in any one physical unit (for example rad/s).

        ``g``, ``gamma``, ``omega``, ``drive`` and ``detuning`` are divided by ``kappa``, and
        ``duration`` (in the inverse of that unit) is multiplied by it. Other keyword
        arguments are passed through unchanged.
        """
        values = dict(rates_and_options)
        for name in ("g", "gamma", "omega", "drive", "detuning"):
            if name in values:
                values[name] = values[name] / kappa
        if "duration" in values:
            values["duration"] = values["duration"] * kappa
        return cls(**values)

    @property
    def cooperativity(self) -> float:
        return 4 * self.g**2 / self.gamma if self.gamma else float("inf")


@dataclass
class Result:
    """Output of one run.

    ``photon_number`` is the mean intracavity photon number after :data:`SETTLE_TIME`.
    ``traces`` holds time series (``t``, spin moments, ``photons``, ``entropy``) when
    they were requested.
    """

    parameters: Parameters
    photon_number: float
    traces: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def to_row(self) -> dict:
        """A flat dict for one CSV row: every parameter plus the photon number."""
        return {**asdict(self.parameters), "photon_number": self.photon_number}


@dataclass
class Operators:
    """The operators of the atoms-plus-cavity Hilbert space."""

    a: qutip.Qobj  # cavity annihilation
    nu: qutip.Qobj  # collective |u><e|
    mu: qutip.Qobj  # collective |d><e|
    sx: qutip.Qobj  # collective spin of the u/d qubit, (1/2) sum_j sigma_x
    sy: qutip.Qobj
    sz: qutip.Qobj


def _collective(op: qutip.Qobj, n_atoms: int) -> qutip.Qobj:
    """``sum_j op_j``: a single-atom operator applied to each atom in turn."""
    identity = qutip.qeye(op.dims[0])
    terms = []
    for j in range(n_atoms):
        factors = [identity] * n_atoms
        factors[j] = op
        terms.append(qutip.tensor(*factors))
    return sum(terms[1:], terms[0])


def build_operators(n_atoms: int, max_photons: int = 2) -> Operators:
    u, d, e = (qutip.basis(3, k) for k in range(3))
    cavity_dim = max_photons + 1

    def on_atoms(single_atom_op: qutip.Qobj) -> qutip.Qobj:
        return qutip.tensor(_collective(single_atom_op, n_atoms), qutip.qeye(cavity_dim))

    return Operators(
        a=qutip.tensor(*[qutip.qeye(3)] * n_atoms, qutip.destroy(cavity_dim)),
        nu=on_atoms(u * e.dag()),
        mu=on_atoms(d * e.dag()),
        sx=on_atoms((u * d.dag() + d * u.dag()) / 2),
        sy=on_atoms((u * d.dag() - d * u.dag()) / 2j),
        sz=on_atoms((u * u.dag() - d * d.dag()) / 2),
    )


def hamiltonian(ops: Operators, p: Parameters) -> qutip.QobjEvo:
    """H(t) as constant operators times scalar functions, so QuTiP builds it only once."""
    a, nu, mu = ops.a, ops.nu, ops.mu
    return qutip.QobjEvo(
        [
            [p.g * (a * nu.dag() + a.dag() * nu), lambda t: np.cos(p.omega * t)],
            [p.g * (-1j * a * mu.dag() + 1j * a.dag() * mu), lambda t: np.sin(p.omega * t)],
            [p.drive * (a + a.dag()), lambda t: np.cos(p.detuning * t)],
            [1j * p.drive * (a - a.dag()), lambda t: np.sin(p.detuning * t)],
        ]
    )


def collapse_operators(ops: Operators, p: Parameters) -> list[qutip.Qobj]:
    """Cavity decay at rate 1 (= kappa) and collective decay of |e> to |u> at rate gamma."""
    return [ops.a, np.sqrt(p.gamma) * ops.nu]


def initial_spin_state(spec: str, n_atoms: int) -> qutip.Qobj:
    """Product state of the atoms, one letter per atom.

    ``u`` and ``d`` are the ground states, ``x`` is (u - d)/sqrt(2) and ``y`` is
    (u - i d)/sqrt(2). A single letter applies to every atom, so ``"y"`` and ``"yyyy"``
    are the same state for four atoms.
    """
    spec = spec.strip().lower()
    if len(spec) == 1:
        spec *= n_atoms
    if len(spec) != n_atoms or any(c not in SPIN_LETTERS for c in spec):
        raise ValueError(f"spin state {spec!r} must be one letter or {n_atoms} letters from {SPIN_LETTERS!r}")
    u, d = qutip.basis(3, 0), qutip.basis(3, 1)
    single = {"u": u, "d": d, "x": (u - d) / np.sqrt(2), "y": (u - 1j * d) / np.sqrt(2)}
    return qutip.tensor(*[single[c] for c in spec])


def simulate(p: Parameters, keep_traces: bool = False) -> Result:
    """Integrate the master equation from the given spin state and an empty cavity."""
    ops = build_operators(p.n_atoms, p.max_photons)
    psi0 = qutip.tensor(initial_spin_state(p.spin_state, p.n_atoms), qutip.basis(p.max_photons + 1, 0))
    times = np.linspace(0, p.duration, p.steps)

    observables = {"photons": ops.a.dag() * ops.a}
    if keep_traces:
        observables |= {
            "sx": ops.sx,
            "sy": ops.sy,
            "sz": ops.sz,
            "sx^2": ops.sx * ops.sx,
            "sy^2": ops.sy * ops.sy,
            "sz^2": ops.sz * ops.sz,
        }

    solution = qutip.mesolve(
        hamiltonian(ops, p),
        psi0 * psi0.dag(),
        times,
        collapse_operators(ops, p),
        e_ops=observables,
        options={"nsteps": SOLVER_MAX_STEPS, "store_states": keep_traces},
    )
    traces = {name: np.real(values) for name, values in solution.e_data.items()}
    settled = times > SETTLE_TIME
    if not settled.any():
        raise ValueError(f"duration must be longer than the settling time ({SETTLE_TIME} / kappa)")
    photon_number = float(np.mean(traces["photons"][settled]))

    if not keep_traces:
        return Result(p, photon_number)
    traces["t"] = times
    traces["entropy"] = np.array([qutip.entropy_vn(rho) for rho in solution.states])
    return Result(p, photon_number, traces)
