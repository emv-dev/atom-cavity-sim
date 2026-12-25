"""Command line interface: one run, or a parallel sweep over the drive detuning.

All rates are in units of the cavity decay rate kappa, and times in 1/kappa.

Examples::

    atom-cavity run --detuning 0 -N 2 -o run.csv
    atom-cavity sweep --detuning-range -12 1 131 -N 4 --spin y -o sweep.csv --plot
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .simulation import Parameters, Result, coupling_from_cooperativity, simulate

DEFAULTS = Parameters()


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    model = parser.add_argument_group("model (rates in units of kappa)")
    model.add_argument(
        "-N", "--atoms", type=int, default=DEFAULTS.n_atoms, help="number of atoms (default: %(default)s)"
    )
    coupling = model.add_mutually_exclusive_group()
    coupling.add_argument("-g", type=float, help=f"atom-cavity coupling (default: {DEFAULTS.g})")
    coupling.add_argument(
        "--cooperativity", type=float, help="set g from the cooperativity C = 4 g^2 / (kappa gamma)"
    )
    model.add_argument(
        "--gamma", type=float, default=DEFAULTS.gamma, help="atomic decay rate (default: %(default)s)"
    )
    model.add_argument(
        "--omega",
        type=float,
        default=DEFAULTS.omega,
        help="coupling rotation frequency (default: %(default)s)",
    )
    model.add_argument(
        "--drive", type=float, default=DEFAULTS.drive, help="cavity drive strength (default: %(default)s)"
    )
    model.add_argument(
        "--spin",
        default=DEFAULTS.spin_state,
        help="spin state: one letter for all atoms or one per atom (u, d, x, y; default: %(default)s)",
    )
    model.add_argument(
        "-T",
        "--duration",
        type=float,
        default=DEFAULTS.duration,
        help="simulated time in 1/kappa (default: %(default).3g)",
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="CSV file to append results to")


def _parameters(args: argparse.Namespace, detuning: float) -> Parameters:
    if args.cooperativity is not None:
        g = coupling_from_cooperativity(args.cooperativity, args.gamma)
    else:
        g = DEFAULTS.g if args.g is None else args.g
    return Parameters(
        n_atoms=args.atoms,
        g=g,
        gamma=args.gamma,
        omega=args.omega,
        drive=args.drive,
        detuning=detuning,
        duration=args.duration,
        spin_state=args.spin,
    )


def append_rows(path: Path, results: list[Result]) -> pd.DataFrame:
    """Append results to a CSV, creating it if needed, and return the whole table."""
    table = pd.DataFrame([r.to_row() for r in results])
    if path.exists():
        table = pd.concat([pd.read_csv(path), table], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def plot_sweep(table: pd.DataFrame, path: Path) -> None:
    """Photon number against detuning, one line per (atom number, spin state)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for (n_atoms, spin), group in table.sort_values("detuning").groupby(["n_atoms", "spin_state"]):
        ax.plot(group["detuning"], group["photon_number"], "o-", ms=3, label=f"N = {n_atoms}, spin {spin}")
    ax.set_xlabel(r"drive detuning $\delta/\kappa$")
    ax.set_ylabel(r"intracavity photons $\langle a^\dagger a \rangle$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_run(args: argparse.Namespace) -> None:
    result = simulate(_parameters(args, args.detuning))
    append_rows(args.output, [result])
    print(f"photon number {result.photon_number:.6g} -> {args.output}")


def cmd_sweep(args: argparse.Namespace) -> None:
    start, stop, num = args.detuning_range
    base = _parameters(args, 0.0)
    jobs = [replace(base, detuning=float(d)) for d in np.linspace(start, stop, int(num))]

    print(f"Running {len(jobs)} simulations on {args.workers} workers...")
    began = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(simulate, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            print(f"  {done}/{len(jobs)} done ({time.time() - began:.0f}s)")

    table = append_rows(args.output, results)
    print(f"Saved {len(results)} rows to {args.output}")
    if args.plot:
        figure = args.output.with_suffix(".png")
        plot_sweep(table, figure)
        print(f"Plot saved to {figure}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atom-cavity",
        description="Master-equation simulation of N three-level atoms in a driven cavity. "
        "Rates are in units of the cavity decay rate kappa.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="simulate one detuning")
    run.add_argument(
        "-d", "--detuning", type=float, required=True, help="drive detuning from the cavity, in kappa"
    )
    _add_model_args(run)
    run.set_defaults(func=cmd_run)

    sweep = sub.add_parser("sweep", help="simulate a range of detunings in parallel")
    sweep.add_argument(
        "--detuning-range",
        nargs=3,
        type=float,
        metavar=("START", "STOP", "NUM"),
        required=True,
        help="detunings in kappa, as for numpy.linspace",
    )
    sweep.add_argument(
        "--workers", type=int, default=os.cpu_count(), help="parallel processes (default: all cores)"
    )
    sweep.add_argument("--plot", action="store_true", help="also save photon number vs detuning as a PNG")
    _add_model_args(sweep)
    sweep.set_defaults(func=cmd_sweep)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
