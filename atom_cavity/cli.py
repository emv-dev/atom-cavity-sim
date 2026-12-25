"""Command line interface: one run, or a parallel sweep over detuning.

Examples::

    atom-cavity run --detuning 0 -o result.csv
    atom-cavity sweep --detuning-range -1 1 21 -N 4 --scale 1 --kappa 1 \\
        --gamma 0.36 -g 3.7 --omega 10 --drive 0.1 -o sweep.csv --workers 4 --plot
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

from .simulation import (
    ETA,
    GAMMA_SI,
    KAPPA_SI,
    LAMBDA_SI,
    OMEGA_SI,
    Parameters,
    coupling_from_cooperativity,
    simulate,
)


def _add_physics_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-N", "--atoms", type=int, default=3, help="number of atoms (default: 3)")
    parser.add_argument("--gamma", type=float, default=GAMMA_SI, help="spontaneous emission rate")
    parser.add_argument("--kappa", type=float, default=KAPPA_SI, help="cavity decay rate")
    parser.add_argument(
        "--eta",
        type=float,
        default=ETA,
        help="single-atom cooperativity, used to set g when -g is not given (default: 20)",
    )
    parser.add_argument("-g", type=float, default=None, help="atom-cavity coupling (overrides --eta)")
    parser.add_argument("--omega", type=float, default=OMEGA_SI, help="frequency of the coupling modulation")
    parser.add_argument("--drive", type=float, default=LAMBDA_SI, help="cavity drive strength Lambda")
    parser.add_argument(
        "--scale",
        type=float,
        default=KAPPA_SI,
        help="all rates are divided by this; use --scale 1 to give rates in units of kappa",
    )
    parser.add_argument("-T", "--duration", type=float, default=60, help="simulation length (default: 60)")
    parser.add_argument(
        "--spin",
        default="y",
        help="initial spin state: one letter for all atoms or one per atom, from u, d, x, y (default: y)",
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="CSV file to append results to")


def _params_from_args(args: argparse.Namespace, detuning: float) -> Parameters:
    g = args.g if args.g is not None else coupling_from_cooperativity(args.eta, args.gamma, args.kappa)
    return Parameters(
        n_atoms=args.atoms,
        detuning=detuning,
        gamma=args.gamma,
        kappa=args.kappa,
        g=g,
        omega=args.omega,
        drive=args.drive,
        scale=args.scale,
        duration=args.duration,
        spin_state=args.spin,
    )


def append_rows(path: Path, rows: list[dict]) -> pd.DataFrame:
    """Append result rows to a CSV, creating it if needed, and return the whole table."""
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def plot_sweep(table: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = table.sort_values("detuning")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for (n, spin), group in table.groupby(["N", "spin_state"]):
        ax.plot(
            group["detuning"], group["intracavity_photon_number"], "o-", ms=3, label=f"N={n}, spin {spin}"
        )
    ax.set_xlabel(r"drive detuning $\delta$ / $\kappa$")
    ax.set_ylabel(r"intracavity photons $\langle a^\dagger a \rangle$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_run(args: argparse.Namespace) -> None:
    result = simulate(_params_from_args(args, args.detuning))
    append_rows(args.output, [result])
    print(f"photon number {result['intracavity_photon_number']:.6g} -> {args.output}")


def cmd_sweep(args: argparse.Namespace) -> None:
    start, stop, num = args.detuning_range
    detunings = np.linspace(start, stop, int(num)) * args.scale
    base = _params_from_args(args, 0.0)
    jobs = [replace(base, detuning=float(d)) for d in detunings]

    print(f"Running {len(jobs)} simulations on {args.workers} workers...")
    began = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(simulate, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            print(f"  {done}/{len(jobs)} done ({time.time() - began:.0f}s)")

    table = append_rows(args.output, rows)
    print(f"Saved {len(rows)} rows to {args.output}")
    if args.plot:
        figure = args.output.with_suffix(".png")
        plot_sweep(table, figure)
        print(f"Plot saved to {figure}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atom-cavity", description="Atom-cavity master equation simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="simulate one detuning")
    run.add_argument(
        "-d", "--detuning", type=float, required=True, help="drive detuning (same units as rates)"
    )
    _add_physics_args(run)
    run.set_defaults(func=cmd_run)

    sweep = sub.add_parser("sweep", help="simulate a range of detunings in parallel")
    sweep.add_argument(
        "--detuning-range",
        nargs=3,
        type=float,
        metavar=("START", "STOP", "NUM"),
        required=True,
        help="detunings in units of --scale, as for numpy.linspace",
    )
    sweep.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes")
    sweep.add_argument("--plot", action="store_true", help="also save photon number vs detuning as PNG")
    _add_physics_args(sweep)
    sweep.set_defaults(func=cmd_sweep)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
