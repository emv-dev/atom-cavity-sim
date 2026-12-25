"""Regenerate the README figures: ``python docs/make_figures.py``."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch  # noqa: E402

from atom_cavity import Parameters, simulate  # noqa: E402
from atom_cavity.cli import plot_sweep  # noqa: E402

DOCS = Path(__file__).parent
RED, BLUE, GREY, INK = "#d1495b", "#2e86ab", "#8a8f98", "#22262e"


def arrow(ax, start, end, color, style="-|>", lw=1.8, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14, lw=lw, color=color, **kw))


def level_diagram(path: Path) -> None:
    fig, (cav, lev) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax in (cav, lev):
        ax.set_aspect("equal")
        ax.axis("off")

    # Left: N atoms between two cavity mirrors, a drive in and leakage out.
    cav.set_xlim(-0.2, 6.2)
    cav.set_ylim(-0.6, 3.0)
    for x, theta in ((1.2, (150, 210)), (4.8, (-30, 30))):
        cav.add_patch(
            Arc(
                (x + (2.2 if x < 3 else -2.2), 1.2),
                4.4,
                4.4,
                theta1=theta[0],
                theta2=theta[1],
                lw=5,
                color=INK,
            )
        )
    cav.fill_between([1.15, 4.85], 0.75, 1.65, color=RED, alpha=0.08, lw=0)
    for x in (2.2, 2.75, 3.3, 3.85):
        cav.add_patch(Circle((x, 1.2), 0.15, color=BLUE))
    cav.text(3.0, 0.38, "N atoms", ha="center", color=BLUE, fontsize=10)
    arrow(cav, (-0.1, 1.2), (0.9, 1.2), RED)
    cav.text(0.4, 1.45, r"drive $\Lambda$, $\delta$", ha="center", color=RED, fontsize=10)
    arrow(cav, (5.1, 1.2), (6.1, 1.2), GREY, style="-|>", linestyle=(0, (3, 2)))
    cav.text(5.6, 1.45, r"$\kappa$", ha="center", color=GREY, fontsize=11)
    cav.text(3.0, 2.55, "driven, lossy cavity", ha="center", color=INK, fontsize=11)

    # Right: one atom's levels and couplings.
    lev.set_xlim(-0.5, 5.5)
    lev.set_ylim(-0.8, 3.2)
    levels = {"e": (2.5, 2.6), "u": (0.9, 0.2), "d": (4.1, 0.2)}
    for name, (x, y) in levels.items():
        lev.plot([x - 0.6, x + 0.6], [y, y], color=INK, lw=2.2)
        lev.text(x + 0.72, y - 0.08, rf"$|{name}\rangle$", fontsize=12, color=INK)
    (ex, ey), (ux, uy), (dx, dy) = levels["e"], levels["u"], levels["d"]
    arrow(lev, (ux + 0.15, uy + 0.05), (ex - 0.35, ey - 0.05), RED, style="<|-|>")
    lev.text(0.55, 1.55, r"$g\cos\omega t$", color=RED, fontsize=11, ha="center")
    arrow(lev, (dx - 0.15, dy + 0.05), (ex + 0.35, ey - 0.05), BLUE, style="<|-|>")
    lev.text(4.45, 1.55, r"$g\sin\omega t$", color=BLUE, fontsize=11, ha="center")
    arrow(lev, (ex - 0.1, ey - 0.08), (ux + 0.45, uy + 0.08), GREY, lw=1.3, linestyle=(0, (3, 2)))
    lev.text(1.85, 0.95, r"$\Gamma$", color=GREY, fontsize=11)
    lev.text(2.5, -0.55, "both transitions share the cavity mode", ha="center", color=INK, fontsize=10)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def traces(path: Path) -> None:
    result = simulate(Parameters(n_atoms=4, detuning=-0.1, spin_state="y", steps=800), keep_traces=True)
    t = result.traces
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True)
    top.plot(t["t"], t["photons"], color=RED)
    top.axvspan(0, 3, color=GREY, alpha=0.12, lw=0)
    top.text(1.5, top.get_ylim()[1] * 0.85, "settling", ha="center", color=GREY, fontsize=9)
    top.axhline(result.photon_number, color=RED, ls=":", lw=1)
    top.set_ylabel(r"$\langle a^\dagger a \rangle$")
    top.set_title(r"N = 4 atoms starting in $|y\rangle$, drive at $\delta = -0.1\,\kappa$", fontsize=10)
    for key, color, label in (
        ("sx", BLUE, r"$\langle S_x\rangle$"),
        ("sy", RED, r"$\langle S_y\rangle$"),
        ("sz", INK, r"$\langle S_z\rangle$"),
    ):
        bottom.plot(t["t"], t[key], color=color, label=label)
    bottom.plot(t["t"], t["entropy"], color=GREY, ls="--", label="entropy")
    bottom.set_xlabel(r"time ($1/\kappa$)")
    bottom.legend(frameon=False, ncol=2, fontsize=9, loc="center right")
    bottom.set_ylabel("collective spin")
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def sweep(path: Path) -> None:
    """The saved sweep, using the column names of the current CSV format."""
    old = pd.read_csv(DOCS.parent / "examples" / "sweep_N4_spin_y.csv")
    table = old.rename(columns={"N": "n_atoms", "intracavity_photon_number": "photon_number"})
    plot_sweep(table.drop_duplicates("detuning"), path)


if __name__ == "__main__":
    level_diagram(DOCS / "level_diagram.png")
    traces(DOCS / "traces.png")
    sweep(DOCS / "sweep_N4.png")
    print("figures written to", DOCS)
