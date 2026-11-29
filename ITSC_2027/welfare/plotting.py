"""Figure style: Computer Modern (LaTeX) fonts at print size, IEEE column widths, colour-blind palette."""
import matplotlib as mpl
import matplotlib.pyplot as plt

from . import config as C

COL = 3.5      # IEEE single column, inches
WIDE = 7.16    # IEEE double column

PALETTE = {  # Okabe-Ito
    "user_surplus": "#0072B2", "health": "#009E73", "cyclist_safety": "#D55E00", "car_safety": "#CC79A7",
    "co2": "#56B4E9", "air": "#E69F00", "noise": "#999999", "construction": "#444444", "maintenance": "#888888",
}
MODEL_COLORS = {
    "ours_A": "#0072B2", "ours_B": "#56B4E9", "sym_ours_0.25": "#009E73", "sym_ours_0.21": "#2CA25F",
    "sym_ours_0.17": "#7FBF7B", "first_order_rho": "#D55E00", "sym_first_order_0.21": "#E69F00",
}
MODEL_STYLES = {m: ("-" if m.startswith(("ours", "sym_ours")) else "--") for m in MODEL_COLORS}


def style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.2, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150, "pdf.fonttype": 42,
    })


def save(fig, name):
    C.FIGURES.mkdir(exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.pdf")
    fig.savefig(C.FIGURES / f"{name}.png")


def panel(ax, letter):
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
