"""Figure style: Computer Modern (LaTeX) fonts at print size, IEEE widths, colour-blind palette."""
import matplotlib as mpl
import matplotlib.pyplot as plt

from . import config as C

COL = 3.5      # IEEE single column (inches)
WIDE = 7.16    # IEEE double column
SLIDE = (5.6, 3.0)

MODEL_COLORS = {   # Okabe-Ito + one extra
    "Radiation": "#999999", "Gravity": "#E69F00", "GAT": "#56B4E9", "Deep Gravity": "#D55E00",
    "GBM": "#CC79A7", "GBM + multi-scale": "#882255", "ScaleFree-DC (ours)": "#0072B2",
}
MODEL_ORDER = list(MODEL_COLORS)
SHORT = {"ScaleFree-DC (ours)": "Ours (SF-DC)", "Deep Gravity": "Deep Grav.", "GBM + multi-scale": "GBM + multi-scale"}


DISPLAY = {"Valle de Mexico": "Valle de México", "Chambery": "Chambéry"}


def show(name):
    """Display name with accents (the code uses ASCII keys)."""
    return DISPLAY.get(name, name)


def _register_fonts():
    """Latin Modern (the OpenType version of the LaTeX font, GUST licence) has the accented glyphs that
    matplotlib's cmr10 lacks; copies are in fonts/."""
    from matplotlib import font_manager
    for f in (C.ROOT / "fonts").glob("*.otf"):
        font_manager.fontManager.addfont(str(f))


def style():
    _register_fonts()
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Latin Modern Roman", "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.2, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150, "pdf.fonttype": 42,
    })


def save(fig, name):
    fig.savefig(C.FIGURES / f"{name}.pdf")
    fig.savefig(C.FIGURES / f"{name}.png")
    plt.close(fig)


def panel(ax, letter):
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
