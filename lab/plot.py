"""Графики в цветах «Синьки», как в роликах: тёмно-синий фон, светлые линии, янтарный акцент."""
import matplotlib as mpl

PAPER, INK, ACCENT, MUTED = "#13233f", "#eaf0f7", "#ffb21e", "#7f93b3"


def style():
    mpl.rcParams.update({
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "grid.color": "#2a3d5e", "axes.grid": True,
        "axes.prop_cycle": mpl.cycler(color=[ACCENT, "#5fb3ff", "#ff6a5c", "#9be38b", "#c7a6ff"]),
        "figure.figsize": (8, 5), "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    })
