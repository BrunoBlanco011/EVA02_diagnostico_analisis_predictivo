"""Estilo y paleta consistentes para todas las figuras del notebook.

Paleta y reglas tomadas de la guia de dataviz del proyecto (color por
funcion: categorico de orden fijo, secuencial de un solo tono para
magnitud, divergente para signo/desviacion, status fijo para
bueno/alerta/critico). Se usa matplotlib/seaborn est varios estaticos
(el notebook y el PDF no son interactivos), por lo que aqui solo se fija
estilo + color, sin capa de interaccion.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT / "reports" / "figures"

# Categorico (orden fijo -- no ciclar, no reordenar por rank)
CATEGORICAL = [
    "#2a78d6",  # blue
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
    "#e87ba4",  # magenta
    "#eb6834",  # orange
]

SEQUENTIAL = "Blues"  # un solo tono, claro->oscuro, para magnitud (heatmaps, etc.)
DIVERGING = "RdBu_r"  # rojo<->azul con centro neutro, para signo/desviacion

STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"


def setup_style() -> None:
    """Fija el estilo global de matplotlib/seaborn para todo el notebook."""
    sns.set_theme(style="white")
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRIDLINE,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.6,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
        }
    )
    sns.set_palette(CATEGORICAL)


def savefig(fig: plt.Figure, name: str) -> Path:
    """Guarda una figura en reports/figures/<name>.png (para reusar en el PDF)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def small_multiples(n: int, ncols: int = 6, ax_size: float = 2.2, **kwargs):
    """Grid de subplots para comparar los 24 inversores lado a lado
    (una linea de 24 series en un solo eje no se puede leer)."""
    nrows = -(-n // ncols)  # ceil
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ax_size * ncols, ax_size * nrows), sharex=True, sharey=True, **kwargs
    )
    axes = axes.flatten()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes[:n]
