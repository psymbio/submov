"""Shared by the example scripts: where figures go and whether to open a window."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent / "figures"


def finish(figure, name: str, description: str) -> None:
    """Save ``figure`` as ``<name>.png`` and show it.

    Command-line options of every example: ``--no-show`` saves without opening a window and
    ``--output DIR`` saves somewhere other than ``examples/figures``.
    """
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-show", action="store_true", help="save the figure without opening a window")
    parser.add_argument(
        "--output", type=Path, default=FIGURES, help="folder for the figure (default: examples/figures)"
    )
    arguments = parser.parse_args()

    arguments.output.mkdir(parents=True, exist_ok=True)
    path = arguments.output / f"{name}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved {path}")
    if not arguments.no_show:
        plt.show()
