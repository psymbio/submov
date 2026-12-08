from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from synthetic import SEED_OFFSET  # noqa: E402

import submov.decompose  # noqa: E402
import submov.engine  # noqa: E402
import submov.windows  # noqa: E402


@pytest.fixture
def rng() -> np.random.Generator:
    """A fresh, fixed-seed generator for every test."""
    return np.random.default_rng(12345)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(autouse=True)
def _shift_integer_seeds(monkeypatch):
    """Add ``1000 * SEED_OFFSET`` to every integer ``seed=`` passed to the package."""
    if not SEED_OFFSET:
        return
    original = submov.engine.resolve_random_source

    def shifted(seed=None):
        if isinstance(seed, (int, np.integer)) and not isinstance(seed, bool):
            seed = int(seed) + 1000 * SEED_OFFSET
        return original(seed)

    for module in (submov.engine, submov.decompose, submov.windows):
        monkeypatch.setattr(module, "resolve_random_source", shifted)
