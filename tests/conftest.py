import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True)
def _no_plot_windows(monkeypatch):
    """Library functions call plt.show(); keep tests headless and memory-light."""
    monkeypatch.setattr(plt, "show", lambda *a, **k: plt.close("all"))
    yield
    plt.close("all")
