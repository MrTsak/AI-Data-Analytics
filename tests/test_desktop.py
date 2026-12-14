"""Headless checks for the desktop app (needs a display, e.g. `xvfb-run -a pytest`).

Each test runs twice: on the deterministic SYNTHETIC dataset (tests/synthetic.py), which needs
no download, and on the original dataset when data/sample.csv is present.
"""
import os

import pytest

from tests.conftest import REQUIRE_DESKTOP

pytestmark = pytest.mark.desktop


def _unavailable(reason):
    if REQUIRE_DESKTOP:
        pytest.fail(f"REQUIRE_DESKTOP=1 but {reason}", pytrace=False)
    pytest.skip(reason, allow_module_level=True)


if not os.environ.get("DISPLAY"):
    _unavailable("no display available")
try:
    import tkinter  # noqa: F401
except ImportError:
    _unavailable("Tkinter is not installed")
if REQUIRE_DESKTOP:
    import customtkinter as ctk
else:
    ctk = pytest.importorskip("customtkinter")


@pytest.fixture(scope="module", params=["synthetic", pytest.param("original", marks=pytest.mark.original_dataset)])
def app(request):
    from legacy.customtkinter import main

    with pytest.MonkeyPatch.context() as mp:
        if request.param == "synthetic":
            # The app always loads its default dataset path; point it at the synthetic file.
            path, load = request.getfixturevalue("synthetic_csv"), main.load_dataset
            mp.setattr(main, "load_dataset", lambda: load(path))
        else:
            request.getfixturevalue("real_dataset")
        root = ctk.CTk()
        application = main.DiabetesPredictorApp(root)
        yield application
        root.destroy()


def _show(app, tab):
    app.tabview.set(tab)
    app._update_tab_content(tab)
    app.root.update()


def test_prediction_uses_selected_gender(app):
    _show(app, "Live Prediction")
    app.gender_var.set("Female")
    female = app.build_patient()
    app.gender_var.set("Male")
    male = app.build_patient()
    assert female["gender"] == "Female" and male["gender"] == "Male"


def test_slider_label_updates_without_drag(app):
    _show(app, "Live Prediction")
    _, slider, label = app.feature_widgets["age"]
    slider.set(70)
    slider._command(70)  # what a click invokes
    assert label.cget("text") == "70"


def test_all_tabs_render(app):
    for tab in app.tabs:
        _show(app, tab)
        assert app.content_frame is not None and app.content_frame.winfo_exists()


def test_conclusions_generated_from_clusters(app):
    rates = app.clusters.diabetes_rate
    hi = rates.index(max(rates))
    text = " ".join(app.conclusion_findings())
    assert f"{rates[hi] * 100:.1f}%" in text
    assert f"{app.clusters.centers.iloc[hi]['age']:.0f}" in text
