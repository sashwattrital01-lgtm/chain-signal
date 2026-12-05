"""Streamlit smoke tests for all five cockpit views."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "chainsignal" / "app.py"


def test_all_views_render_without_exceptions() -> None:
    app = AppTest.from_file(str(APP), default_timeout=90)
    app.run()
    assert not app.exception
    assert app.radio[0].options == [
        "Overview",
        "Alert inbox",
        "Corridor map",
        "Event replay",
        "Model & value",
    ]
    for view in app.radio[0].options[1:]:
        app.radio[0].set_value(view).run()
        assert not app.exception, f"{view} raised {app.exception}"


def test_overview_reports_the_selected_cutoff() -> None:
    app = AppTest.from_file(str(APP), default_timeout=90)
    app.run()
    assert not app.exception
    labels = [metric.label for metric in app.metric]
    assert "PR-AUC" in labels
    assert "Episodes" in labels
