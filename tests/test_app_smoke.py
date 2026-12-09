"""Streamlit coverage for navigation and the core historical workflows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from chainsignal.dashboard.data import weekly_rates
from chainsignal.dashboard.ui import EVIDENCE, INBOX, MAP, POLICY, PROFILE, REPLAY

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "chainsignal" / "app.py"


def test_all_views_render_without_exceptions() -> None:
    app = AppTest.from_file(str(APP), default_timeout=90)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Corridor overview"
    for path, title in (
        (INBOX, "Alert inbox"),
        (MAP, "Corridor map"),
        (PROFILE, "Node profile"),
        (REPLAY, "Event replay"),
        (POLICY, "Policy lab"),
        (EVIDENCE, "Model evidence"),
    ):
        app.switch_page(path).run()
        assert not app.exception, f"{title} raised {app.exception}"
        assert app.title[0].value == title


def test_active_cutoff_flows_from_overview_into_inbox_and_policy() -> None:
    app = AppTest.from_file(str(APP), default_timeout=90)
    app.run()
    assert {metric.label: metric.value for metric in app.metric}["Flagged for review"] == "4"

    app.number_input(key="cutoff_pct").set_value(90.0).run()
    assert not app.exception
    assert {metric.label: metric.value for metric in app.metric}["Flagged for review"] == "0"
    app.switch_page(INBOX).run()
    assert not app.exception
    assert "Lower the review cutoff" in app.info[0].value

    app.switch_page(POLICY).run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Review episodes"] == "0"
    assert metrics["Total review cost"] == "$0"


def test_inbox_search_and_review_episode() -> None:
    app = AppTest.from_file(str(APP), default_timeout=90).run().switch_page(INBOX).run()
    app.text_input(key="inbox_search").set_value("Piraeus").run()
    assert not app.exception
    assert set(app.dataframe[0].value["node_name"]) == {"Piraeus"}

    app.button(key="inbox_review").click().run()
    assert not app.exception
    assert app.button(key="inbox_review").label == "Reopen review"
    app.selectbox(key="inbox_review_filter").set_value("Reviewed").run()
    assert app.dataframe[0].value["review_status"].tolist() == ["Reviewed"]

    app.button(key="inbox_review").click().run()
    assert not app.exception
    assert "Adjust the date range or filters" in app.info[0].value


def test_missing_scores_are_visible_on_map() -> None:
    app = AppTest.from_file(str(APP), default_timeout=90).run().switch_page(MAP).run()
    app.selectbox(key="map_status").set_value("No score").run()
    assert not app.exception
    ranking = app.dataframe[0].value
    assert len(ranking) > 0
    assert ranking["prob"].isna().all()
    assert ranking["status"].eq("No score").all()


def test_weekly_alert_rates_recompute_from_scores() -> None:
    test = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-02", "2026-01-03"]),
            "prob": [0.30, 0.10],
            "label": [1, 0],
            "alert": [1, 0],
        }
    )
    assert weekly_rates(test, 0.20)["alert_rate"].tolist() == [0.5]
    updated = weekly_rates(test, 0.40)
    assert updated["alert_rate"].tolist() == [0.0]
    assert updated["stress_rate"].tolist() == [0.5]
