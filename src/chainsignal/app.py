"""ChainSignal's Streamlit entry point."""

from __future__ import annotations

from datetime import date

import streamlit as st

from chainsignal.config import project_root
from chainsignal.dashboard.data import load_dashboard
from chainsignal.dashboard.ui import (
    EVIDENCE,
    INBOX,
    MAP,
    OVERVIEW,
    POLICY,
    PROFILE,
    REPLAY,
    pct,
    test_window,
)

ASSETS = project_root() / "configs" / "brand"


def reset_controls(latest: date, published_cutoff_pct: float) -> None:
    st.session_state.score_date = latest
    st.session_state.cutoff_pct = published_cutoff_pct


def main() -> None:
    mark = ASSETS / "mark.png"
    st.set_page_config(
        page_title="ChainSignal",
        page_icon=str(mark),
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.logo(str(ASSETS / "wordmark.png"), icon_image=str(mark), size="large")

    page = st.navigation(
        {
            "Monitor": [
                st.Page(
                    OVERVIEW, title="Overview", icon=":material/space_dashboard:", default=True
                ),
                st.Page(INBOX, title="Alert inbox", icon=":material/inbox:", url_path="alerts"),
                st.Page(MAP, title="Corridor map", icon=":material/public:", url_path="corridor"),
                st.Page(
                    PROFILE, title="Node profile", icon=":material/monitoring:", url_path="node"
                ),
            ],
            "Evaluate": [
                st.Page(REPLAY, title="Event replay", icon=":material/history:", url_path="replay"),
                st.Page(POLICY, title="Policy lab", icon=":material/tune:", url_path="policy"),
                st.Page(
                    EVIDENCE,
                    title="Model evidence",
                    icon=":material/analytics:",
                    url_path="evidence",
                ),
            ],
        }
    )

    try:
        data = load_dashboard()
    except FileNotFoundError as exc:
        st.error(str(exc), title="Dashboard data unavailable")
        st.markdown("Generate the pipeline artifacts with `run.ps1 all` or `make all`.")
        st.stop()

    first, latest = data.date_bounds
    published_pct = data.cutoff * 100
    with st.sidebar:
        st.markdown("#### Historical snapshot")
        selected = st.date_input(
            "Score date",
            value=latest,
            min_value=first,
            max_value=latest,
            format="YYYY-MM-DD",
            key="score_date",
            bind="query-params",
            help="Sets the date for the overview, corridor map, and node profile.",
        )
        cutoff_pct = st.number_input(
            "Review cutoff (%)",
            min_value=0.0,
            max_value=100.0,
            value=published_pct,
            step=0.1,
            format="%.4f",
            key="cutoff_pct",
            bind="query-params",
            required=True,
            help="Scores at or above this probability enter review. Event replays use their own cutoffs.",
        )
        st.caption(f"Published cutoff {pct(data.cutoff, 4)}")
        st.button(
            "Reset date and cutoff",
            icon=":material/restart_alt:",
            type="tertiary",
            disabled=selected == latest and cutoff_pct == published_pct,
            on_click=reset_controls,
            args=(latest, published_pct),
        )
        st.divider()
        st.caption(f"Held-out test window  \n{test_window(data)}")

    page.run()


if __name__ == "__main__":
    main()
