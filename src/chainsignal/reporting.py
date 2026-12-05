"""Static figures and the ChainSignal executive PDF.

Run after training and the event backtest:
    python -m chainsignal.reporting --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from chainsignal.config import (
    load_config,
    project_root,
)
from chainsignal.config import (
    nodes as config_nodes,
)

TEAL = "#0F766E"
TEAL_LIGHT = "#5EEAD4"
TEAL_PALE = "#F0FDFA"
INK = "#0F172A"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"
AMBER = "#D97706"
ROSE = "#BE123C"
GRID = "#E2E8F0"
OCEAN = "#EFF6FF"


def _load(config: dict[str, Any]) -> dict[str, Any]:
    root = project_root()
    reports = root / "reports"
    return {
        "test": pd.read_parquet(reports / "test_predictions.parquet"),
        "events": pd.read_parquet(reports / "event_predictions.parquet"),
        "event_summary": pd.read_csv(reports / "event_backtest.csv"),
        "event_value": pd.read_csv(reports / "event_value.csv"),
        "metrics": pd.read_csv(reports / "model_metrics.csv"),
        "importance": pd.read_csv(reports / "feature_importance.csv"),
        "frontier": pd.read_csv(reports / "threshold_frontier.csv"),
        "pr_curve": pd.read_csv(reports / "pr_curve.csv"),
        "graph": pd.read_csv(root / "data" / "processed" / "graph_metrics.csv"),
        "metadata": json.loads((reports / "run_metadata.json").read_text(encoding="utf-8")),
        "economics": json.loads((reports / "economics.json").read_text(encoding="utf-8")),
        "reports": reports,
        "root": root,
    }


def _clean_axis(axis: plt.Axes, grid_axis: str = "y") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(SLATE_LIGHT)
    axis.spines["bottom"].set_color(SLATE_LIGHT)
    axis.grid(axis=grid_axis, color=GRID, linewidth=0.9)
    axis.set_axisbelow(True)


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _money(value: float) -> str:
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.2f}M"
    if abs(value) >= 1e3:
        return f"${value / 1e3:,.0f}K"
    return f"${value:,.0f}"


def make_corridor_map(config: dict[str, Any], test: pd.DataFrame, path: Path) -> None:
    node_list = config_nodes(config)
    latest = test.sort_values("date").groupby("node_id").tail(1).set_index("node_id")
    figure, axis = plt.subplots(figsize=(11.6, 5.6))
    axis.set_facecolor(OCEAN)

    # Light graticule instead of coastlines; this is a node schematic, not a chart.
    for lon in range(-10, 131, 20):
        axis.axvline(lon, color="white", linewidth=0.8, zorder=0)
    for lat in range(0, 61, 10):
        axis.axhline(lat, color="white", linewidth=0.8, zorder=0)

    main_route = [
        "port1188",
        "chokepoint5",
        "chokepoint4",
        "chokepoint1",
        "chokepoint8",
        "port1114",
    ]
    lookup = {node.id: node for node in node_list}
    xs = [lookup[item].lon for item in main_route if item in lookup]
    ys = [lookup[item].lat for item in main_route if item in lookup]
    axis.plot(
        xs,
        ys,
        color=SLATE,
        linewidth=1.2,
        linestyle=(0, (4, 4)),
        alpha=0.55,
        zorder=1,
        label="Stylised main corridor",
    )

    for kind, marker, size, label in (
        ("port", "o", 90, "Port"),
        ("chokepoint", "D", 70, "Chokepoint"),
    ):
        subset = [node for node in node_list if node.kind == kind]
        values = [
            float(latest.loc[node.id, "prob"]) if node.id in latest.index else 0.0
            for node in subset
        ]
        scatter = axis.scatter(
            [node.lon for node in subset],
            [node.lat for node in subset],
            c=values,
            cmap="RdYlGn_r",
            vmin=0,
            vmax=0.8,
            marker=marker,
            s=size,
            edgecolor="white",
            linewidth=1.3,
            zorder=3,
            label=label,
        )

    labels = {
        "port1188": ("Shanghai", (-7, 10), "right"),
        "port1201": ("Singapore", (7, -13), "left"),
        "port254": ("Colombo", (7, 4), "left"),
        "port744": ("Jebel Ali", (7, -12), "left"),
        "port1114": ("Rotterdam", (-8, 8), "right"),
        "port446": ("Hamburg", (7, 4), "left"),
        "port1065": ("Busan", (7, 4), "left"),
        "chokepoint1": ("Suez", (7, 6), "left"),
        "chokepoint4": ("Bab el-Mandeb", (7, 6), "left"),
        "chokepoint5": ("Malacca", (-6, 10), "right"),
        "chokepoint7": ("Cape of Good Hope", (7, 4), "left"),
        "chokepoint8": ("Gibraltar", (7, 4), "left"),
    }
    for node_id, (text, offset, align) in labels.items():
        node = lookup.get(node_id)
        if node is None:
            continue
        axis.annotate(
            text,
            (node.lon, node.lat),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.4,
            color=INK,
            fontweight="bold",
            ha=align,
        )

    axis.set_xlim(-20, 138)
    axis.set_ylim(-10, 66)
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.set_title(
        "Corridor nodes | last out-of-time score",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=8,
    )
    axis.text(
        0.01,
        0.97,
        "Colour = model probability on 2026-11-30. Dashed line is schematic, not a routing engine.",
        transform=axis.transAxes,
        fontsize=8.2,
        color=SLATE,
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 2},
    )
    colorbar = figure.colorbar(scatter, ax=axis, fraction=0.025, pad=0.01)
    colorbar.set_label("Stress probability", fontsize=8.5)
    colorbar.ax.tick_params(labelsize=8)
    _clean_axis(axis, "both")
    axis.grid(False)
    _save(figure, path)


def make_model_quality(test: pd.DataFrame, pr_curve: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"wspace": 0.3})
    prevalence = float(test["label"].mean())

    axis = axes[0]
    axis.plot(
        pr_curve["recall"],
        pr_curve["precision"],
        color=TEAL,
        linewidth=2.6,
        label="Gradient boosting (balanced)",
    )
    axis.axhline(
        prevalence,
        color=AMBER,
        linestyle="--",
        linewidth=1.4,
        label=f"Base rate {prevalence:.1%}",
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall | out-of-time", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="upper right", frameon=False, fontsize=8)
    _clean_axis(axis, "both")

    axis = axes[1]
    frame = test.copy()
    frame["bucket"] = pd.qcut(frame["prob"], q=10, duplicates="drop")
    table = frame.groupby("bucket", observed=True).agg(
        predicted=("prob", "mean"), observed=("label", "mean")
    )
    axis.plot(
        table["predicted"],
        table["observed"],
        marker="o",
        markersize=5,
        color=TEAL,
        linewidth=2.2,
        label="Calibrated model",
    )
    limit = max(0.35, float(table["predicted"].max()) * 1.15)
    axis.plot([0, limit], [0, limit], color=SLATE_LIGHT, linestyle="--", linewidth=1.2)
    axis.set_xlim(0, limit)
    axis.set_ylim(0, limit)
    axis.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed stress rate")
    axis.set_title("Calibration | decile bins", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="upper left", frameon=False, fontsize=8)
    _clean_axis(axis, "both")

    figure.suptitle(
        f"Out-of-time test | 2024-01 to 2026-11 | {len(test):,} node-days | "
        f"{int(test['label'].sum()):,} stress onsets",
        x=0.01,
        y=1.02,
        ha="left",
        fontsize=9.5,
        color=SLATE,
    )
    _save(figure, path)


def make_alert_timeline(test: pd.DataFrame, path: Path) -> None:
    frame = test.copy()
    frame["week"] = frame["date"].dt.to_period("W").dt.start_time
    weekly = frame.groupby("week").agg(
        alert_rate=("alert", "mean"),
        stress_rate=("label", "mean"),
        alerts=("alert", "sum"),
    )
    figure, axis = plt.subplots(figsize=(11.6, 3.8))
    axis.plot(
        weekly.index,
        weekly["alert_rate"] * 100,
        color=TEAL,
        linewidth=2.0,
        label="Alert rate",
    )
    axis.plot(
        weekly.index,
        weekly["stress_rate"] * 100,
        color=ROSE,
        linewidth=2.0,
        label="Observed stress rate",
    )
    axis.fill_between(
        weekly.index,
        0,
        weekly["alert_rate"] * 100,
        color=TEAL,
        alpha=0.10,
    )
    axis.set_ylabel("Share of node-days (%)")
    axis.set_title(
        "Weekly alert volume tracks realised stress",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    axis.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    _clean_axis(axis)
    _save(figure, path)


def make_event_replay(events: pd.DataFrame, config: dict[str, Any], path: Path) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(11.6, 8.4), sharex=False)
    primary = {
        "suez-2021": "chokepoint1",
        "shanghai-2022": "port1188",
        "red-sea-2023": "chokepoint4",
    }
    titles = {
        "suez-2021": "Suez Canal blockage | March 2021",
        "shanghai-2022": "Shanghai lockdown | April-May 2022",
        "red-sea-2023": "Red Sea diversion | December 2023 onward",
    }
    legend_handles: list[Any] = []
    for axis, event in zip(axes, config["events"], strict=False):
        event_id = event["id"]
        node_id = primary[event_id]
        frame = events[
            (events["event_id"] == event_id) & (events["node_id"] == node_id)
        ].sort_values("date")
        if frame.empty:
            continue
        start = pd.Timestamp(event["start"])
        end = pd.Timestamp(event["end"])
        axis.axvspan(start, end, color=TEAL_PALE, zorder=0)
        axis.plot(
            frame["date"],
            frame["ratio_7"],
            color=SLATE,
            linewidth=1.6,
            label="7-day activity / 28-day median",
        )
        axis.axhline(1.0, color=SLATE_LIGHT, linewidth=1.0, linestyle=":")
        axis.set_ylabel("Activity ratio", color=SLATE)
        axis.set_ylim(0, max(1.4, float(frame["ratio_7"].max()) * 1.05))
        _clean_axis(axis)

        twin = axis.twinx()
        twin.plot(
            frame["date"],
            frame["prob"],
            color=TEAL,
            linewidth=2.2,
            label="Stress probability",
        )
        alerts = frame[frame["alert"] == 1]
        alert_scatter = twin.scatter(
            alerts["date"],
            alerts["prob"],
            color=ROSE,
            s=16,
            zorder=4,
            label="Alert",
        )
        twin.set_ylim(0, 1.02)
        twin.set_ylabel("Probability", color=TEAL)
        twin.spines["top"].set_visible(False)
        twin.spines["right"].set_color(TEAL_LIGHT)
        twin.tick_params(axis="y", colors=TEAL)
        twin.grid(False)

        if not legend_handles:
            legend_handles = [
                axis.get_lines()[0],
                twin.get_lines()[0],
                alert_scatter,
            ]
        axis.set_title(titles[event_id], loc="left", fontsize=11.5, fontweight="bold")
        visible_end = min(end, start + pd.Timedelta(days=120))
        axis.set_xlim(start - pd.Timedelta(days=30), visible_end + pd.Timedelta(days=14))
        axis.text(
            0.99,
            0.04,
            f"event window {start.date()} to {end.date()}",
            transform=axis.transAxes,
            ha="right",
            fontsize=7.5,
            color=SLATE,
        )
    figure.legend(
        legend_handles,
        ["7-day activity / 28-day median", "Stress probability", "Alert"],
        loc="upper right",
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    figure.suptitle(
        "Prequential replay | each model trained only on data before the event",
        x=0.01,
        y=0.995,
        ha="left",
        fontsize=9.5,
        color=SLATE,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    _save(figure, path)


def make_threshold_frontier(
    frontier: pd.DataFrame, path: Path, *, selected_threshold: float
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"wspace": 0.32})
    axis = axes[0]
    axis.plot(
        frontier["threshold"],
        frontier["precision"] * 100,
        color=TEAL,
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        label="Precision",
    )
    axis.plot(
        frontier["threshold"],
        frontier["recall"] * 100,
        color=AMBER,
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        label="Recall",
    )
    axis.plot(
        frontier["threshold"],
        frontier["episode_precision"] * 100,
        color=SLATE,
        linewidth=1.8,
        linestyle="--",
        label="Episode precision",
    )
    axis.axvline(
        selected_threshold,
        color=ROSE,
        linewidth=1.2,
        linestyle=":",
        label=f"Selected {selected_threshold:.4f}",
    )
    axis.set_xlabel("Probability threshold")
    axis.set_ylabel("Percent")
    axis.set_ylim(0, 102)
    axis.set_title("Alert quality vs cutoff", loc="left", fontsize=13, fontweight="bold")
    axis.legend(loc="center right", frameon=False, fontsize=8)
    _clean_axis(axis, "both")

    axis = axes[1]
    axis.plot(
        frontier["threshold"],
        frontier["episodes"],
        color=TEAL,
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        label="Review episodes",
    )
    axis.set_xlabel("Probability threshold")
    axis.set_ylabel("Episodes (35 months)", color=TEAL)
    axis.tick_params(axis="y", colors=TEAL)
    _clean_axis(axis)
    twin = axis.twinx()
    twin.plot(
        frontier["threshold"],
        frontier["review_cost_usd"] / 1e6,
        color=AMBER,
        linewidth=2.0,
        linestyle="--",
        label="Review cost",
    )
    twin.set_ylabel("Review cost ($M)", color=AMBER)
    twin.tick_params(axis="y", colors=AMBER)
    twin.spines["top"].set_visible(False)
    twin.spines["right"].set_color(AMBER)
    twin.grid(False)
    axis.set_title("Monitoring cost vs cutoff", loc="left", fontsize=13, fontweight="bold")
    _save(figure, path)


def make_feature_importance(importance: pd.DataFrame, path: Path) -> None:
    positive = importance[importance["importance_mean"] > 0].head(14).iloc[::-1]
    figure, axis = plt.subplots(figsize=(9.6, 5.2))
    axis.barh(
        positive["feature"],
        positive["importance_mean"],
        color=TEAL,
        alpha=0.9,
    )
    axis.set_xlabel("Drop in average precision when permuted")
    axis.set_title(
        "Permutation importance | positive contributors",
        loc="left",
        fontsize=13,
        fontweight="bold",
    )
    axis.text(
        0.0,
        1.01,
        "Correlated features can show negative values; only positive contributions are plotted.",
        transform=axis.transAxes,
        fontsize=8,
        color=SLATE,
    )
    _clean_axis(axis, "x")
    _save(figure, path)


def _pdf_styles() -> Any:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="HeroKicker",
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10,
            textColor=colors.HexColor(TEAL_LIGHT),
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeroTitle",
            fontName="Helvetica-Bold",
            fontSize=27,
            leading=30,
            textColor=colors.white,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeroSub",
            fontName="Helvetica",
            fontSize=9.6,
            leading=13,
            textColor=colors.HexColor("#CCFBF1"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="KickerDark",
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10,
            textColor=colors.HexColor(TEAL),
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=15,
            textColor=colors.HexColor(TEAL),
            spaceBefore=8,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            fontName="Helvetica",
            fontSize=9.2,
            leading=12.6,
            textColor=colors.HexColor(INK),
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Callout",
            fontName="Helvetica",
            fontSize=8.6,
            leading=11.8,
            textColor=colors.HexColor("#134E4A"),
            backColor=colors.HexColor(TEAL_PALE),
            borderColor=colors.HexColor(TEAL_LIGHT),
            borderWidth=0.7,
            borderPadding=7,
            spaceBefore=4,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CSBullet",
            fontName="Helvetica",
            fontSize=8.8,
            leading=12,
            textColor=colors.HexColor(INK),
            leftIndent=10,
            bulletIndent=2,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Flow",
            fontName="Helvetica",
            fontSize=7.9,
            leading=10.2,
            textColor=colors.HexColor(INK),
        )
    )
    return styles


def _pdf_table(
    rows: list[list[str]],
    widths: list[float],
    *,
    font_size: float = 7.8,
    align_right_from: int = 1,
) -> Table:
    table = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]
    for column in range(align_right_from, len(widths)):
        style.append(("ALIGN", (column, 0), (column, -1), "RIGHT"))
    table.setStyle(TableStyle(style))
    return table


def _pdf_image(path: Path, width: float) -> Image:
    from PIL import Image as PillowImage

    with PillowImage.open(path) as image:
        aspect = image.height / image.width
    return Image(str(path), width=width, height=width * aspect)


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(GRID))
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.4)
    canvas.setFillColor(colors.HexColor(SLATE))
    canvas.drawString(
        18 * mm,
        9 * mm,
        "ChainSignal | public physical-activity proxy; economics illustrative, not audited savings",
    )
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"{doc.page}")
    canvas.restoreState()


def make_executive_report(
    config: dict[str, Any],
    artifacts: dict[str, Any],
    figures: dict[str, Path],
    output: Path,
) -> None:
    styles = _pdf_styles()
    event_summary = artifacts["event_summary"]
    metrics = artifacts["metrics"]
    frontier = artifacts["frontier"]
    graph = artifacts["graph"]
    metadata = artifacts["metadata"]
    economics = artifacts["economics"]

    champion = metadata["champion"]
    test_row = metrics[(metrics["split"] == "test") & (metrics["model"] == champion)].iloc[0]
    policy_row = metrics[(metrics["split"] == "policy") & (metrics["model"] == champion)].iloc[0]
    nodes = event_summary[event_summary["kind"] != "corridor"]
    selected_threshold = float(economics["test_threshold"])
    at_watch = frontier.iloc[(frontier["threshold"] - 0.11).abs().argmin()]
    at_review = frontier.iloc[(frontier["threshold"] - 0.20).abs().argmin()]
    program_net = float(economics["event_protected_value_usd"]) - float(
        economics["test_review_cost_usd"]
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=14 * mm,
        bottomMargin=18 * mm,
        title="ChainSignal - Executive Report",
        author="ChainSignal Project",
        subject="China-EU container corridor early-warning cockpit",
    )
    story: list[Any] = []

    header = Table(
        [
            [Paragraph("TSINGHUA IMIS | PORTFOLIO CASE STUDY", styles["HeroKicker"])],
            [Paragraph("ChainSignal", styles["HeroTitle"])],
            [
                Paragraph(
                    "A rigorous feasibility study of public-data early warning on a China-EU container "
                    "corridor: calibrated stress probabilities, event replay, and an explicit review-cost model.",
                    styles["HeroSub"],
                )
            ],
        ],
        colWidths=[A4[0] - 36 * mm],
    )
    header.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL)),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
            ]
        )
    )
    story.append(header)
    story.append(Spacer(1, 8))

    story.append(Paragraph("DECISION MEMO", styles["KickerDark"]))
    story.append(
        Paragraph(
            f"On a 2024-2026 out-of-time test, the calibrated model ranks "
            f"{int(test_row['n']):,} node-days at "
            f"<b>PR-AUC {test_row['pr_auc']:.3f}</b> against a <b>{test_row['prevalence']:.1%}</b> "
            f"base rate, with <b>ROC-AUC {test_row['roc_auc']:.3f}</b> and <b>ECE "
            f"{test_row['ece']:.4f}</b>. At the selected <b>{selected_threshold:.4f}</b> cutoff it "
            f"catches <b>{test_row['recall']:.1%}</b> of stress onsets at "
            f"<b>{test_row['precision']:.1%}</b> precision, producing "
            f"{int(test_row['alerts']):,} alert-days that collapse into "
            f"<b>{int(economics['test_episodes'])}</b> reviewable episodes. In the event replay, "
            "Shanghai 2022 is detected, while Suez 2021 and the Red Sea diversion are missed. The "
            "honest read is that public port-call data is a watchlist signal, not a standalone "
            "early-warning product.",
            styles["Body"],
        )
    )

    kpi_rows = [
        ["PR-AUC", f"{test_row['pr_auc']:.3f}", "ROC-AUC", f"{test_row['roc_auc']:.3f}"],
        ["Recall", f"{test_row['recall']:.1%}", "Precision", f"{test_row['precision']:.1%}"],
        [
            "Review episodes",
            f"{int(economics['test_episodes'])}",
            f"Program net @{selected_threshold:.4f}",
            _money(program_net),
        ],
    ]
    kpi = Table(kpi_rows, colWidths=[40 * mm, 34 * mm, 44 * mm, 34 * mm], hAlign="LEFT")
    kpi.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (0, -1), 7.4),
                ("FONTSIZE", (2, 0), (2, -1), 7.4),
                ("FONTSIZE", (1, 0), (1, -1), 11.5),
                ("FONTSIZE", (3, 0), (3, -1), 11.5),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor(SLATE)),
                ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor(SLATE)),
                ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor(TEAL)),
                ("TEXTCOLOR", (3, 0), (3, -1), colors.HexColor(TEAL)),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, -1), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL_PALE)),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(TEAL_LIGHT)),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.white),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi)
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>What it is:</b> a reproducible test of whether public physical-activity data can "
            "support corridor early warning, with graph propagation, calibrated probabilities, event "
            "replay, and a review-cost model. <b>What it is not:</b> a deployed product, a TEU "
            "forecast, or a claim of audited savings. The weak absolute PR-AUC is the finding: daily "
            "port calls are noisy, and a 4% base rate is hard to rank.",
            styles["Callout"],
        )
    )

    story.append(Paragraph("1 | The decision problem", styles["Section"]))
    story.append(
        Paragraph(
            "A China-EU container booking crosses a sequence of ports and chokepoints. Operations "
            "teams see their own bookings, not the corridor. A blockage at Suez, a lockdown at "
            "Shanghai, or a Red Sea diversion changes transit time and cost before it appears in "
            'quarterly financials. The decision is not "will freight fall?" but "which node is '
            'under stress, how early, and is a review worth $2,500?" ChainSignal scores every '
            "node-day, propagates chokepoint stress to dependent ports, and turns consecutive alert "
            "days into one reviewable episode.",
            styles["Body"],
        )
    )
    for text in (
        "<b>Label the onset, not the level.</b> A node-day is positive when the next seven days "
        "average at least 20% below its trailing 28-day median, with at least five daily movements. "
        "The 20% threshold yields 4.3% prevalence in train and 4.0% in test; 30% was too rare to "
        "calibrate.",
        "<b>Propagate the corridor.</b> Each port inherits the maximum, mean, and minimum stress of "
        "the chokepoints on its route; each chokepoint sees the share of dependent ports under "
        "stress. The graph ablation adds about 1.3 PR points over core activity features, but the "
        "full model does not beat the no-graph variant; the difference is within noise.",
        "<b>Score the decision.</b> Isotonic calibration is fitted on 2023 H1, the cutoff is chosen "
        "on 2023 H2, and consecutive alert-days collapse into one $2,500 review episode. The test "
        "set is never used for selection. The selected model is a logistic regression, not a "
        "gradient-boosted tree.",
    ):
        story.append(Paragraph(text, styles["CSBullet"], bulletText="\u2022"))
    story.append(Spacer(1, 6))
    story.append(Paragraph("HOW THE SYSTEM DECIDES", styles["KickerDark"]))
    flow_rows = [
        [
            Paragraph(
                "<b>1. Ingest</b><br/>Daily port calls, chokepoint transits, pageviews, and hazard "
                "events. Raw files carry checksums and a manifest.",
                styles["Flow"],
            ),
            Paragraph(
                "<b>2. Engineer</b><br/>Activity ratios, robust z-scores, calendar effects, route "
                "propagation, and attention context, all aligned to date t.",
                styles["Flow"],
            ),
            Paragraph(
                "<b>3. Calibrate</b><br/>Logistic regression plus isotonic calibration on 2023 H1. "
                "The cutoff is selected on 2023 H2, never on test.",
                styles["Flow"],
            ),
            Paragraph(
                "<b>4. Triage</b><br/>Consecutive alert-days become one review episode. Watch at "
                "0.11, review at 0.20, escalate only with human confirmation.",
                styles["Flow"],
            ),
        ]
    ]
    flow = Table(flow_rows, colWidths=[43 * mm] * 4, hAlign="LEFT")
    flow.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL_PALE)),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(TEAL_LIGHT)),
                ("INNERGRID", (0, 0), (-1, -1), 2.0, colors.white),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(flow)

    story.append(PageBreak())
    story.append(Paragraph("1.1 | The corridor and the data", styles["Section"]))
    story.append(
        Paragraph(
            "The corridor is a stylised 21-port, 10-chokepoint network. It is not a carrier schedule "
            "or a routing engine. PortWatch supplies daily port calls and chokepoint transits; "
            "Wikimedia supplies public attention; the disruption table supplies active-hazard "
            "features. The model sees physical activity and context, never bookings or TEU.",
            styles["Body"],
        )
    )
    story.append(_pdf_image(figures["corridor_map"], width=168 * mm))
    story.append(Spacer(1, 2))
    data_rows = [
        ["Input", "Coverage", "Use"],
        [
            "PortWatch daily panel",
            "89,548 node-days | 31 nodes",
            "Port calls and chokepoint transits",
        ],
        ["Wikimedia pageviews", "88,150 rows | 31 articles", "Public-attention context"],
        ["PortWatch disruptions", "132 hazard events", "Active-event features"],
        ["Model features", "61 node-day features", "Activity, calendar, graph, attention"],
    ]
    story.append(_pdf_table(data_rows, [52 * mm, 56 * mm, 64 * mm]))
    story.append(Spacer(1, 2))
    story.append(
        Paragraph(
            "PortWatch counts vessel calls and transits, not TEU. It is a physical-activity proxy "
            "for disruption, not a volume forecast. Pageviews are an attention proxy, not a demand "
            "signal; GDELT was evaluated but returned HTTP 429 from the build environment and is "
            "not in the verified results.",
            styles["Callout"],
        )
    )
    split_rows = [
        ["Design choice", "Specification"],
        ["Target", "7-day forward mean <= 80% of trailing 28-day median"],
        ["Eligibility", "Baseline >= 5 daily calls or transits"],
        ["Train", "2019-01 to 2022-12 | 41,298 rows | 4.3% positive"],
        ["Calibration", "2023 H1 | 5,287 rows | 3.2% positive"],
        ["Policy", "2023 H2 | 5,448 rows | 6.4% positive"],
        [
            "Test",
            f"2024-01 to 2026-11 | {int(test_row['n']):,} rows | "
            f"{test_row['prevalence']:.1%} positive",
        ],
    ]
    story.append(_pdf_table(split_rows, [44 * mm, 128 * mm], align_right_from=2))
    story.append(Spacer(1, 2))
    story.append(
        Paragraph(
            "The label is intentionally about persistence, not a single bad day: a one-day dip is "
            "noise for an operations team, while a week below 80% of normal is a reviewable event.",
            styles["Body"],
        )
    )
    story.append(Spacer(1, 4))
    story.append(Paragraph("GRAPH HUBS", styles["KickerDark"]))
    lookup = {node.id: node.name for node in config_nodes(config)}
    graph_rows = [["Node", "Degree", "Betweenness", "Dependent ports"]]
    for _, row in graph.head(5).iterrows():
        graph_rows.append(
            [
                lookup.get(str(row["node_id"]), str(row["node_id"])),
                f"{int(row['node_degree'])}",
                f"{row['node_betweenness']:.3f}",
                f"{int(row['dependent_ports'])}",
            ]
        )
    story.append(_pdf_table(graph_rows, [58 * mm, 26 * mm, 34 * mm, 38 * mm]))

    story.append(PageBreak())
    story.append(Paragraph("2 | Model evidence", styles["Section"]))
    story.append(
        Paragraph(
            f"The champion is an L2 logistic regression with isotonic calibration fitted on 2023 H1 "
            f"and a cutoff selected on 2023 H2. On the 2024-2026 test set it reaches PR-AUC "
            f"<b>{test_row['pr_auc']:.3f}</b>, ROC-AUC <b>{test_row['roc_auc']:.3f}</b>, Brier "
            f"<b>{test_row['brier']:.4f}</b>, and ECE <b>{test_row['ece']:.4f}</b>. The policy-half "
            f"PR-AUC is <b>{policy_row['pr_auc']:.3f}</b>; the test PR-AUC falls to "
            f"<b>{test_row['pr_auc']:.3f}</b>, still above the 4.0% base rate but far from a strong "
            "ranker. A transparent rule that ranks by the current 7-day robust z-score reaches "
            "PR-AUC 0.120 on the policy half; the model is about 34% higher, not a step change. The "
            "weak absolute PR-AUC is the finding: a 4% base rate and noisy daily port calls limit "
            "seven-day-ahead discrimination.",
            styles["Body"],
        )
    )
    metric_rows = [["Model", "Split", "PR-AUC", "ROC-AUC", "Brier", "ECE", "Precision", "Recall"]]
    for _, row in metrics[
        (metrics["model"].isin([champion, "Gradient boosting", "Logistic regression", "Rule: -z7"]))
        & (metrics["split"].isin(["policy", "test"]))
    ].iterrows():
        scored = row["model"] == champion or float(row["threshold"]) != 0.5
        metric_rows.append(
            [
                str(row["model"])[:31],
                str(row["split"]),
                f"{row['pr_auc']:.3f}",
                f"{row['roc_auc']:.3f}",
                f"{row['brier']:.4f}" if pd.notna(row["brier"]) else "-",
                f"{row['ece']:.4f}" if pd.notna(row["ece"]) else "-",
                f"{row['precision']:.1%}" if scored else "-",
                f"{row['recall']:.1%}" if scored else "-",
            ]
        )
    story.append(
        _pdf_table(
            metric_rows,
            [48 * mm, 14 * mm, 18 * mm, 19 * mm, 17 * mm, 17 * mm, 20 * mm, 19 * mm],
        )
    )
    story.append(Spacer(1, 4))
    story.append(_pdf_image(figures["model_quality"], width=172 * mm))
    story.append(Spacer(1, 2))
    ablation_rows = [["Variant", "PR-AUC", "ROC-AUC", "Read"]]
    ablation_reads = {
        "core only": "Activity only",
        "no attention": "Attention is neutral on test",
        "no graph": "Graph ablation is 1.3 PR points above core",
    }
    for _, row in metrics[
        (metrics["split"] == "test") & (metrics["model"].str.startswith("Ablation"))
    ].iterrows():
        variant = str(row["model"]).replace("Ablation: ", "")
        ablation_rows.append(
            [
                variant,
                f"{row['pr_auc']:.3f}",
                f"{row['roc_auc']:.3f}",
                ablation_reads.get(variant, ""),
            ]
        )
    ablation_rows.append(
        [
            "Full model",
            f"{test_row['pr_auc']:.3f}",
            f"{test_row['roc_auc']:.3f}",
            "Selected",
        ]
    )
    story.append(_pdf_table(ablation_rows, [52 * mm, 22 * mm, 24 * mm, 74 * mm]))
    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            "The honest read: activity persistence does most of the work. Removing graph features "
            "costs about 1.3 PR points relative to the core ablation, but the full model does not "
            "beat the no-graph variant; the gap is within noise. Removing attention features changes "
            "nothing on the test set. Attention is kept as a cheap, explainable context layer, not "
            "because it is the edge.",
            styles["Callout"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("3 | Event replay", styles["Section"]))
    story.append(
        Paragraph(
            "Each replay model is refit with data that ends 30 days before the event, so no forward "
            "label can reach the shock. The first alert is measured after the event start; the lead "
            "to trough is measured from that alert to the lowest forward 7-day mean in the event "
            "window. The distinction matters: the model detects the physical onset, not the press "
            "release that preceded it.",
            styles["Body"],
        )
    )
    story.append(_pdf_image(figures["event_replay"], width=172 * mm))
    story.append(Spacer(1, 3))
    event_rows = [
        ["Event", "Node", "Cutoff", "First alert", "Latency", "Lead to trough", "Max prob"]
    ]
    for _, row in nodes.iterrows():
        event_rows.append(
            [
                str(row["event_id"]),
                str(row["node_name"])[:18],
                f"{row['threshold']:.3f}",
                str(row["first_alert"]) if pd.notna(row["first_alert"]) else "-",
                f"{int(row['detection_latency_days'])} d"
                if pd.notna(row["detection_latency_days"])
                else "missed",
                f"{int(row['lead_days_trough'])} d" if pd.notna(row["lead_days_trough"]) else "-",
                f"{row['max_prob_in_event']:.2f}",
            ]
        )
    story.append(
        _pdf_table(
            event_rows,
            [28 * mm, 31 * mm, 16 * mm, 22 * mm, 18 * mm, 27 * mm, 18 * mm],
        )
    )
    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            "The replay is deliberately separate from the policy model: each event gets a "
            "class-balanced gradient-boosted model refit on data that ends 30 days before the shock, "
            "and its cutoff is chosen on the pre-event window (50% precision target, max-F1 "
            "fallback). Under those event-specific cutoffs, Shanghai 2022 is detected: Ningbo alerts "
            "one day after onset and 60 days before its trough, and Shanghai alerts four days after "
            "onset and 28 days before its trough. Suez 2021 and the Red Sea diversion are missed "
            "because their maxima (0.087 and 0.118) stay below their cutoffs (0.50 and 0.15).",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "The result is cutoff-sensitive. Applying a common 0.11 cutoff to the same event scores "
            "would catch the Red Sea three days after onset and 21 days before the Bab el-Mandeb "
            "trough, but would still miss Suez (max 0.087). On the policy test, 0.11 yields "
            f"{int(at_watch['episodes'])} episodes at {at_watch['precision']:.1%} precision. That "
            "sensitivity is why the operating recommendation is a watchlist with human triage, not "
            "an automated action system.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "The product claim is therefore narrow and defensible: ChainSignal shortens the time "
            "between a prolonged physical disruption and a quantified, cross-node view of it. It "
            "does not reliably predict short blockages, announcements, accidents, or policy, and it "
            "should not be sold as a standalone warning system.",
            styles["Callout"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("4 | Operating economics", styles["Section"]))
    story.append(
        Paragraph(
            "The cost model is deliberately explicit. One review episode costs $2,500. The value "
            "model assumes $500M of annual freight exposure, 10% reroutable, a 35% loss rate "
            "(15% expedite premium plus 20% stockout margin), and at most 14 protected days. Those "
            f"are assumptions, not measured savings. At the selected {selected_threshold:.4f} cutoff, "
            f"the test period produces <b>{int(economics['test_episodes'])}</b> episodes and "
            f"<b>{_money(economics['test_review_cost_usd'])}</b> of review. The event replay, using "
            "its own pre-event cutoffs, detects only Shanghai 2022 and protects "
            f"<b>{_money(economics['event_protected_value_usd'])}</b>; charging all test review "
            f"against that one detected event gives a program net of <b>{_money(program_net)}</b>. "
            f"The 0.11 watchlist sits on the same test plateau "
            f"({int(at_watch['episodes'])} episodes, {_money(at_watch['review_cost_usd'])}) and "
            "catches the Red Sea in the event scores, but Shanghai's lead shrinks to seven days, so "
            "protected value does not double. Under these assumptions the program is not "
            "self-funding; it is a watchlist that needs human triage and a pilot.",
            styles["Body"],
        )
    )
    story.append(_pdf_image(figures["threshold_frontier"], width=172 * mm))
    story.append(Spacer(1, 3))
    frontier_rows = [
        ["Cutoff", "Alert-days", "Episodes", "Episode precision", "Recall", "Review cost"]
    ]
    table_thresholds = [0.05, 0.11, selected_threshold, 0.125, 0.20, 0.30]
    for target in table_thresholds:
        row = frontier.iloc[(frontier["threshold"] - target).abs().argmin()]
        frontier_rows.append(
            [
                f"{row['threshold']:.4f}",
                f"{int(row['alert_days']):,}",
                f"{int(row['episodes'])}",
                f"{row['episode_precision']:.1%}",
                f"{row['recall']:.1%}",
                _money(row["review_cost_usd"]),
            ]
        )
    story.append(
        _pdf_table(
            frontier_rows,
            [20 * mm, 26 * mm, 22 * mm, 38 * mm, 22 * mm, 28 * mm],
        )
    )
    story.append(Spacer(1, 4))
    story.append(Paragraph("Recommendation", styles["Section"]))
    for text in (
        f"<b>Watchlist at 0.11:</b> {int(at_watch['episodes'])} episodes and "
        f"{_money(at_watch['review_cost_usd'])} review. It catches the Red Sea three days after "
        "onset and Shanghai seven days before its trough, but misses Suez. The queue is too "
        "expensive to run without a triage layer.",
        f"<b>Policy cutoff at {selected_threshold:.4f}:</b> selected on 2023 H2; "
        f"{int(economics['test_episodes'])} episodes and "
        f"{_money(economics['test_review_cost_usd'])} review on test. The Red Sea event score peaks "
        "at 0.118, just below it, so the policy cutoff does not automatically catch that event.",
        f"<b>Review at 0.20:</b> {int(at_review['episodes'])} episodes, "
        f"{at_review['episode_precision']:.0%} episode precision, "
        f"{_money(at_review['review_cost_usd'])} review. It catches no replayed event at that "
        "cutoff, so it is a monitoring tier, not an action tier.",
        "<b>Do not deploy standalone:</b> the event replay protects "
        f"{_money(economics['event_protected_value_usd'])} for one detected event, while test review "
        f"at {selected_threshold:.4f} costs {_money(economics['test_review_cost_usd'])}, so the "
        f"program net is {_money(program_net)} under the illustrative assumptions. A carrier or "
        "forwarder pilot with booking-level outcomes is required before any savings claim.",
    ):
        story.append(Paragraph(text, styles["CSBullet"], bulletText="\u2022"))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Limitations", styles["Section"]))
    story.append(
        Paragraph(
            "No TEU, no bookings, no carrier schedules, no inventory. PortWatch is a public proxy. "
            "Wikimedia pageviews are an attention proxy, not a demand signal. GDELT was evaluated "
            "but returned HTTP 429 from the build environment, so it is not in the verified results. "
            f"The model is a weak ranker (test PR-AUC {test_row['pr_auc']:.3f}), the event replay "
            "catches one of three events under its own cutoffs, and the economics are illustrative. "
            "There is no live pilot, no causal claim, and no protected-attribute analysis because the "
            "data has none. The next step is a carrier or forwarder pilot with booking-level outcomes, "
            "AIS, and port-queue data.",
            styles["Callout"],
        )
    )

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    artifacts = _load(config)
    figures_dir = artifacts["reports"] / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "corridor_map": figures_dir / "corridor_map.png",
        "model_quality": figures_dir / "model_quality.png",
        "alert_timeline": figures_dir / "alert_timeline.png",
        "event_replay": figures_dir / "event_replay.png",
        "threshold_frontier": figures_dir / "threshold_frontier.png",
        "feature_importance": figures_dir / "feature_importance.png",
    }

    make_corridor_map(config, artifacts["test"], figures["corridor_map"])
    make_model_quality(artifacts["test"], artifacts["pr_curve"], figures["model_quality"])
    make_alert_timeline(artifacts["test"], figures["alert_timeline"])
    make_event_replay(artifacts["events"], config, figures["event_replay"])
    make_threshold_frontier(
        artifacts["frontier"],
        figures["threshold_frontier"],
        selected_threshold=float(artifacts["economics"]["test_threshold"]),
    )
    make_feature_importance(artifacts["importance"], figures["feature_importance"])
    make_executive_report(config, artifacts, figures, artifacts["reports"] / "executive_report.pdf")
    print(f"figures -> {figures_dir}")
    print(f"pdf -> {artifacts['reports'] / 'executive_report.pdf'}")


if __name__ == "__main__":
    main()
