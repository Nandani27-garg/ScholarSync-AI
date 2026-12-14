"""Plotly visualization helpers for the RAG Evaluation Dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_metrics_bar_chart(run: dict[str, Any]) -> go.Figure:
    metrics = [
        ("Precision@K", run.get("precision_at_k")),
        ("Recall@K", run.get("recall_at_k")),
        ("Faithfulness", run.get("faithfulness_score")),
        ("Citation Accuracy", run.get("citation_accuracy")),
        ("Answer Relevance", run.get("answer_relevance")),
    ]
    rows = [{"Metric": name, "Score": float(val)} for name, val in metrics if val is not None]
    if not rows:
        rows = [{"Metric": "No Data", "Score": 0.0}]
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Metric",
        y="Score",
        text="Score",
        color="Metric",
        color_discrete_sequence=["#10B981", "#34D399", "#38BDF8", "#F59E0B", "#94A3B8"],
        title=f"RAG Evaluation Metrics (Top-K = {run.get('top_k', 5)})",
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(
        yaxis=dict(range=[0, 1.12], title="Score (0.0 - 1.0)"),
        xaxis_title="",
        showlegend=False,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=50, b=30, l=40, r=20),
        height=360,
    )
    return fig


def build_latency_chart(item_results: list[dict[str, Any]]) -> go.Figure:
    rows = [
        {
            "Query": f"Q{r.get('index', idx)}",
            "Latency (ms)": float(r.get("retrieval_ms", 0.0)),
            "Precision@K": float(r.get("precision_at_k", 0.0)),
        }
        for idx, r in enumerate(item_results, start=1)
    ]
    df = pd.DataFrame(rows)
    fig = px.bar(
        df,
        x="Query",
        y="Latency (ms)",
        color="Precision@K",
        color_continuous_scale="Viridis",
        range_color=[0, 1],
        title="Query Latency & Precision@K",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=50, b=30, l=40, r=20),
        height=340,
    )
    return fig


def build_runs_trend_chart(runs: list[dict[str, Any]]) -> go.Figure:
    ordered = list(reversed(runs))
    rows = []
    for idx, r in enumerate(ordered, start=1):
        rows.append(
            {
                "Run": f"Run #{r.get('id', idx)} (K={r.get('top_k')})",
                "Precision@K": r.get("precision_at_k", 0.0),
                "Recall@K": r.get("recall_at_k", 0.0),
            }
        )
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Run"],
            y=df["Precision@K"],
            mode="lines+markers",
            name="Precision@K",
            line=dict(color="#10B981", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Run"],
            y=df["Recall@K"],
            mode="lines+markers",
            name="Recall@K",
            line=dict(color="#38BDF8", width=2.5),
        )
    )
    fig.update_layout(
        title="Historical Retrieval Quality Across Runs",
        yaxis=dict(range=[0, 1.05]),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=50, b=30, l=40, r=20),
        height=340,
    )
    return fig
