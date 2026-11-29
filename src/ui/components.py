"""Reusable Streamlit components for DealDesk UI."""

from __future__ import annotations

import streamlit as st


def metric_card(label: str, value: str, delta: str | None = None) -> None:
    """Render a small metric card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
            {f"<div style='font-size:0.75rem;color:#10b981;'>{delta}</div>" if delta else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def source_card(filename: str, score: float | None = None) -> None:
    """Render a single source citation card."""
    score_text = f" (relevance: {score:.3f})" if score is not None else ""
    st.markdown(
        f"""
        <div class="source-box">
            📄 <strong>{filename}</strong>{score_text}
        </div>
        """,
        unsafe_allow_html=True,
    )