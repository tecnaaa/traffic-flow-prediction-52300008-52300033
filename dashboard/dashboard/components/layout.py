from __future__ import annotations

from html import escape

import streamlit as st

from dashboard.utils.data import DataBundle


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        /* Streamlit owns the theme. Disable Chrome's automatic color remapping. */
        :root { color-scheme: only light; }
        .block-container { max-width: 1440px; padding: 3.6rem 2.5rem; }
        .brand { display: flex; align-items: center; gap: 12px; margin: 0 0 16px; }
        .brand-icon {
            display: grid; place-items: center; width: 40px; height: 40px;
            border-radius: 11px; background: #56e1cb; color: #14243a; font-weight: 800;
        }
        .brand strong, .brand small { display: block; }
        .brand small { font-size: .78rem; }
        .page-heading { margin-bottom: 1rem; }
        .page-heading h1 {
            font-size: clamp(1.9rem, 4vw, 3rem);
            line-height: 1.12; letter-spacing: -.035em; padding: 0;
        }
        .page-heading p { margin: .75rem 0 0; max-width: 70ch; }
        [data-testid="stMetric"] {
            background: color-mix(in srgb, currentColor 4%, transparent);
            border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
            min-height: 104px;
            padding: .95rem 1rem; border-radius: 12px;
        }
        [data-testid="stMetricValue"] { font-weight: 730; }
        [data-testid="stPlotlyChart"] {
            background: #fff; border: 1px solid #dfe7f1; border-radius: 12px;
            padding: .35rem .45rem 0; overflow: hidden;
        }
        @media (max-width: 640px) {
            .block-container { padding: 3.4rem 1rem 2rem; }
            [data-testid="stMetric"] { min-height: 88px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_heading(title: str, description: str) -> None:
    st.markdown(
        f'<header class="page-heading"><h1>{escape(title)}</h1>'
        f'<p>{escape(description)}</p></header>',
        unsafe_allow_html=True,
    )


def render_data_status(bundle: DataBundle) -> None:
    for message in bundle.errors:
        st.error(message)
