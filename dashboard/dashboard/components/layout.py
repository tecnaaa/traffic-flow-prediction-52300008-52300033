from __future__ import annotations

import streamlit as st

from dashboard.utils.data import DataBundle


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.8rem; padding-bottom: 3rem; }
        [data-testid="stMetric"] {
            background: #ffffff; border: 1px solid #e6edf5;
            padding: 1rem 1.1rem; border-radius: 14px;
            box-shadow: 0 3px 14px rgba(30, 64, 120, .05);
        }
        [data-testid="stSidebar"] { border-right: 1px solid #e9eef5; }
        div[data-testid="stAlert"] { border-radius: 12px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_data_status(bundle: DataBundle) -> None:
    for message in bundle.errors:
        st.error(message)
    if bundle.tensor is not None:
        st.success(
            f"PeMSD8 loaded · {bundle.tensor.shape[0]:,} time steps · "
            f"{bundle.tensor.shape[1]:,} sensors · 5-minute intervals"
        )
