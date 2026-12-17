import sys
from pathlib import Path

import streamlit as st

if __package__ in (None, ""):
    project_root = str(Path(__file__).resolve().parent.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from dashboard.components.layout import apply_styles


st.set_page_config(
    page_title="Dự báo lưu lượng giao thông · PeMSD8",
    page_icon=":material/traffic:",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_styles()
with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-icon">P8</span>'
        '<div><strong>PeMSD8</strong><small>Đồ án giao thông</small></div></div>',
        unsafe_allow_html=True,
    )

navigation = st.navigation(
    {
        "Khám phá dữ liệu": [
            st.Page("pages/overview.py", title="Tổng quan", icon=":material/dashboard:", default=True),
            st.Page("pages/traffic_map.py", title="Mạng cảm biến", icon=":material/hub:"),
            st.Page("pages/data_analytics.py", title="Phân tích dữ liệu", icon=":material/analytics:"),
            st.Page("pages/hypergraph.py", title="Tương quan cảm biến", icon=":material/grid_on:"),
        ],
        "Mô hình": [
            st.Page("pages/model_evaluation.py", title="Đánh giá mô hình", icon=":material/leaderboard:"),
            st.Page("pages/prediction.py", title="Dự báo trên tập kiểm thử", icon=":material/timeline:"),
        ],
    }
)
navigation.run()
