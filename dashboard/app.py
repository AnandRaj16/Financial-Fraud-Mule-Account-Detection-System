"""Streamlit analyst dashboard for mule-account detection.

Run:  streamlit run dashboard/app.py

Shows model performance, a ranked queue of suspicious accounts with reason codes,
the score distribution, and the mule-ring graph.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from src import config
from src.data import clean_transactions, load_raw
from src.graph import PLACEHOLDER_IP

st.set_page_config(page_title="Mule Account Detection", layout="wide")


@st.cache_data
def load_scored() -> pd.DataFrame:
    return pd.read_csv(config.SCORED_ACCOUNTS_FILE)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(config.METRICS_FILE.read_text())


@st.cache_data
def load_ip_pairs() -> pd.DataFrame:
    clean = clean_transactions(load_raw())
    return clean.loc[clean["ip_address"] != PLACEHOLDER_IP, ["user_id", "ip_address"]].drop_duplicates()


st.title("🛡️ Mule Account Detection")

if not config.SCORED_ACCOUNTS_FILE.exists():
    st.error("No scored accounts found. Run `python train.py` first.")
    st.stop()

scored = load_scored()
metrics = load_metrics()

# ---- KPI row -------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Accounts", f"{metrics['n_accounts']:,}")
c2.metric("Mule rate", f"{metrics['mule_rate'] * 100:.2f}%")
c3.metric("PR-AUC (hybrid)", f"{metrics['pr_auc_hybrid']:.3f}")
c4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
c5.metric(
    f"Recall @ top {int(metrics['review_budget'] * 100)}%",
    f"{metrics['recall_at_budget'] * 100:.1f}%",
)

tab_queue, tab_perf, tab_ring = st.tabs(["🚨 Review queue", "📊 Performance", "🕸️ Mule rings"])

# ---- Review queue --------------------------------------------------------
with tab_queue:
    st.subheader("Highest-risk accounts")
    min_score = st.slider("Minimum mule score", 0.0, 1.0, 0.5, 0.01)
    view = scored[scored["mule_score"] >= min_score].copy()
    st.write(f"{len(view):,} accounts at or above this score.")
    st.dataframe(
        view.head(300),
        use_container_width=True,
        column_config={"mule_score": st.column_config.ProgressColumn(
            "mule_score", min_value=0.0, max_value=1.0, format="%.3f")},
    )

# ---- Performance ---------------------------------------------------------
with tab_perf:
    st.subheader("Model comparison (test PR-AUC)")
    comp = pd.DataFrame({
        "model": ["Hybrid", "Supervised only", "Unsupervised only"],
        "pr_auc": [metrics["pr_auc_hybrid"], metrics["pr_auc_supervised_only"],
                   metrics["pr_auc_unsupervised_only"]],
    }).set_index("model")
    st.bar_chart(comp)

    fig_dir = config.FIGURES_DIR
    cols = st.columns(2)
    for i, name in enumerate(["pr_curve.png", "confusion_matrix.png",
                              "score_distribution.png", "shap_importance.png"]):
        path = fig_dir / name
        if path.exists():
            cols[i % 2].image(str(path), caption=name)

# ---- Mule rings ----------------------------------------------------------
with tab_ring:
    st.subheader("Accounts linked by a shared IP address")
    pairs = load_ip_pairs()
    shared_ips = pairs.groupby("ip_address")["user_id"].nunique()
    shared_ips = shared_ips[shared_ips > 1]
    st.write(f"{len(shared_ips):,} IPs are shared by multiple accounts.")

    if len(shared_ips) == 0:
        st.info("No shared-IP rings in the data.")
    else:
        top_ips = shared_ips.sort_values(ascending=False).head(40).index
        sub = pairs[pairs["ip_address"].isin(top_ips)]
        G = nx.Graph()
        for _, r in sub.iterrows():
            G.add_edge(f"U:{r['user_id']}", f"IP:{r['ip_address']}")
        fig, ax = plt.subplots(figsize=(9, 7))
        pos = nx.spring_layout(G, seed=42, k=0.5)
        user_nodes = [n for n in G if n.startswith("U:")]
        ip_nodes = [n for n in G if n.startswith("IP:")]
        nx.draw_networkx_nodes(G, pos, nodelist=user_nodes, node_color="#1f77b4", node_size=120, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=ip_nodes, node_color="#d62728",
                               node_shape="s", node_size=180, ax=ax)
        nx.draw_networkx_edges(G, pos, alpha=0.3, ax=ax)
        ax.set_title("Blue = accounts, Red = shared IPs")
        ax.axis("off")
        st.pyplot(fig)
