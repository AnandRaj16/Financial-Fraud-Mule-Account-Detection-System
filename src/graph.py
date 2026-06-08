"""Identity-linkage graph to surface mule *rings*.

Mules rarely operate alone -- they are recruited into farms that reuse the same
infrastructure. The strongest device-independent link available in this dataset
is the **full IP address** (``card_last_4`` only has 10k possible values and
collides across 57k users, so it is noise).

We build a bipartite graph of ``user`` <-> ``ip`` nodes, take connected
components, and derive per-account ring features:

* ``ip_ring_size``          -- number of distinct accounts in the same component
* ``shares_ip``             -- whether the account shares an IP with anyone
* ``max_users_per_ip``      -- biggest crowd on any single IP this account used
* ``ring_fraud_rate``       -- fraud rate among the *other* accounts in the ring
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from . import config

PLACEHOLDER_IP = "0.0.0.0"


def build_ring_features(df: pd.DataFrame, labels: pd.Series | None = None) -> pd.DataFrame:
    """Return one row per ``user_id`` with IP-ring graph features.

    ``labels`` (optional) maps user_id -> is_fraud and is used only to compute a
    leakage-safe ``ring_fraud_rate`` (each account sees the rate of *others*).
    """
    pairs = df.loc[df["ip_address"] != PLACEHOLDER_IP, [config.ID_COL, "ip_address"]].drop_duplicates()

    # distinct users per IP -> "crowd size" on an IP
    users_per_ip = pairs.groupby("ip_address")[config.ID_COL].nunique()
    pairs = pairs.assign(users_on_ip=pairs["ip_address"].map(users_per_ip))
    max_users_per_ip = pairs.groupby(config.ID_COL)["users_on_ip"].max()

    # bipartite graph: user nodes + ip nodes
    G = nx.Graph()
    G.add_edges_from(
        zip("U:" + pairs[config.ID_COL].astype(str), "I:" + pairs["ip_address"].astype(str))
    )

    ring_size = {}
    ring_members = {}
    for comp in nx.connected_components(G):
        users = [n[2:] for n in comp if n.startswith("U:")]
        size = len(users)
        for u in users:
            ring_size[u] = size
            ring_members[u] = users

    all_users = df[config.ID_COL].unique()
    feat = pd.DataFrame(index=pd.Index(all_users, name=config.ID_COL))
    feat["ip_ring_size"] = pd.Series(ring_size).reindex(all_users).fillna(1).astype(int).values
    feat["max_users_per_ip"] = max_users_per_ip.reindex(all_users).fillna(1).astype(int).values
    feat["shares_ip"] = (feat["ip_ring_size"] > 1).astype(int)

    # leakage-safe ring fraud rate (excludes the account itself)
    if labels is not None:
        lbl = labels.to_dict()
        rates = {}
        for u in all_users:
            members = [m for m in ring_members.get(u, []) if m != u]
            if members:
                rates[u] = float(np.mean([lbl.get(m, 0) for m in members]))
            else:
                rates[u] = 0.0
        feat["ring_fraud_rate"] = pd.Series(rates).reindex(all_users).fillna(0.0).values

    return feat.reset_index()


if __name__ == "__main__":
    from .data import clean_transactions, load_raw
    from .features import build_account_features

    clean = clean_transactions(load_raw())
    accounts = build_account_features(clean)
    labels = accounts.set_index(config.ID_COL)[config.TARGET]
    rings = build_ring_features(clean, labels)

    shared = rings[rings["shares_ip"] == 1]
    print("accounts sharing an IP: %d (%.2f%%)" % (len(shared), len(shared) / len(rings) * 100))
    print("largest ring:", rings["ip_ring_size"].max())
    merged = rings.merge(accounts[[config.ID_COL, config.TARGET]], on=config.ID_COL)
    print("fraud rate | shares_ip=1: %.2f%%" % (merged[merged.shares_ip == 1][config.TARGET].mean() * 100))
    print("fraud rate | shares_ip=0: %.2f%%" % (merged[merged.shares_ip == 0][config.TARGET].mean() * 100))
