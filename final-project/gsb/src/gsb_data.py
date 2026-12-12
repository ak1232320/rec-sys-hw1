"""Data, development cohorts and features for the GSB final method.

Wall against the official outcomes: `load()` drops every transaction and price dated on or after WALL
(2021-09-01, the official cutoff) while reading, so nothing in this folder except the course evaluator
(and card_pair.py, which tests a pair fixed earlier) can see an official purchase.

Development cohorts copy the package's selection rule at earlier dates: as-of customer metadata, at least
one eligible Buy in the three months before the cutoff, at least three distinct eligible Buy ISINs in the
60 days after it. `check_rule()` is the only place that applies the rule to 2021-09-01; it needs the
official window for that, runs separately (python gsb_data.py <package>) and returns only True/False.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "hw-module-2-1/data_raw/FAR-Trans"
sys.path.insert(0, str(REPO / "hw-module-2-2/src"))
from common import asset_text, text_sha  # noqa: E402
from embeddings import load_tables  # noqa: E402

T, D = pd.Timestamp, pd.Timedelta
WALL = T("2021-09-01")
HORIZON, HISTORY_MONTHS, MIN_BUYS = 60, 3, 3
DISC = 1 / np.log2(np.arange(2, 12))
IDEAL = np.concatenate([[0], np.cumsum(DISC)])


class Store:
    """Starter row policy: exact duplicates and negative transaction IDs are excluded."""

    def __init__(self, wall=WALL):
        read = lambda name: pd.read_csv(DATA / name, dtype=str, encoding="utf-8-sig", keep_default_na=False)
        day = lambda s: pd.to_datetime(s.str[:10])
        tx = read("transactions.csv").drop_duplicates()
        tx = tx[tx.transactionID.astype(int) >= 0].assign(day=lambda x: day(x.timestamp))
        tx = tx[tx.day < wall] if wall is not None else tx
        for c in ("totalValue", "units"):
            tx[c] = pd.to_numeric(tx[c], errors="coerce")
        self.buys, self.sells = (tx[tx.transactionType == k] for k in ("Buy", "Sell"))
        self.assets = read("asset_information.csv").assign(day=lambda x: day(x.timestamp))
        px = read("close_prices.csv").assign(day=lambda x: day(x.timestamp))
        px["closePrice"] = pd.to_numeric(px.closePrice, errors="coerce")
        self.prices = px[px.day < wall] if wall is not None else px
        self.customers = read("customer_information.csv").assign(day=lambda x: day(x.timestamp))
        self.first_meta = self.assets.groupby("ISIN").day.min()
        self.first_price = self.prices[self.prices.closePrice > 0].groupby("ISIN").day.min()
        self.first_customer = self.customers.groupby("customerID").day.min()
        self.e5 = load_tables()[0]["e5_fill"]

    def eligible(self, c):
        return set(self.first_meta[self.first_meta < c].index) & set(self.first_price[self.first_price < c].index)

    def cohort(self, c):
        c = T(c)
        b = self.buys[self.buys.ISIN.isin(self.eligible(c))]
        known = set(self.first_customer[self.first_customer < c].index)
        past = set(b[(b.day >= c - pd.DateOffset(months=HISTORY_MONTHS)) & (b.day < c)].customerID) & known
        ahead = b[(b.day >= c) & (b.day < c + D(days=HORIZON))].groupby("customerID").ISIN.nunique()
        return sorted(past & set(ahead[ahead >= MIN_BUYS].index))


def label_end(c):
    return T(c) + D(days=HORIZON)


def ndcg(order, window):
    """nDCG@10 per customer; order = U x 10 item positions. Relevant assets nobody had bought before stay in the ideal."""
    gain = (np.take_along_axis(window["Y"], order, 1) * DISC).sum(1)
    return gain / IDEAL[np.minimum(window["n_relevant"], 10)]


def top10(scores):
    return np.argsort(-scores, axis=1, kind="stable")[:, :10]          # ties: ISIN order


def window(st, c, users=None):
    """Features of every (customer, asset) at cutoff c. With users=None: a labelled development cohort."""
    c = T(c)
    labelled = users is None
    if labelled and label_end(c) > WALL:
        raise ValueError(f"{c.date()}: the label window crosses the official cutoff")
    users = st.cohort(c) if labelled else list(users)
    elig = st.eligible(c)
    hb = st.buys[(st.buys.day < c) & st.buys.ISIN.isin(elig)]
    hs = st.sells[(st.sells.day < c) & st.sells.ISIN.isin(elig)]
    items = sorted(set(hb.ISIN))                                       # eligible assets somebody has bought
    iu, ii = {u: n for n, u in enumerate(users)}, {a: n for n, a in enumerate(items)}
    hs = hs[hs.ISIN.isin(ii)]
    mb, ms = hb[hb.customerID.isin(iu)], hs[hs.customerID.isin(iu)]
    U, A = len(users), len(items)
    age = lambda x: (c - x.day).dt.days.to_numpy()

    def mat(df, value=None, how="sum", init=0.0):
        m = np.full((U, A), init)
        at = df.customerID.map(iu).to_numpy(int), df.ISIN.map(ii).to_numpy(int)
        v = np.ones(len(df)) if value is None else np.asarray(value(df), float)
        {"sum": np.add, "min": np.minimum, "max": np.maximum}[how].at(m, at, v)
        return m

    def since(df, days):
        return df[df.day >= c - D(days=days)]

    per_asset = lambda s: s.reindex(items).fillna(0).to_numpy(float)
    buyers = lambda df: per_asset(df.groupby("ISIN").customerID.nunique())
    F, P, C = {}, {}, {}
    # --- the customer's own trades in the asset
    F["n_buy"] = mat(mb)
    for w in (7, 30, 60, 90, 180):
        F[f"n_buy_{w}"] = mat(since(mb, w))
    by_day = mb.drop_duplicates(["customerID", "ISIN", "day"])
    for w in (30, 60, 90, 180, 365):
        F[f"buy_days_{w}"] = mat(since(by_day, w))
    F["since_buy"], F["first_buy"] = mat(mb, age, "min", 9999.0), mat(mb, age, "max", -1.0)
    F["since_sell"], F["n_sell"], F["n_sell_90"] = mat(ms, age, "min", 9999.0), mat(ms), mat(since(ms, 90))
    F["since_any"] = np.minimum(F["since_buy"], F["since_sell"])
    F["sold_after"] = (F["since_sell"] < F["since_buy"]).astype(float)
    F["units_net"] = mat(mb, lambda x: x.units.fillna(0)) - mat(ms, lambda x: x.units.fillna(0))
    F["holding"] = (F["units_net"] > 0).astype(float)
    F["decay30"], F["decay90"] = (mat(mb, lambda x, h=h: np.exp(-age(x) / h)) for h in (30, 90))
    F["log_value_365"] = np.log1p(mat(since(mb, 365), lambda x: x.totalValue.fillna(0)))
    gap = np.maximum((F["first_buy"] - F["since_buy"]) / np.maximum(F["n_buy"] - 1, 1), 1)
    F["gap_ratio"] = np.where(F["n_buy"] > 1, F["since_buy"] / gap, -1)
    for w in (30, 90):
        F[f"share_{w}"] = F[f"n_buy_{w}"] / np.maximum(F[f"n_buy_{w}"].sum(1, keepdims=True), 1)
    # --- what other customers do with the asset
    for w in (7, 30, 60, 90, 180, 3650):
        P[f"pop_{w}"], P[f"events_{w}"] = buyers(since(hb, w)), per_asset(since(hb, w).groupby("ISIN").size())
    P["sellers_30"] = buyers(since(hs, 30))
    active = since(hb, 60).groupby("customerID").ISIN.nunique()
    active = set(active[active >= MIN_BUYS].index)                     # the official activity rule, applied to the past
    for w in (14, 30, 60):
        P[f"pop_active_{w}"] = buyers(since(hb, w)[lambda x: x.customerID.isin(active)]) / max(len(active), 1)
    start = c - D(days=2 * HORIZON)
    pairs = lambda x: set(zip(x.customerID, x.ISIN))
    earlier, later = pairs(hb[(hb.day >= start) & (hb.day < start + D(days=HORIZON))]), pairs(since(hb, HORIZON))
    count = lambda s: per_asset(pd.Series([i for _, i in s], dtype=object).value_counts())
    P["rebuy_rate"] = (count(earlier & later) + 1) / (count(earlier) + 4)
    P["growth"] = (P["pop_30"] + 1) / (P["pop_90"] - P["pop_30"] + 2)
    P["buy_sell_30"] = (P["pop_30"] + 1) / (P["sellers_30"] + 1)
    P["asset_age"] = np.array([(c - max(st.first_meta[i], st.first_price[i])).days for i in items], float)
    # --- prices before the cutoff
    px = st.prices[(st.prices.day < c) & st.prices.ISIN.isin(ii)]
    table = px[px.day >= c - D(days=200)].pivot_table(index="day", columns="ISIN", values="closePrice", aggfunc="last")
    table = table.reindex(columns=items).ffill()
    for w in (7, 30, 90, 180):
        old = table[table.index <= c - D(days=w)]
        P[f"return_{w}"] = (table.iloc[-1] / old.iloc[-1] - 1).to_numpy(float) if len(old) else np.full(A, np.nan)
    P["volatility_30"] = table.pct_change(fill_method=None).tail(30).std().to_numpy(float)
    P["price_age"] = np.array([(c - d).days for d in px.groupby("ISIN").day.max().reindex(items)], float)
    last_price = px.sort_values("day").groupby("ISIN").closePrice.last().reindex(items).to_numpy(float)
    last_buy = mb.sort_values(["day", "transactionID"]).groupby(["customerID", "ISIN"]).tail(1)
    at = last_buy.customerID.map(iu).to_numpy(int), last_buy.ISIN.map(ii).to_numpy(int)
    with np.errstate(all="ignore"):
        r = last_price[at[1]] / (last_buy.totalValue / last_buy.units.replace(0, np.nan)).to_numpy(float) - 1
    F["return_since_buy"] = np.zeros((U, A))
    F["return_since_buy"][at] = np.where(np.isfinite(r) & (abs(r) < 1), r, 0.0)
    # --- co-purchases of the last year (EASE and cosine item-kNN)
    last_year = since(hb, 365)
    code = last_year.customerID.astype("category").cat.codes.to_numpy()
    R = np.zeros((code.max() + 1, A), np.float32)
    R[code, last_year.ISIN.map(ii).to_numpy(int)] = 1
    G = (R.T @ R).astype(float)
    for lam in (100, 500):
        inv = np.linalg.inv(G + lam * np.eye(A))
        B = -inv / np.diag(inv)
        np.fill_diagonal(B, 0)
        F[f"ease_{lam}"], F[f"ease_{lam}_recent"] = np.minimum(F["n_buy_180"], 1) @ B, F["decay90"] @ B
    S = G / np.sqrt(np.outer(np.diag(G), np.diag(G)) + 1e-9)
    np.fill_diagonal(S, 0)
    weight = np.maximum(F["decay90"].sum(1, keepdims=True), 1e-9)
    F["knn_recent"] = F["decay90"] @ S / weight
    # --- asset card: frozen mE5 similarity to the customer's purchases, category, sector
    meta = st.assets[st.assets.day < c].sort_values("day").groupby("ISIN").tail(1).set_index("ISIN").reindex(items)
    V = np.array([st.e5.get(text_sha(asset_text(x)), np.zeros(768)) for x in meta.reset_index().to_dict("records")], float)
    unit = lambda m: m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    V = unit(V)
    F["cos_e5"], F["cos_e5_recent"] = unit(F["n_buy"] @ V) @ V.T, unit(F["decay90"] @ V) @ V.T
    for k in ("Stock", "Bond", "MTF"):
        sel = (meta.assetCategory == k).to_numpy()
        P["is_" + k], C["share_" + k] = sel.astype(float), F["decay90"][:, sel].sum(1) / weight[:, 0]
    sector = meta.sector.fillna("").to_numpy()
    F["sector_affinity"] = F["decay90"] @ ((sector[:, None] == sector) & (sector != "")).astype(float) / weight
    # --- the customer
    C["assets"], C["assets_90"] = (F["n_buy"] > 0).sum(1), (F["n_buy_90"] > 0).sum(1)
    C["buys_30"], C["buys_90"], C["sells_90"] = F["n_buy_30"].sum(1), F["n_buy_90"].sum(1), F["n_sell_90"].sum(1)
    C["since_any_buy"] = F["since_buy"].min(1)
    C["repeat_tendency"] = (F["n_buy_180"] > 1).sum(1) / np.maximum((F["n_buy_180"] > 0).sum(1), 1)
    by_user = lambda s, fill: s.reindex(users).fillna(fill).to_numpy(float)
    recent = since(mb, 180)
    C["internet_share"] = by_user(recent.channel.eq("Internet Banking").groupby(recent.customerID).mean(), -1)
    trades = since(pd.concat([mb, ms]), 60).drop_duplicates(["customerID", "day"])
    C["trade_days_60"] = by_user(trades.groupby("customerID").size(), 0)
    profile = st.customers[(st.customers.day < c) & st.customers.customerID.isin(iu)].sort_values("day")
    profile = profile.groupby("customerID").tail(1).set_index("customerID").reindex(users)
    for k in ("customerType", "riskLevel", "investmentCapacity"):
        known = sorted(st.customers[st.customers.day < T("2020-01-01")][k].unique())
        C[k] = profile[k].map({v: n for n, v in enumerate(known)}).fillna(-1).to_numpy(float)

    rank = lambda v: np.argsort(np.argsort(-v, kind="stable"))
    columns = dict(F)
    columns["recency_rank"] = np.argsort(np.argsort(F["since_buy"], 1, kind="stable"), 1)
    columns.update({k: np.tile(v, (U, 1)) for k, v in P.items()})
    columns.update({f"rank_pop_{w}": np.tile(rank(P[f"pop_{w}"]), (U, 1)) for w in (7, 30, 90)})
    columns.update({k: np.repeat(np.asarray(v, float)[:, None], A, 1) for k, v in C.items()})
    # candidates: everything the customer bought before + assets popular now or overall
    popular = (rank(P["pop_30"]) < 50) | (rank(P["pop_90"]) < 50) | (rank(P["pop_7"]) < 30) | (rank(P["pop_3650"]) < 30)
    cand = (F["n_buy"] > 0) | popular[None, :]
    out = {"cutoff": c, "users": users, "items": items, "cand": cand, "names": list(columns),
           "X": np.stack([v[cand] for v in columns.values()], 1).astype(np.float32), "group": cand.sum(1),
           "since_buy": F["since_buy"], "pop_all": P["pop_3650"], "owned": F["n_buy"] > 0}
    if labelled:
        ahead = st.buys[(st.buys.day >= c) & (st.buys.day < label_end(c)) & st.buys.customerID.isin(iu) & st.buys.ISIN.isin(elig)]
        out["n_relevant"] = by_user(ahead.groupby("customerID").ISIN.nunique(), 0).astype(int)
        out["Y"] = np.minimum(mat(ahead[ahead.ISIN.isin(ii)]), 1)
    return out


def latest_buy(w):
    """The starter's latest_buy: own past assets by last Buy date (ties: ISIN), then popularity."""
    return top10(np.where(w["owned"], 1e7 - w["since_buy"], w["pop_all"]))


def check_rule(package):
    st = Store(wall=None)
    return set(st.cohort(WALL)) == set((Path(package) / "users.txt").read_text().split())


if __name__ == "__main__":
    print("selection rule reproduces users.txt:", check_rule(sys.argv[1]))
