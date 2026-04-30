"""
NutriGraph-Reco interactive dashboard.

Sections (tabs):
    1. Dataset Overview        — sizes, distributions, schema
    2. Knowledge Graph Explorer — sub-graph visualisation
    3. Consumer Profile + Recos — pick a consumer → top-K + rationale
    4. Substitution Finder      — pick a product → healthier alternatives
    5. Cohort Insights          — segment-level patterns
    6. Model Performance        — training curves & metrics

Run:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Make project imports work when running from repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loader import load_tables
from src.utils.config import load_config

st.set_page_config(
    page_title="NutriGraph-Reco",
    page_icon="🥣",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.big-num { font-size: 2.4rem; font-weight: 700; line-height: 1; }
.label   { color: #888; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.04em; }
.card    { background: #11151c; border: 1px solid #222a36; border-radius: 12px; padding: 18px; }
hr       { border: 0; border-top: 1px solid #222a36; }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_everything():
    cfg = load_config(ROOT / "config" / "default.yaml")
    tables = load_tables(ROOT / cfg.data.raw_dir)

    # Try loading trained model + recommender (optional)
    rec, artifacts = None, None
    try:
        import torch
        from src.graph.builder import build_hetero_graph
        from src.recommender.engine import load_recommender
        artifacts = build_hetero_graph(
            tables,
            product_similarity_top_k=cfg.graph.product_similarity_top_k,
            add_product_product_similarity=cfg.graph.add_product_product_similarity,
        )
        ckpt = ROOT / cfg.training.ckpt_dir / "best.pt"
        if ckpt.exists():
            rec = load_recommender(str(ckpt), artifacts, tables)
    except Exception as e:
        st.sidebar.warning(f"Recommender not loaded: {e}")

    return cfg, tables, artifacts, rec


cfg, tables, artifacts, recommender = load_everything()

# ---------- Sidebar ---------------------------------------------------
st.sidebar.title("🥣 NutriGraph-Reco")
st.sidebar.caption("Knowledge-graph + GNN food recommender")
st.sidebar.markdown("---")
st.sidebar.metric("Consumers",  f"{len(tables.consumers):,}")
st.sidebar.metric("Products",   f"{len(tables.products):,}")
st.sidebar.metric("Recipes",    f"{len(tables.recipes):,}")
st.sidebar.metric("Purchases",  f"{len(tables.purchases):,}")
st.sidebar.metric("Ratings",    f"{len(tables.ratings):,}")
st.sidebar.markdown("---")
if recommender is None:
    st.sidebar.error("No trained model found. Run\n`python scripts/train.py` first.")
else:
    st.sidebar.success("Model loaded ✓")

# ---------- Tabs ------------------------------------------------------
tab_overview, tab_graph, tab_profile, tab_subs, tab_cohorts, tab_perf = st.tabs([
    "📊 Overview", "🕸 Graph", "👤 Consumer & Recos", "🔁 Substitutions",
    "🧬 Cohorts", "📈 Model",
])


# ======================================================================
#  Tab 1 — Overview
# ======================================================================
with tab_overview:
    st.header("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"<div class='card'><div class='label'>Consumers</div>"
                    f"<div class='big-num'>{len(tables.consumers):,}</div></div>",
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='card'><div class='label'>Products (SKUs)</div>"
                    f"<div class='big-num'>{len(tables.products):,}</div></div>",
                    unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='card'><div class='label'>Purchases</div>"
                    f"<div class='big-num'>{len(tables.purchases):,}</div></div>",
                    unsafe_allow_html=True)
    with c4:
        st.markdown(f"<div class='card'><div class='label'>Recipe ratings</div>"
                    f"<div class='big-num'>{len(tables.ratings):,}</div></div>",
                    unsafe_allow_html=True)

    st.markdown("### Consumer geography")
    fig = px.bar(
        tables.consumers.country.value_counts().reset_index(),
        x="country", y="count", color="country",
        title=None, height=320,
    )
    fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="consumers")
    st.plotly_chart(fig, use_container_width=True)

    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("### Products by category")
        fig = px.pie(tables.products.category.value_counts().reset_index(),
                      values="count", names="category", hole=0.45, height=360)
        st.plotly_chart(fig, use_container_width=True)
    with cc2:
        st.markdown("### Purchases over time")
        ts = tables.purchases.copy()
        ts["month"] = ts.timestamp.dt.to_period("M").astype(str)
        m = ts.groupby(["month", ]).size().reset_index(name="purchases")
        fig = px.line(m, x="month", y="purchases", height=360)
        fig.update_xaxes(showgrid=False); fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Schema")
    schema_md = """
| Table | Rows | Key columns |
|---|---|---|
| `consumers` | {n_c:,} | consumer_id, country, age, dietary_pattern, latent_segments |
| `products` | {n_p:,} | product_id, brand, category, nutri_score, energy/protein/sugar/salt 100g |
| `ingredients` | {n_i:,} | ingredient_id, category, allergen_type, per-100g nutrients |
| `nutrients` | {n_n:,} | nutrient_id, RDI, unit |
| `recipes` | {n_r:,} | recipe_id, cuisine, meal_type, product_ids |
| `product_ingredients` | {n_pi:,} | product_id, ingredient_id, quantity_per_100g |
| `consumer_purchases` | {n_pur:,} | consumer_id, product_id, timestamp, quantity, promo |
| `consumer_recipe_ratings` | {n_rat:,} | consumer_id, recipe_id, rating, cooked, product_overlap |
""".format(
        n_c=len(tables.consumers), n_p=len(tables.products),
        n_i=len(tables.ingredients), n_n=len(tables.nutrients),
        n_r=len(tables.recipes), n_pi=len(tables.product_ingredients),
        n_pur=len(tables.purchases), n_rat=len(tables.ratings),
    )
    st.markdown(schema_md)


# ======================================================================
#  Tab 2 — Graph Explorer
# ======================================================================
with tab_graph:
    st.header("Knowledge Graph Explorer")
    st.caption("Pick a consumer; we'll pull their purchase neighbourhood "
                "and the nutrient/ingredient hops two steps out.")

    consumer_pick = st.selectbox(
        "Consumer", tables.consumers.consumer_id.head(200).tolist(),
        key="g_consumer",
    )

    bought = tables.purchases[tables.purchases.consumer_id == consumer_pick]
    bought = bought.merge(tables.products, on="product_id")
    if len(bought) == 0:
        st.info("This consumer has no purchases.")
    else:
        top_prods = bought.product_id.value_counts().head(8).index.tolist()
        nodes, edges = [], []
        nodes.append({"id": consumer_pick, "label": consumer_pick, "group": "consumer"})
        for pid in top_prods:
            prow = tables.products[tables.products.product_id == pid].iloc[0]
            nodes.append({"id": pid, "label": prow["name"], "group": prow["category"]})
            edges.append({"source": consumer_pick, "target": pid})
            ings = tables.product_ingredients[
                tables.product_ingredients.product_id == pid
            ].head(4)
            for _, ir in ings.iterrows():
                ing_row = tables.ingredients[
                    tables.ingredients.ingredient_id == ir.ingredient_id
                ].iloc[0]
                nodes.append({"id": ir.ingredient_id,
                                "label": ing_row["name"],
                                "group": "ingredient"})
                edges.append({"source": pid, "target": ir.ingredient_id})

        # Deduplicate
        seen = set(); nodes_u = []
        for n in nodes:
            if n["id"] in seen: continue
            seen.add(n["id"]); nodes_u.append(n)

        # Build a Plotly network plot
        from collections import defaultdict
        adj = defaultdict(list)
        for e in edges:
            adj[e["source"]].append(e["target"])
            adj[e["target"]].append(e["source"])

        # Simple radial layout: consumer at centre, products in inner ring,
        # ingredients in outer ring.
        pos = {consumer_pick: (0, 0)}
        n_prods = sum(1 for n in nodes_u if n["group"] not in ("consumer", "ingredient"))
        n_ings = sum(1 for n in nodes_u if n["group"] == "ingredient")
        i_p = i_i = 0
        for n in nodes_u:
            if n["id"] == consumer_pick:
                continue
            if n["group"] == "ingredient":
                a = 2 * np.pi * i_i / max(1, n_ings); i_i += 1
                pos[n["id"]] = (3.0 * np.cos(a), 3.0 * np.sin(a))
            else:
                a = 2 * np.pi * i_p / max(1, n_prods); i_p += 1
                pos[n["id"]] = (1.4 * np.cos(a), 1.4 * np.sin(a))

        fig = go.Figure()
        for e in edges:
            x0, y0 = pos[e["source"]]; x1, y1 = pos[e["target"]]
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines",
                                      line=dict(color="#444", width=1),
                                      hoverinfo="skip", showlegend=False))
        groups = {}
        for n in nodes_u:
            groups.setdefault(n["group"], []).append(n)
        palette = {"consumer": "#fc8d62", "ingredient": "#8da0cb",
                   "Coffee": "#a6d854", "Confectionery": "#e78ac3",
                   "Culinary": "#ffd92f", "Infant Nutrition": "#66c2a5",
                   "Pet Care": "#8da0cb", "Health Science": "#e5c494"}
        for group, items in groups.items():
            fig.add_trace(go.Scatter(
                x=[pos[n["id"]][0] for n in items],
                y=[pos[n["id"]][1] for n in items],
                mode="markers+text",
                marker=dict(size=24 if group == "consumer" else 16,
                              color=palette.get(group, "#888"), line=dict(width=1, color="#222")),
                text=[n["label"] for n in items],
                textposition="bottom center",
                textfont=dict(size=10, color="#ddd"),
                name=group,
                hoverinfo="text",
            ))
        fig.update_layout(
            height=600, showlegend=True,
            xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)


# ======================================================================
#  Tab 3 — Consumer Profile & Recommendations
# ======================================================================
with tab_profile:
    st.header("Consumer Profile + Recommendations")
    if recommender is None:
        st.warning("Train the model first: `python scripts/train.py`")
    else:
        consumer_pick = st.selectbox(
            "Consumer", tables.consumers.consumer_id.tolist(),
            key="p_consumer",
        )
        c = tables.consumers[tables.consumers.consumer_id == consumer_pick].iloc[0]

        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            st.markdown(f"**Country** &nbsp;{c.country} · {c.city}")
            st.markdown(f"**Age** &nbsp;{c.age:.0f} · **Gender** {c.gender}")
            st.markdown(f"**Household** &nbsp;{c.household_size} · "
                        f"**Income** {c.income_bracket}")
        with col2:
            st.markdown(f"**Diet** &nbsp;{c.dietary_pattern}")
            st.markdown(f"**Health** &nbsp;{c.health_conditions or '—'}")
            st.markdown(f"**Activity** &nbsp;{c.activity_level}")
        with col3:
            st.markdown(f"**Latent segments**")
            st.markdown(f"`{c.latent_segments}`")

        st.markdown("---")
        c_purchases = tables.purchases[tables.purchases.consumer_id == consumer_pick]
        c_purchases = c_purchases.merge(tables.products, on="product_id")
        st.markdown(f"### Recent purchases ({len(c_purchases)} total)")
        if len(c_purchases) > 0:
            recent = c_purchases.sort_values("timestamp", ascending=False).head(8)
            st.dataframe(
                recent[["timestamp", "name", "brand", "category", "nutri_score",
                         "quantity", "price_paid_eur", "promotion_applied"]],
                use_container_width=True, hide_index=True,
            )

        st.markdown("---")
        st.markdown("### Top-K recommendations")
        k = st.slider("K", min_value=5, max_value=30, value=12, key="p_k")
        enforce = st.checkbox("Enforce dietary / health constraints",
                                value=True, key="p_enforce")
        recs = recommender.recommend_for_consumer(
            consumer_pick, k=k, enforce_constraints=enforce,
        )
        if not recs:
            st.info("No recommendations after filters.")
        else:
            df = pd.DataFrame([{
                "rank": i + 1,
                "product": r.name,
                "brand": r.brand,
                "category": r.category,
                "nutri_score": r.nutri_score,
                "score": round(r.score, 3),
                "why": r.rationale,
            } for i, r in enumerate(recs)])
            st.dataframe(df, use_container_width=True, hide_index=True)


# ======================================================================
#  Tab 4 — Substitution Finder
# ======================================================================
with tab_subs:
    st.header("Substitution Finder")
    st.caption("Find healthier or constraint-compatible alternatives for a "
                "given Nestlé product, ranked by embedding similarity.")
    if recommender is None:
        st.warning("Train the model first.")
    else:
        prods = tables.products.copy().sort_values(["category", "name"])
        prods["display"] = prods.brand + " — " + prods["name"] + "  (" + prods.category + ")"
        opt = st.selectbox("Source product", prods.display.tolist(), key="sub_src")
        src_pid = prods[prods.display == opt].iloc[0].product_id
        src_row = tables.products[tables.products.product_id == src_pid].iloc[0]

        cA, cB, cC, cD = st.columns(4)
        with cA:
            max_sugar = st.number_input("max sugar (g/100g)", value=float(src_row.sugars_g_100g or 0) * 0.85,
                                        min_value=0.0, step=1.0, key="sub_sugar")
        with cB:
            max_salt = st.number_input("max salt (g/100g)", value=float(src_row.salt_g_100g or 0) * 0.85,
                                        min_value=0.0, step=0.05, key="sub_salt")
        with cC:
            max_satfat = st.number_input("max sat fat (g/100g)", value=float(src_row.sat_fat_g_100g or 0) * 0.85,
                                          min_value=0.0, step=0.5, key="sub_satfat")
        with cD:
            same_cat = st.checkbox("Stay in same category", value=True, key="sub_cat")

        subs = recommender.find_substitutes(
            src_pid, k=10,
            max_sugars_g_100g=max_sugar if max_sugar > 0 else None,
            max_salt_g_100g=max_salt if max_salt > 0 else None,
            max_sat_fat_g_100g=max_satfat if max_satfat > 0 else None,
            same_category=same_cat,
        )
        if not subs:
            st.info("No alternatives match these constraints.")
        else:
            df = pd.DataFrame([{
                "product": s.name,
                "brand": s.brand,
                "category": s.category,
                "nutri_score": s.nutri_score,
                "similarity": round(s.score, 3),
                "trade-off": s.rationale,
            } for s in subs])
            st.dataframe(df, use_container_width=True, hide_index=True)


# ======================================================================
#  Tab 5 — Cohort Insights
# ======================================================================
with tab_cohorts:
    st.header("Cohort Insights")
    st.caption("Segment-level patterns recovered from the synthetic data.")

    pur = tables.purchases.merge(tables.products, on="product_id") \
                          .merge(tables.consumers[["consumer_id", "country",
                                                    "dietary_pattern",
                                                    "latent_segments"]],
                                 on="consumer_id")

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("### Category share by country")
        share = pur.groupby(["country", "category"]).size().reset_index(name="n")
        share["pct"] = share.groupby("country")["n"].transform(lambda v: v / v.sum())
        fig = px.bar(share, x="country", y="pct", color="category",
                      barmode="stack", height=420)
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with s2:
        st.markdown("### Nutri-score mix by dietary pattern")
        m = pur[pur.nutri_score.isin(list("ABCDE"))].copy()
        ns = m.groupby(["dietary_pattern", "nutri_score"]).size().reset_index(name="n")
        ns["pct"] = ns.groupby("dietary_pattern")["n"].transform(lambda v: v / v.sum())
        fig = px.bar(ns, x="dietary_pattern", y="pct", color="nutri_score",
                      barmode="stack", height=420,
                      category_orders={"nutri_score": list("ABCDE")},
                      color_discrete_sequence=["#1a9850", "#91cf60", "#ffffbf",
                                                  "#fc8d59", "#d73027"])
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Average product price by segment (€/SKU)")
    seg_rows = []
    for _, r in pur.iterrows():
        for s in str(r.latent_segments or "").split(";"):
            if s:
                seg_rows.append((s, r.unit_price_eur))
    seg = pd.DataFrame(seg_rows, columns=["segment", "price"])
    seg_avg = seg.groupby("segment").price.agg(["mean", "count"]).reset_index()
    seg_avg = seg_avg.sort_values("mean", ascending=True)
    fig = px.bar(seg_avg, x="mean", y="segment", orientation="h", height=420,
                  text=seg_avg["mean"].round(2))
    fig.update_layout(xaxis_title="avg basket-line price (€)", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)


# ======================================================================
#  Tab 6 — Model performance
# ======================================================================
with tab_perf:
    st.header("Model Performance")
    hist_path = ROOT / cfg.training.ckpt_dir / "history.json"
    test_path = ROOT / cfg.training.ckpt_dir / "test_metrics.json"

    if not hist_path.exists():
        st.warning("No training history found. Train the model first.")
    else:
        history = pd.DataFrame(json.loads(hist_path.read_text()))
        cA, cB = st.columns(2)
        with cA:
            fig = px.line(history, x="epoch", y=["train_loss"],
                            height=320, title="Training loss")
            st.plotly_chart(fig, use_container_width=True)
        with cB:
            fig = px.line(history, x="epoch",
                            y=[c for c in history.columns if c.startswith(("recall@", "ndcg@"))],
                            height=320, title="Validation top-K metrics")
            st.plotly_chart(fig, use_container_width=True)

        if test_path.exists():
            st.markdown("### Final test metrics")
            test = json.loads(test_path.read_text())
            df = pd.DataFrame([{"metric": k, "value": round(v, 4)}
                                 for k, v in test.items()])
            st.dataframe(df, use_container_width=True, hide_index=True)
