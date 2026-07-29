import datetime as dt
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sample_data import generate_reviews
from utils import (
    CATEGORY_KEYWORDS, ASPECT_KEYWORDS, CRITICAL_CATEGORIES,
    build_classifier, classify_review, overall_sentiment, aspect_sentiment,
    detect_fake_reviews, generate_merchant_summary, evaluate_alert, draft_support_email,
)

st.set_page_config(
    page_title="ReviewIQ | Product Reviews Categorization & Sentiment Analysis",
    page_icon="🪄",
    layout="wide",
    initial_sidebar_state="expanded",
)

import os

# 1. Get the directory that app.py is currently in
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Join it with the path to your CSS file
css_path = os.path.join(current_dir, "assets", "style.css")

# 3. Open it using the absolute path
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

CATEGORY_CHIP_CLASS = {
    "Product Quality": "chip-quality", "Shipping/Delivery": "chip-shipping",
    "Customer Service": "chip-service", "Pricing/Value": "chip-pricing",
    "Safety": "chip-safety", "Defective Product": "chip-defective",
    "Packaging": "chip-packaging", "Performance": "chip-performance",
    "General Feedback": "chip-general",
}


def chips_html(labels):
    return " ".join(f'<span class="chip {CATEGORY_CHIP_CLASS.get(l, "chip-general")}">{l}</span>' for l in labels)


def sentiment_span(label):
    cls = {"Positive": "sentiment-pos", "Negative": "sentiment-neg", "Neutral": "sentiment-neu"}[label]
    return f'<span class="{cls}">{label}</span>'


# ---------------------------------------------------------------------------
# Data + model loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data():
    return generate_reviews(n=220)


@st.cache_resource(show_spinner=False)
def get_model(texts_tuple):
    return build_classifier(list(texts_tuple))


@st.cache_data(show_spinner=True)
def run_full_pipeline(df: pd.DataFrame):
    df = df.copy()
    model = get_model(tuple(df["review_text"].tolist()))

    categories, cat_scores, sentiments, sent_scores, aspect_results = [], [], [], [], []
    for text in df["review_text"]:
        predicted, _ = classify_review(model, text)
        categories.append([l for l, p in predicted])
        cat_scores.append({l: round(float(p), 3) for l, p in predicted})
        label, score = overall_sentiment(text)
        sentiments.append(label)
        sent_scores.append(score)
        aspect_results.append(aspect_sentiment(text))

    df["categories"] = categories
    df["category_scores"] = cat_scores
    df["sentiment"] = sentiments
    df["sentiment_score"] = sent_scores
    df["aspects"] = aspect_results

    df = detect_fake_reviews(df)

    alerts = []
    for _, row in df.iterrows():
        triggered, critical_hit, positivity = evaluate_alert(row, row["categories"], row["sentiment_score"])
        if triggered:
            email = draft_support_email(row, critical_hit)
            alerts.append({**row.to_dict(), "critical_categories": critical_hit,
                            "positivity": positivity, "draft_email": email})

    return df, model, alerts


uploaded = None
with st.sidebar:
    st.markdown("### 🪄 ReviewIQ Control Panel")
    st.caption("Product Reviews Categorization & Sentiment Analysis — Capstone")
    data_source = st.radio("Data source", ["Use demo dataset (220 reviews)", "Upload my own CSV"])
    if data_source == "Upload my own CSV":
        uploaded = st.file_uploader("CSV with columns: review_id,user_id,product_id,product_name,rating,review_text,verified_purchase,review_date", type="csv")
    st.markdown("---")
    st.markdown("#### Filters")

if uploaded is not None:
    raw_df = pd.read_csv(uploaded)
else:
    raw_df = load_data()

with st.spinner("Training multi-label classifier & running NLP pipeline..."):
    full_df, model, alerts = run_full_pipeline(raw_df)

with st.sidebar:
    products = ["All products"] + sorted(full_df["product_name"].unique().tolist())
    product_filter = st.selectbox("Product", products)
    rating_filter = st.slider("Minimum rating", 1, 5, 1)
    verified_only = st.checkbox("Verified purchases only", value=False)
    st.markdown("---")
    st.caption("Built with Streamlit · scikit-learn · VADER · Plotly")

filtered = full_df.copy()
if product_filter != "All products":
    filtered = filtered[filtered["product_name"] == product_filter]
filtered = filtered[filtered["rating"] >= rating_filter]
if verified_only:
    filtered = filtered[filtered["verified_purchase"] == True]

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero-3d">
        <div class="float-shape shape1"></div>
        <div class="float-shape shape2"></div>
        <div class="float-shape shape3"></div>
        <p class="hero-title">🪄 ReviewIQ — Product Reviews Categorization &amp; Sentiment Analysis</p>
        <p class="hero-sub">A production-style capstone dashboard: dynamic multi-label taxonomy, aspect-based
        sentiment, fake review defense, LLM-style executive summaries, and real-time critical alerting —
        all in one pastel, glass-morphic workspace.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "🏠 Overview",
    "🏷️ Category Classification",
    "🎯 ABSA Dashboard",
    "🛡️ Fake Review Detection",
    "🧠 Smart Summarization",
    "🚨 Real-Time Alerts",
    "🔍 Live Review Analyzer",
])

# ---------------------------------------------------------------------------
# TAB 0 — OVERVIEW
# ---------------------------------------------------------------------------
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("📝", "Total Reviews", f"{len(filtered):,}"),
        ("⭐", "Avg Rating", f"{filtered['rating'].mean():.2f}" if len(filtered) else "-"),
        ("🛡️", "Suspicious Flags", f"{int(filtered['is_suspicious'].sum())}"),
        ("🚨", "Active Alerts", f"{len(alerts)}"),
    ]
    for col, (icon, label, value) in zip([c1, c2, c3, c4], metrics):
        col.markdown(
            f"""<div class="metric-card"><div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div></div>""",
            unsafe_allow_html=True,
        )

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="section-eyebrow">Sentiment landscape</div>', unsafe_allow_html=True)
        plot_df = filtered.copy()
        plot_df["conf"] = plot_df["category_scores"].apply(lambda d: max(d.values()) if d else 0)
        fig = px.scatter_3d(
            plot_df, x="rating", y="sentiment_score", z="conf",
            color="sentiment", color_discrete_map={"Positive": "#7FD8A3", "Negative": "#F3A6A6", "Neutral": "#C9BFF0"},
            hover_data=["product_name"], opacity=0.85,
        )
        fig.update_traces(marker=dict(size=5, line=dict(width=0.5, color="white")))
        fig.update_layout(
            scene=dict(xaxis_title="Rating", yaxis_title="Sentiment score", zaxis_title="Classifier confidence"),
            margin=dict(l=0, r=0, t=10, b=0), height=420,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="section-eyebrow">Overall sentiment split</div>', unsafe_allow_html=True)
        sent_counts = filtered["sentiment"].value_counts().reset_index()
        sent_counts.columns = ["sentiment", "count"]
        fig2 = px.pie(sent_counts, names="sentiment", values="count", hole=0.55,
                      color="sentiment", color_discrete_map={"Positive": "#9BE3B8", "Negative": "#F3A6A6", "Neutral": "#D6CCF5"})
        fig2.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=420, paper_bgcolor="rgba(0,0,0,0)",
                            legend=dict(orientation="h", yanchor="bottom", y=-0.1))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-eyebrow">Category distribution</div>', unsafe_allow_html=True)
    cat_counter = pd.Series([c for cats in filtered["categories"] for c in cats]).value_counts().reset_index()
    cat_counter.columns = ["category", "count"]
    fig3 = px.bar(cat_counter, x="category", y="count", color="category",
                  color_discrete_sequence=px.colors.qualitative.Pastel)
    fig3.update_layout(showlegend=False, height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 1 — CATEGORY CLASSIFICATION
# ---------------------------------------------------------------------------
with tabs[1]:
    st.markdown("#### Dynamic multi-label category taxonomy")
    st.caption("TF-IDF + One-vs-Rest Logistic Regression trained on weak-labelled keyword rules — "
               "swap in a fine-tuned transformer (e.g. DistilBERT) for production without changing the API contract.")

    show_df = filtered[["review_id", "product_name", "review_text", "categories"]].head(30).copy()
    for _, row in show_df.iterrows():
        st.markdown(
            f"""<div class="glass-card">
            <b>{row['product_name']}</b> · <span style="color:#8B7FB0">{row['review_id']}</span>
            <p style="margin:6px 0 8px 0;">{row['review_text']}</p>
            {chips_html(row['categories'])}
            </div>""",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# TAB 2 — ABSA DASHBOARD
# ---------------------------------------------------------------------------
with tabs[2]:
    st.markdown("#### Aspect-Based Sentiment Analysis")
    st.caption("Sentence-level aspect extraction + VADER sentiment scoring per aspect mention.")

    aspect_rows = []
    for _, row in filtered.iterrows():
        for aspect, (label, score, sent) in row["aspects"].items():
            aspect_rows.append({"product_name": row["product_name"], "aspect": aspect,
                                 "sentiment": label, "score": score, "sentence": sent})
    aspect_df = pd.DataFrame(aspect_rows)

    if aspect_df.empty:
        st.info("No aspect mentions found for the current filter selection.")
    else:
        left, right = st.columns([1.3, 1])
        with left:
            st.markdown('<div class="section-eyebrow">Aspect sentiment breakdown</div>', unsafe_allow_html=True)
            agg = aspect_df.groupby(["aspect", "sentiment"]).size().reset_index(name="count")
            fig4 = px.bar(agg, x="aspect", y="count", color="sentiment", barmode="stack",
                          color_discrete_map={"Positive": "#9BE3B8", "Negative": "#F3A6A6", "Neutral": "#D6CCF5"})
            fig4.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig4, use_container_width=True)
        with right:
            st.markdown('<div class="section-eyebrow">Avg sentiment heatmap</div>', unsafe_allow_html=True)
            pivot = aspect_df.pivot_table(index="aspect", columns="product_name", values="score", aggfunc="mean")
            fig5 = go.Figure(data=go.Heatmap(
                z=pivot.values, x=pivot.columns, y=pivot.index,
                colorscale=[[0, "#F3A6A6"], [0.5, "#F5F0FF"], [1, "#9BE3B8"]], zmid=0,
            ))
            fig5.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig5, use_container_width=True)

        st.markdown('<div class="section-eyebrow">Example aspect mentions</div>', unsafe_allow_html=True)
        sample = aspect_df.sample(min(8, len(aspect_df)), random_state=0)
        for _, r in sample.iterrows():
            st.markdown(
                f"""<div class="glass-card"><b>{r['aspect']}</b> · {sentiment_span(r['sentiment'])}
                <p style="margin:6px 0 0 0; color:#5C5573;">“{r['sentence']}”</p></div>""",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# TAB 3 — FAKE REVIEW DETECTION
# ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown("#### Automated fake / anomalous review detection")
    st.caption("Heuristics: review velocity per user, sentiment-vs-rating mismatch, near-duplicate text, "
               "and generic extreme-rating spam.")

    sus = filtered[filtered["is_suspicious"]]
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="metric-label">Flagged reviews</div>'
                f'<div class="metric-value">{len(sus)}</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-label">Velocity bursts</div>'
                f'<div class="metric-value">{int(filtered["flag_velocity"].sum())}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-label">Near-duplicate text</div>'
                f'<div class="metric-value">{int(filtered["flag_duplicate"].sum())}</div></div>', unsafe_allow_html=True)

    st.write("")
    fig6 = px.scatter(filtered, x="mismatch_score", y="fake_score", color="is_suspicious",
                       size=filtered["fake_score"].clip(lower=0.05), hover_data=["user_id", "product_name"],
                       color_discrete_map={True: "#F3A6A6", False: "#9BE3B8"})
    fig6.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        xaxis_title="Sentiment ↔ Rating mismatch", yaxis_title="Composite fake score")
    st.plotly_chart(fig6, use_container_width=True)

    st.markdown('<div class="section-eyebrow">Flagged reviews</div>', unsafe_allow_html=True)
    st.dataframe(
        sus[["review_id", "user_id", "product_name", "rating", "review_text", "fake_score",
             "flag_velocity", "flag_mismatch", "flag_duplicate", "flag_generic"]]
        .sort_values("fake_score", ascending=False),
        use_container_width=True, height=320,
    )

# ---------------------------------------------------------------------------
# TAB 4 — SMART SUMMARIZATION
# ---------------------------------------------------------------------------
with tabs[4]:
    st.markdown("#### AI-driven executive summary for merchants")
    st.caption("Extractive TextRank summarizer over review sentences — swap in an LLM call "
               "(e.g. Claude) for abstractive summaries using the same aggregation pipeline.")

    prod_choice = st.selectbox("Select a product", sorted(full_df["product_name"].unique().tolist()), key="sum_prod")
    prod_reviews = full_df[full_df["product_name"] == prod_choice]
    summary = generate_merchant_summary(prod_reviews)

    m1, m2 = st.columns(2)
    m1.markdown(f'<div class="metric-card"><div class="metric-label">Reviews analyzed</div>'
                f'<div class="metric-value">{summary["n_reviews"]}</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="metric-card"><div class="metric-label">Average rating</div>'
                f'<div class="metric-value">{summary["avg_rating"]} ⭐</div></div>', unsafe_allow_html=True)

    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### ✅ Top Pros")
        for s in (summary["pros"] or ["No strong positive signals found."]):
            st.markdown(f'<div class="glass-card">🟢 {s}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown("##### ⚠️ Top Cons")
        for s in (summary["cons"] or ["No strong negative signals found."]):
            st.markdown(f'<div class="glass-card">🟠 {s}</div>', unsafe_allow_html=True)
    with c3:
        st.markdown("##### 🔴 Urgent Fixes Required")
        for s in (summary["urgent"] or ["No urgent safety/defect signals found."]):
            st.markdown(f'<div class="glass-card">🔴 {s}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 5 — REAL-TIME ALERTS
# ---------------------------------------------------------------------------
with tabs[5]:
    st.markdown("#### Real-time alerting & automated support draft")
    st.caption("Fires when a **verified purchase** review lands in a critical category "
               "(Safety / Defective Product) with positivity score < 0.20.")

    if not alerts:
        st.success("No critical alerts triggered for the current dataset. 🎉")
    else:
        for a in alerts:
            st.markdown(
                f"""<div class="alert-card">
                <b>🚨 Critical alert — {a['product_name']}</b> · {a['review_id']} · user: {a['user_id']}<br/>
                Category: {chips_html(a['critical_categories'])}
                &nbsp; Positivity score: <b>{a['positivity']:.2f}</b><br/>
                <p style="margin:8px 0;">“{a['review_text']}”</p>
                </div>""",
                unsafe_allow_html=True,
            )
            with st.expander("✉️ View / edit draft customer support email"):
                st.text_area("Draft email", a["draft_email"], height=180, key=f"email_{a['review_id']}")
                st.button("Send to merchant dashboard →", key=f"send_{a['review_id']}")

# ---------------------------------------------------------------------------
# TAB 6 — LIVE REVIEW ANALYZER
# ---------------------------------------------------------------------------
with tabs[6]:
    st.markdown("#### Try the full pipeline on a new review")
    default_text = "The camera is amazing but the battery life is terrible, and it got quite hot while charging."
    text_input = st.text_area("Paste a product review", value=default_text, height=110)
    colA, colB = st.columns(2)
    with colA:
        rating_input = st.slider("Star rating given", 1, 5, 3)
    with colB:
        verified_input = st.checkbox("Verified purchase", value=True)

    if st.button("Analyze review ✨"):
        predicted, all_scores = classify_review(model, text_input)
        label, score = overall_sentiment(text_input)
        aspects = aspect_sentiment(text_input)
        row = {"product_name": "Live Test Product", "user_id": "live_user",
               "verified_purchase": verified_input, "rating": rating_input}
        triggered, critical_hit, positivity = evaluate_alert(row, [l for l, p in predicted], score)

        st.markdown('<div class="section-eyebrow">Predicted categories</div>', unsafe_allow_html=True)
        st.markdown(chips_html([l for l, p in predicted]), unsafe_allow_html=True)

        st.markdown('<div class="section-eyebrow">Overall sentiment</div>', unsafe_allow_html=True)
        st.markdown(f"{sentiment_span(label)} &nbsp; (compound score: {score:.2f})", unsafe_allow_html=True)

        if aspects:
            st.markdown('<div class="section-eyebrow">Aspect-level sentiment</div>', unsafe_allow_html=True)
            for aspect, (a_label, a_score, sent) in aspects.items():
                st.markdown(
                    f"""<div class="glass-card"><b>{aspect}</b> · {sentiment_span(a_label)}
                    <p style="margin:4px 0 0 0;color:#5C5573;">“{sent}”</p></div>""",
                    unsafe_allow_html=True,
                )

        if triggered:
            email = draft_support_email(row, critical_hit)
            st.markdown(
                f"""<div class="alert-card"><b>🚨 This review would trigger a real-time alert!</b><br/>
                Critical category: {chips_html(critical_hit)} · Positivity: {positivity:.2f}</div>""",
                unsafe_allow_html=True,
            )
            st.text_area("Auto-drafted support email", email, height=160)
        else:
            st.info(f"No critical alert triggered (positivity score: {positivity:.2f}).")
