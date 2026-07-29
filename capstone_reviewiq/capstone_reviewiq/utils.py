"""
Core logic for Product Reviews Categorization & Sentiment Analysis
Implements all 5 capstone modules as pure functions / cached resources.
"""
import re
import random
import datetime as dt
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------------------
# 0. Shared vocab / taxonomy
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS = {
    "Product Quality": ["quality", "material", "build", "durable", "sturdy", "flimsy",
                         "cheaply made", "well made", "solid", "premium feel"],
    "Shipping/Delivery": ["shipping", "delivery", "arrived", "late", "package",
                           "courier", "delayed", "on time", "tracking", "parcel"],
    "Customer Service": ["support", "customer service", "representative", "refund",
                          "response", "helpline", "customer care", "agent", "complaint"],
    "Pricing/Value": ["price", "value", "expensive", "worth", "cost", "overpriced",
                       "affordable", "cheap", "discount", "money"],
    "Safety": ["safety", "hazard", "danger", "fire", "shock", "injury", "unsafe",
               "burn", "smoke", "exploded"],
    "Defective Product": ["defective", "broken", "malfunction", "doesn't work",
                           "stopped working", "faulty", "dead on arrival", "not working",
                           "damaged"],
    "Packaging": ["packaging", "box", "wrapped", "damaged box", "seal", "carton"],
    "Performance": ["battery", "speed", "performance", "lag", "camera", "screen",
                     "sound", "slow", "fast", "processor", "app crashes"],
}

ASPECT_KEYWORDS = {
    "Camera": ["camera", "photo", "picture quality", "lens"],
    "Battery Life": ["battery", "charge", "charging", "power backup"],
    "Display/Screen": ["screen", "display", "resolution", "brightness"],
    "Sound/Speaker": ["sound", "speaker", "audio", "volume", "mic"],
    "Build Quality": ["build", "material", "sturdy", "flimsy", "durable"],
    "Price": ["price", "cost", "value", "expensive", "cheap", "worth"],
    "Delivery": ["delivery", "shipping", "arrived", "courier", "package"],
    "Customer Service": ["support", "service", "representative", "refund", "agent"],
    "Packaging": ["packaging", "box", "wrapped", "seal"],
    "Performance/Speed": ["speed", "performance", "lag", "processor", "slow", "fast"],
}

CRITICAL_CATEGORIES = {"Safety", "Defective Product"}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?:,?\s+\bbut\b\s+)|(?:,?\s+\bhowever\b\s+)|(?:,?\s+\balthough\b\s+)", re.I)


def split_sentences(text: str):
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p and p.strip()]
    return parts if parts else [text]


# ---------------------------------------------------------------------------
# 1. Multi-label category classifier
#    Weak-labels are generated via keyword rules, then a real TF-IDF +
#    OneVsRest Logistic Regression model is trained on top for genuine
#    ML-style probability scores (production would replace this with a
#    human-labelled dataset / transformer fine-tune).
# ---------------------------------------------------------------------------

def _weak_label(text: str):
    text_l = text.lower()
    labels = []
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(kw in text_l for kw in kws):
            labels.append(cat)
    return labels if labels else ["General Feedback"]


def build_classifier(texts):
    """Train a lightweight multi-label TF-IDF + LogisticRegression model."""
    all_cats = list(CATEGORY_KEYWORDS.keys()) + ["General Feedback"]
    weak_labels = [_weak_label(t) for t in texts]
    Y = np.array([[1 if c in labels else 0 for c in all_cats] for labels in weak_labels])

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
    X = vectorizer.fit_transform(texts)

    clf = OneVsRestClassifier(LogisticRegression(max_iter=300, C=4.0))
    clf.fit(X, Y)
    return {"vectorizer": vectorizer, "clf": clf, "labels": all_cats}


def classify_review(model, text: str, threshold: float = 0.35):
    X = model["vectorizer"].transform([text])
    probs = model["clf"].predict_proba(X)[0]
    scored = sorted(zip(model["labels"], probs), key=lambda x: -x[1])
    predicted = [(l, p) for l, p in scored if p >= threshold]
    if not predicted:
        predicted = [scored[0]]
    return predicted, scored


# ---------------------------------------------------------------------------
# 2. Aspect-Based Sentiment Analysis (ABSA)
# ---------------------------------------------------------------------------

_vader = SentimentIntensityAnalyzer()


def overall_sentiment(text: str):
    score = _vader.polarity_scores(text)["compound"]
    label = "Positive" if score >= 0.05 else ("Negative" if score <= -0.05 else "Neutral")
    return label, score


def aspect_sentiment(text: str):
    """Return {aspect: (label, score, matched_sentence)} for aspects mentioned."""
    results = {}
    sentences = split_sentences(text)
    for aspect, kws in ASPECT_KEYWORDS.items():
        for sent in sentences:
            sl = sent.lower()
            if any(kw in sl for kw in kws):
                score = _vader.polarity_scores(sent)["compound"]
                label = "Positive" if score >= 0.05 else ("Negative" if score <= -0.05 else "Neutral")
                if aspect not in results or abs(score) > abs(results[aspect][1]):
                    results[aspect] = (label, score, sent)
    return results


# ---------------------------------------------------------------------------
# 3. Fake / anomalous review detection
# ---------------------------------------------------------------------------

def detect_fake_reviews(df: pd.DataFrame, velocity_window_hours=24, velocity_threshold=4,
                         dup_similarity_threshold=0.85):
    df = df.copy()
    df["review_date"] = pd.to_datetime(df["review_date"])

    # -- Heuristic A: review velocity per user --
    df = df.sort_values("review_date")
    velocity_flags = pd.Series(False, index=df.index)
    for user, grp in df.groupby("user_id"):
        times = grp["review_date"].sort_values()
        for i, t in times.items():
            window = times[(times >= t - pd.Timedelta(hours=velocity_window_hours)) & (times <= t)]
            if len(window) >= velocity_threshold:
                velocity_flags.loc[window.index] = True
    df["flag_velocity"] = velocity_flags

    # -- Heuristic B: sentiment vs rating mismatch --
    def mismatch(row):
        _, score = overall_sentiment(row["review_text"])
        expected = (row["rating"] - 3) / 2  # maps 1..5 -> -1..1
        return abs(score - expected)
    df["sentiment_score"] = df["review_text"].apply(lambda t: overall_sentiment(t)[1])
    df["mismatch_score"] = df.apply(mismatch, axis=1)
    df["flag_mismatch"] = df["mismatch_score"] > 1.1

    # -- Heuristic C: text repetitiveness / near duplicates (per product) --
    df["flag_duplicate"] = False
    for product, grp in df.groupby("product_id"):
        if len(grp) < 2:
            continue
        vec = TfidfVectorizer(stop_words="english").fit_transform(grp["review_text"])
        sim = cosine_similarity(vec)
        np.fill_diagonal(sim, 0)
        dup_idx = grp.index[(sim.max(axis=1) >= dup_similarity_threshold)]
        df.loc[dup_idx, "flag_duplicate"] = True

    # -- Heuristic D: generic / very short extreme reviews --
    df["flag_generic"] = (df["review_text"].str.split().apply(len) <= 4) & (df["rating"].isin([1, 5]))

    flag_cols = ["flag_velocity", "flag_mismatch", "flag_duplicate", "flag_generic"]
    df["fake_score"] = df[flag_cols].sum(axis=1) / len(flag_cols)
    df["is_suspicious"] = df["fake_score"] >= 0.25
    return df


# ---------------------------------------------------------------------------
# 4. Smart summarization (extractive TextRank, no external LLM required)
# ---------------------------------------------------------------------------

def _textrank_sentences(sentences, top_n=5):
    if len(sentences) <= 1:
        return sentences
    vec = TfidfVectorizer(stop_words="english")
    try:
        X = vec.fit_transform(sentences)
    except ValueError:
        return sentences[:top_n]
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0)
    graph = nx.from_numpy_array(sim)
    try:
        scores = nx.pagerank(graph, max_iter=200)
    except nx.PowerIterationFailedConvergence:
        scores = {i: 1 for i in range(len(sentences))}
    ranked = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
    return [s for _, s in ranked[:top_n]]


def generate_merchant_summary(reviews_df: pd.DataFrame, top_n=5):
    all_sentences_pos, all_sentences_neg, urgent_sentences = [], [], []

    for _, row in reviews_df.iterrows():
        text = row["review_text"]
        for sent in split_sentences(text):
            label, score = overall_sentiment(sent)
            sl = sent.lower()
            is_critical_topic = any(kw in sl for kw in CATEGORY_KEYWORDS["Safety"] + CATEGORY_KEYWORDS["Defective Product"])
            if is_critical_topic and score < -0.2:
                urgent_sentences.append(sent)
            elif label == "Positive":
                all_sentences_pos.append(sent)
            elif label == "Negative":
                all_sentences_neg.append(sent)

    pros = _textrank_sentences(list(dict.fromkeys(all_sentences_pos)), top_n)
    cons = _textrank_sentences(list(dict.fromkeys(all_sentences_neg)), top_n)
    urgent = list(dict.fromkeys(urgent_sentences))[:top_n]

    return {
        "pros": pros,
        "cons": cons,
        "urgent": urgent,
        "n_reviews": len(reviews_df),
        "avg_rating": round(reviews_df["rating"].mean(), 2) if len(reviews_df) else 0,
    }


# ---------------------------------------------------------------------------
# 5. Real-time alerting + draft support email
# ---------------------------------------------------------------------------

def draft_support_email(row, aspects):
    aspect_names = ", ".join(aspects) if aspects else "the reported issue"
    product = row.get("product_name", "your product")
    name_line = f"Hi {row.get('user_id', 'there')},\n\n"
    body = (
        f"Thank you for bringing this to our attention, and we're sorry to hear about your "
        f"experience with {product}. We take reports involving {aspect_names.lower()} very seriously.\n\n"
        f"Our team is reviewing your order immediately. To resolve this as quickly as possible, "
        f"could you confirm your order ID so we can arrange a replacement, refund, or safety "
        f"inspection right away?\n\n"
        f"We appreciate your patience and will follow up within 24 hours.\n\n"
        f"Warm regards,\nCustomer Care Team"
    )
    return name_line + body


def evaluate_alert(row, predicted_categories, sentiment_score, threshold=0.2):
    """
    sentiment_score expected on a 0..1 'positivity' scale (converted from -1..1 VADER compound).
    Triggers when verified purchase + positivity < threshold + category is critical.
    """
    positivity = (sentiment_score + 1) / 2  # -1..1 -> 0..1
    critical_hit = [c for c in predicted_categories if c in CRITICAL_CATEGORIES]
    triggered = bool(row.get("verified_purchase")) and positivity < threshold and len(critical_hit) > 0
    return triggered, critical_hit, positivity
