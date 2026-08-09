import os
import sys
import json
import streamlit as st
import pandas as pd

# ───────────────────────────────────────────────────────────────────────────────
# Page config
# ───────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PharmaSafe NLP — Drug Safety Intelligence",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────────────────────────────────────────────────────────────
# Load data
# ───────────────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "public", "data")
STATS_FILE = os.path.join(DATA_DIR, "stats.json")
SIGNALS_FILE = os.path.join(DATA_DIR, "signals.json")

def load_data():
    if not os.path.exists(STATS_FILE) or not os.path.exists(SIGNALS_FILE):
        return None, None
    with open(STATS_FILE) as f:
        stats = json.load(f)
    with open(SIGNALS_FILE) as f:
        signals = json.load(f)
    return stats, signals

stats, signals = load_data()

# ───────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ───────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
    }
    .main-header h1 { margin: 0; font-size: 2.2rem; }
    .main-header p { margin: 0.5rem 0 0; opacity: 0.8; font-size: 1.05rem; }

    .stat-card {
        background: #1a1a2e;
        border: 1px solid #0f3460;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        color: white;
    }
    .stat-card .value { font-size: 2.4rem; font-weight: 700; color: #4cc9f0; }
    .stat-card .label { font-size: 0.85rem; opacity: 0.7; margin-top: 4px; }

    .badge-known {
        background: #2ecc71; color: white;
        padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
    .badge-novel {
        background: #e74c3c; color: white;
        padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
    .badge-unvalidated {
        background: #7f8c8d; color: white;
        padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ───────────────────────────────────────────────────────────────────────────────
# Header
# ───────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>💊 PharmaSafe NLP</h1>
  <p>Automated drug–adverse event signal extraction & FDA FAERS cross-validation</p>
</div>
""", unsafe_allow_html=True)

if stats is None or signals is None:
    st.error(
        "No pipeline data found. Run `python src/pipeline.py --sample-size 500` first, "
        "then refresh this page."
    )
    st.stop()

st.warning(
    "⚠️ **Research prototype, not a clinical or regulatory tool.** Signals are extracted from "
    "unstructured, patient-written reviews (not clinical data) using dictionary-based NER, and "
    "confidence scores come from a classifier trained with weak supervision (star rating as a proxy "
    "label, not ground-truth adverse-event annotations). \"Novel\" means *not found in this FAERS "
    "query*, not medically confirmed — every signal here is for human review, never a diagnostic or "
    "safety claim.",
    icon="⚠️",
)

# ───────────────────────────────────────────────────────────────────────────────
# Sidebar filters
# ───────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔎 Filters")
    min_confidence = st.slider(
        "Minimum Confidence Score", 0.0, 1.0, 0.2, 0.05,
        help="Filter signals by their maximum classifier confidence"
    )
    min_mentions = st.number_input(
        "Minimum Review Mentions", 1, 50, 1, 1,
        help="Only show drug-event pairs seen in at least N reviews"
    )
    faers_filter = st.radio(
        "FAERS Validation Status",
        ["All", "Known in FAERS", "Novel (not in FAERS)", "Unvalidated"],
        index=0
    )
    st.divider()
    st.caption(f"Pipeline ran on **{stats['total_reviews']:,}** reviews  \n"
               f"Generated **{stats['total_pairs']}** unique signals")

# ───────────────────────────────────────────────────────────────────────────────
# Summary stats row
# ───────────────────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class="stat-card">
      <div class="value">{stats['total_reviews']:,}</div>
      <div class="label">Reviews Analyzed</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-card">
      <div class="value">{stats['total_pairs']}</div>
      <div class="label">Unique Drug–Event Signals</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="stat-card">
      <div class="value">{stats['total_high_confidence_pairs']}</div>
      <div class="label">High-Confidence Signals</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="stat-card">
      <div class="value">{stats['pct_novel']:.0f}%</div>
      <div class="label">Novel Signals (not in FAERS)</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ───────────────────────────────────────────────────────────────────────────────
# ML model quality panel — holdout metrics, not training-set numbers
# ───────────────────────────────────────────────────────────────────────────────
clf_metrics = stats.get("classifier_metrics") or {}
if clf_metrics.get("trained") and clf_metrics.get("holdout_accuracy") is not None:
    st.subheader("🤖 Classifier Quality (held-out evaluation)")
    st.caption(
        "TF-IDF + Logistic Regression, trained on weak labels derived from star rating. "
        "Metrics below are computed on a 20% stratified split the model never trained on."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Holdout Accuracy", f"{clf_metrics['holdout_accuracy']*100:.1f}%")
    m2.metric("Holdout ROC-AUC", f"{clf_metrics['holdout_roc_auc']:.3f}")
    m3.metric("Holdout F1", f"{clf_metrics['holdout_f1']:.3f}")
    m4.metric("Train / Holdout N", f"{clf_metrics['train_size']} / {clf_metrics['holdout_size']}")
    st.divider()
elif clf_metrics.get("trained"):
    st.info(
        "Classifier was trained on all weakly-labeled examples "
        f"(n={clf_metrics.get('train_size', '?')}); the sample was too small this run for a "
        "held-out split, so no independent accuracy is reported."
    )
elif clf_metrics:
    st.info(
        "Not enough weakly-labeled examples this run to train the Logistic Regression model — "
        "confidence scores fell back to a rating/distance heuristic. Increase --sample-size to train "
        "the real classifier."
    )

# ───────────────────────────────────────────────────────────────────────────────
# Filter signals
# ───────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame(signals)

mask = (
    (df["max_confidence"] >= min_confidence) &
    (df["mention_count"] >= min_mentions)
)

if faers_filter == "Known in FAERS":
    mask &= df["faers_known"] == True
elif faers_filter == "Novel (not in FAERS)":
    mask &= (df["faers_known"] == False) & (df["faers_report_count"] >= 0)
elif faers_filter == "Unvalidated":
    mask &= (df["faers_known"] == False) & (df["faers_report_count"] == 0)

df_filtered = df[mask].copy()

# ───────────────────────────────────────────────────────────────────────────────
# Charts row
# ───────────────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🏆 Top Drugs by Signal Count")
    drug_counts = (
        df_filtered.groupby("drug_name")["mention_count"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    drug_counts.columns = ["Drug", "Total Mentions"]
    st.bar_chart(drug_counts.set_index("Drug"), height=300)

with col_right:
    st.subheader("⚠️ Top Adverse Events by Frequency")
    event_counts = (
        df_filtered.groupby("event_term")["mention_count"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    event_counts.columns = ["Adverse Event", "Total Mentions"]
    st.bar_chart(event_counts.set_index("Adverse Event"), height=300)

st.divider()

# ───────────────────────────────────────────────────────────────────────────────
# Signals table
# ───────────────────────────────────────────────────────────────────────────────
st.subheader(f"📋 Drug–Adverse Event Signals ({len(df_filtered)} results)")

# Search bar
search = st.text_input("🔍 Search drug or event name", "")
if search:
    mask_search = (
        df_filtered["drug_name"].str.contains(search, case=False, na=False) |
        df_filtered["event_term"].str.contains(search, case=False, na=False)
    )
    df_filtered = df_filtered[mask_search]

def faers_badge(row):
    if row["faers_known"]:
        return f'<span class="badge-known">✓ Known ({row["faers_report_count"]:,} reports)</span>'
    elif row["faers_report_count"] == 0:
        return '<span class="badge-unvalidated">Unvalidated</span>'
    else:
        return '<span class="badge-novel">Novel Signal</span>'

display_df = df_filtered[["drug_name", "event_term", "mention_count", "max_confidence", "avg_confidence", "faers_known", "faers_report_count"]].copy()
display_df["confidence_%"] = (display_df["max_confidence"] * 100).round(1)
display_df = display_df.sort_values("max_confidence", ascending=False)

st.dataframe(
    display_df[["drug_name", "event_term", "mention_count", "confidence_%", "faers_known", "faers_report_count"]].rename(columns={
        "drug_name": "Drug",
        "event_term": "Adverse Event",
        "mention_count": "Reviews",
        "confidence_%": "Confidence (%)",
        "faers_known": "FAERS Known",
        "faers_report_count": "FAERS Reports"
    }),
    use_container_width=True,
    height=420
)

# ───────────────────────────────────────────────────────────────────────────────
# Drilldown expanders
# ───────────────────────────────────────────────────────────────────────────────
st.divider()
st.subheader("🔬 Drill Down — Source Review Sentences")

top_signals = df_filtered.sort_values("max_confidence", ascending=False).head(15)
for _, row in top_signals.iterrows():
    faers_label = "✓ Known in FAERS" if row["faers_known"] else "⚠ Not in FAERS"
    conf_pct = round(row["max_confidence"] * 100, 1)
    with st.expander(
        f"💊 **{row['drug_name']}** → **{row['event_term']}**  "
        f"| {row['mention_count']} reviews  |  Conf: {conf_pct}%  |  {faers_label}"
    ):
        drilldowns = row.get("drilldowns", [])
        if not drilldowns:
            st.info("No sentence context available.")
        else:
            for d in drilldowns[:5]:
                rating = d.get("rating", "?")
                stars = "⭐" * int(rating) if isinstance(rating, (int, float)) else ""
                conf = round(d.get("confidence", 0) * 100, 1)
                st.markdown(f"> *…{d['context_text']}…*")
                st.caption(f"Rating: {rating}/10 {stars}  |  Confidence: {conf}%  |  Same sentence: {d['same_sentence']}")
                st.markdown("---")

# ───────────────────────────────────────────────────────────────────────────────
# Footer
# ───────────────────────────────────────────────────────────────────────────────
st.markdown("""
<br><br>
<div style="text-align:center; color:#7f8c8d; font-size: 0.8rem;">
  PharmaSafe NLP · Powered by eve · Data: UCI Drugs.com Reviews + openFDA FAERS
</div>
""", unsafe_allow_html=True)
