"""Streamlit interface for economic-fraud news screening."""
import json
from pathlib import Path

import streamlit as st

from core import MIN_WORDS, load_model, screen

ARTIFACTS = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="Economic Fraud News Classifier", layout="centered")
st.caption("MULTI AGENT FRAUD DETECTION PLATFORM")
st.title("Economic Fraud News Classifier")
st.write("Screen an English article about financial or economic fraud.")

@st.cache_resource
def load():
    return load_model(ARTIFACTS / "model.json.gz")

try:
    model = load()
except FileNotFoundError:
    st.info("The trained model will be available after the Kaggle run is completed.")
    st.stop()

with st.form("article"):
    title = st.text_input("Headline (optional)", max_chars=300)
    body = st.text_area("Article text", height=260, max_chars=20_000)
    st.caption(f"Provide at least {MIN_WORDS} words of article text and headline combined.")
    submitted = st.form_submit_button("Screen article", type="primary")
if submitted:
    label, score = screen(model, title, body)
    if score is None:
        st.info(label)
    else:
        a, b = st.columns(2)
        a.metric("Screening label", label)
        b.metric("Fake-news model score", f"{score:.1%}")
        st.caption("The score reflects learned text patterns. Check the original source and independent evidence.")

with st.expander("Model evaluation"):
    m = json.loads((ARTIFACTS / "metrics.json").read_text())
    a, b, c = st.columns(3)
    a.metric("Holdout accuracy", f"{m['accuracy']:.1%}")
    b.metric("Fake-class F1", f"{m['fake_f1']:.3f}")
    c.metric("Decision coverage", f"{m['coverage']:.1%}")
    st.caption(f"{m['test_rows']:,} held-out articles from the filtered ISOT dataset. Topic filtering uses keywords and can miss relevant reports.")
