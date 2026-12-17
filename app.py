"""Streamlit interface for economic-fraud news screening."""
import json
from pathlib import Path

import streamlit as st

from core import FAKE_MIN, MIN_WORDS, REAL_MAX, load_model, screen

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

def fraction(positive, total):
    return positive / total if total else None


def percentage(value):
    return f"{value:.2%}" if value is not None else "N/A"


with st.expander("Model evaluation", expanded=True):
    with (ARTIFACTS / "metrics.json").open(encoding="utf-8") as file:
        metrics = json.load(file)

    (tn, fp), (fn, tp) = metrics["confusion_matrix_real_fake"]
    train_rows = metrics["train_rows"]
    test_rows = metrics["test_rows"]
    covered_rows = round(metrics["coverage"] * test_rows)

    st.subheader("Held-out classification metrics")
    st.caption(f"Binary cutoff 0.50. The fake class is positive. Evaluated on {test_rows:,} held-out articles.")
    accuracy, precision, recall = st.columns(3)
    accuracy.metric("Accuracy", percentage(metrics["accuracy"]))
    precision.metric("Fake precision", percentage(fraction(tp, tp + fp)))
    recall.metric("Fake recall", percentage(fraction(tp, tp + fn)))
    f1, auc, specificity = st.columns(3)
    f1.metric("Fake F1", f"{metrics['fake_f1']:.3f}")
    auc.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    specificity.metric("Real recall", percentage(fraction(tn, tn + fp)))

    st.markdown("**Confusion matrix**")
    st.table({
        "Actual class": ["Real", "Fake"],
        "Predicted real": [tn, fn],
        "Predicted fake": [fp, tp],
    })

    st.subheader("Screening policy on the same holdout")
    st.caption(f"Likely real at or below {REAL_MAX:.2f}, likely fake at or above {FAKE_MIN:.2f}.")
    coverage, covered_accuracy = st.columns(2)
    coverage.metric("Decision coverage", percentage(metrics["coverage"]))
    covered_accuracy.metric("Accuracy among likely labels", percentage(metrics["covered_accuracy"]))
    st.write(f"{covered_rows:,} articles received a likely label. {test_rows - covered_rows:,} were uncertain.")
    st.caption(f"{metrics['no_features']:,} test articles had no known model features.")

    st.subheader("Kaggle dataset and split")
    st.write(f"{train_rows + test_rows:,} retained articles. {train_rows:,} for training and {test_rows:,} for testing.")
    st.write(
        f"Test labels: {metrics['class_support_test']['0']:,} real and "
        f"{metrics['class_support_test']['1']:,} fake. Fitted vocabulary: {metrics['fitted_features']:,} features."
    )
    st.caption(f"Training environment: {metrics['training_environment']}. Dataset: {metrics['dataset']}.")
    st.caption("These results describe the filtered ISOT holdout. Keyword filtering can miss relevant reports.")
