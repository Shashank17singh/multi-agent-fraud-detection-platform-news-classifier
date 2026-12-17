# Multi Agent Fraud Detection Platform — News Classifier

Screens English news about financial and economic fraud. The scope gate looks for both an economic theme and a fraud signal. The model returns likely real, likely fake or uncertain. It uses article text as a screening signal and does not verify claims against external evidence.

## Train on Kaggle

1. Import `notebooks/economic_fraud_news.ipynb` into a Kaggle notebook.
2. Attach [ISOT Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) as an input and run all cells on CPU. The notebook uses the mounted CSV files and needs no internet access.
3. Copy `model.json.gz` and `metrics.json` from the notebook output into `artifacts/` in this repository.

Training filters the Kaggle data to candidate economic-fraud articles using the same scope gate as inference. It inherits each selected article’s ISOT label, drops exact duplicates and conflicting labels, and groups identical normalized headlines across the stratified split. TF-IDF and Logistic Regression fit only the training split. Reported figures cover the selected ISOT holdout. Keyword scope is approximate, and the input labels can reflect publisher and style shortcuts.

The upstream dataset card lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is a noncommercial academic demo. The repository excludes the raw articles.

## Kaggle training run

[Saved Kaggle notebook, version 1](https://www.kaggle.com/code/shashanksingh17/economic-fraud-news-classifier?scriptVersionId=384047128) · [Live Streamlit evaluation](https://economic-fraud-news-classifier.streamlit.app/)

The Kaggle run retained 1,014 candidate economic-fraud articles. It used 812 for training and 202 for testing. The holdout contains 125 real and 77 fake articles. The fitted vocabulary contains 37,416 features.

### Held-out classification metrics

The fake class is positive. The binary cutoff is 0.50. ROC-AUC summarizes ranking across cutoffs.

| Metric | Value |
|---|---:|
| Accuracy | 93.07% |
| Fake precision | 100.00% |
| Fake recall | 81.82% |
| Fake F1 | 0.900 |
| ROC-AUC | 0.9974 |
| Real recall | 100.00% |

### Confusion matrix at 0.50

| Actual class | Predicted real | Predicted fake |
|---|---:|---:|
| Real | 125 | 0 |
| Fake | 14 | 63 |

### Screening policy on the same holdout

The app assigns **likely real** at scores of 0.35 or below and **likely fake** at scores of 0.65 or above. Scores in between are **uncertain**.

| Metric | Value |
|---|---:|
| Decision coverage | 71.29% (144/202) |
| Accuracy among likely labels | 99.31% (143/144) |
| Uncertain outcomes | 58 |
| Test articles with no known features | 0 |

These results describe the filtered ISOT holdout. The fitted model and [saved evaluation metrics](artifacts/metrics.json) are in `artifacts/`.

## Run or deploy

For Streamlit Community Cloud, select `main` and `app.py` from this repository after committing the two training outputs. Use a Streamlit account with access to the private GitHub repository.

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

The app uses the model and metrics produced by the notebook. Scores between 0.35 and 0.65 are marked uncertain. The app also abstains when text is too short, outside scope, or has no fitted features.
