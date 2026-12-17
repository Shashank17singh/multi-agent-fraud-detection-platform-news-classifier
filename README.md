# Multi Agent Fraud Detection Platform — News Classifier

Screens English news about financial and economic fraud. The scope gate looks for both an economic theme and a fraud signal. The model returns likely real, likely fake or uncertain. It uses article text as a screening signal and does not verify claims against external evidence.

## Train on Kaggle

1. Import `notebooks/economic_fraud_news.ipynb` into a Kaggle notebook.
2. Attach [ISOT Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) as an input and run all cells on CPU. The notebook uses the mounted CSV files and needs no internet access.
3. Copy `model.json.gz` and `metrics.json` from the notebook output into `artifacts/` in this repository.

Training filters the Kaggle data to candidate economic-fraud articles using the same scope gate as inference. It inherits each selected article’s ISOT label, drops exact duplicates and conflicting labels, and groups identical normalized headlines across the stratified split. TF-IDF and Logistic Regression fit only the training split. Reported figures cover the selected ISOT holdout. Keyword scope is approximate, and the input labels can reflect publisher and style shortcuts.

The upstream dataset card lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is a noncommercial academic demo. The repository excludes the raw articles.

## Kaggle training run

[Saved notebook, version 1](https://www.kaggle.com/code/shashanksingh17/economic-fraud-news-classifier?scriptVersionId=384047128). The run retained 1,014 candidate economic-fraud articles, using 812 for training and 202 for testing.

| Holdout metric | Value |
|---|---:|
| Accuracy at 0.50 | 93.07% |
| Fake-class F1 at 0.50 | 0.900 |
| ROC-AUC | 0.9974 |
| Share receiving a likely label | 71.29% |
| Accuracy among likely labels | 99.31% |

The fitted model and full metrics from that run are in `artifacts/`.

## Run or deploy

For Streamlit Community Cloud, select `main` and `app.py` from this repository after committing the two training outputs. Use a Streamlit account with access to the private GitHub repository.

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

The app uses the model and metrics produced by the notebook. Scores between 0.35 and 0.65 are marked uncertain. The app also abstains when text is too short, outside scope, or has no fitted features.
