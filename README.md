# Credit Risk Scoring Model

Scores credit risk for customers who have no credit history, using only their transaction behaviour. A Streamlit dashboard shows each score and explains it with SHAP.

Built during the 10 Academy AI & Data Engineering fellowship. The brief is a bank offering Buy Now, Pay Later to e-commerce customers.

![Dashboard showing a customer's risk score](./screenshot.png)

## How it works

1. **Features:** transactions are grouped per customer (spend, frequency, variability, recency).
2. **Label:** the data has no default history, so customers are clustered with K-Means on recency, frequency and monetary value (RFM). The least engaged cluster is labelled high risk.
3. **Model:** a scikit-learn pipeline with a random forest, tracked in MLflow.
4. **Dashboard:** Streamlit shows a score, and a SHAP chart of what raised or lowered it.
5. **API:** the same score through FastAPI. Names the model doesn't know are rejected instead of ignored.

## Limitations

- The label is a **proxy** for risk, not a record of real defaults.
- The model's inputs include the same behaviour used to create the label, so its near-perfect test score (ROC AUC 1.0) shows that it learned the labelling rule. It does **not** show that it predicts defaults.
- The score depends mostly on one thing: how long ago the customer last bought something (82% of the model's feature importance).
- Real use would need repayment data and a fresh evaluation.

## Run it

```bash
git clone https://github.com/eyuBirhanu/credit-risk-model.git
cd credit-risk-model
pip install -r requirements.txt
streamlit run dashboard.py
```

Use Python 3.12. The trained model is included, so the dashboard works without the dataset.

```bash
uvicorn src.api.main:app     # API, with docs at http://localhost:8000/docs
python -m pytest             # tests
```

## Structure

| Path | Contents |
|---|---|
| `src/` | Features, labelling, training, scoring and API |
| `models/` | The trained model |
| `dashboard.py` | Streamlit app |
| `notebooks/` | Data exploration |
| `tests/` | Unit tests |

The dataset is not included. To train again, put it at `data/raw/data.csv` and run `python -m src.train`.
