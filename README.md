# Credit Risk Scoring Model

Scores credit risk for customers who have no credit history, using only their transaction behaviour. A Streamlit dashboard shows each score and explains it with SHAP.

Built during the 10 Academy AI & Data Engineering fellowship. The brief is a bank offering Buy Now, Pay Later to e-commerce customers.

![Dashboard showing a customer's risk score](./screenshot.png)

## How it works

1. **Features:** transactions are grouped per customer (spend, frequency, variability, recency).
2. **Label:** the data has no default history, so customers are clustered with K-Means on recency, frequency and monetary value (RFM). The least engaged cluster is labelled high risk.
3. **Model:** a scikit-learn pipeline with a random forest, tracked in MLflow.
4. **Dashboard:** Streamlit gives a score and a SHAP explanation.

## Limitations

- The label is a **proxy** for risk, not a record of real defaults.
- The model's inputs include the same behaviour used to create the label, so its near-perfect test score (ROC AUC 1.0) shows that it learned the labelling rule. It does **not** show that it predicts defaults.
- Real use would need repayment data and a fresh evaluation.

## Run it

```bash
git clone https://github.com/eyuBirhanu/credit-risk-model.git
cd credit-risk-model
pip install -r requirements.txt
streamlit run dashboard.py
```

Tests: `pytest`

## Structure

| Path | Contents |
|---|---|
| `src/` | Features, labelling, training and API |
| `dashboard.py` | Streamlit app |
| `notebooks/` | Data exploration |
| `tests/` | Unit tests |

The dataset is not included.
