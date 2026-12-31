"""Load the saved model, score one customer and explain the score."""
import os

import joblib
import numpy as np
import pandas as pd
import shap

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'artifacts', 'pipeline.pkl')

# The exact names used in the training data. The model gives any other name a
# neutral value, so a wrong name would silently have no effect on the score.
PRODUCT_CATEGORIES = [
    'airtime', 'financial_services', 'data_bundles', 'utility_bill',
    'tv', 'movies', 'ticket', 'transport',
]
CHANNELS = ['ChannelId_1', 'ChannelId_2', 'ChannelId_3', 'ChannelId_5']
PRICING_STRATEGIES = [0, 1, 2, 4]  # numbers, not text

# The column order the model was trained on.
COLUMNS = [
    'Total_Spend', 'Avg_Transaction_Value', 'Transaction_Variability', 'Transaction_Frequency',
    'ProductCategory', 'ChannelId', 'PricingStrategy', 'Recency',
]


def load_pipeline():
    return joblib.load(MODEL_PATH)


def score(pipeline, customer: dict) -> float:
    """Return how closely the customer matches the high-risk group, from 0 to 1."""
    return float(pipeline.predict_proba(pd.DataFrame([customer])[COLUMNS])[0][1])


def explain(pipeline, customer: dict) -> tuple[float, pd.Series]:
    """Return the average score and how much each feature moved this one."""
    features = pipeline.named_steps['preprocessor'].transform(pd.DataFrame([customer])[COLUMNS])
    explanation = shap.TreeExplainer(pipeline.named_steps['classifier'])(features)
    values = pd.Series(explanation.values[0, :, 1], index=features.columns)
    return float(np.ravel(explanation.base_values)[1]), values.sort_values(key=abs, ascending=False)
