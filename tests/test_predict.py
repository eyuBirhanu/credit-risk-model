import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.predict import CHANNELS, PRICING_STRATEGIES, PRODUCT_CATEGORIES, explain, load_pipeline, score

ACTIVE = {
    'Total_Spend': 500000.0, 'Avg_Transaction_Value': 5000.0, 'Transaction_Variability': 1000.0,
    'Transaction_Frequency': 100, 'Recency': 1,
    'ProductCategory': 'airtime', 'ChannelId': 'ChannelId_3', 'PricingStrategy': 2,
}
INACTIVE = {**ACTIVE, 'Total_Spend': 1000.0, 'Avg_Transaction_Value': 1000.0,
            'Transaction_Variability': 0.0, 'Transaction_Frequency': 1, 'Recency': 80}


@pytest.fixture(scope='module')
def pipeline():
    return load_pipeline()


def test_every_option_is_known_to_the_model(pipeline):
    encoder = pipeline.named_steps['preprocessor'].woe_encoder.ordinal_encoder
    known = {m['col']: {name for name in m['mapping'].index if name == name}  # skip NaN
             for m in encoder.category_mapping}
    assert set(PRODUCT_CATEGORIES) <= known['ProductCategory']
    assert set(CHANNELS) == known['ChannelId']
    assert set(PRICING_STRATEGIES) == known['PricingStrategy']


def test_inactive_customer_scores_higher(pipeline):
    assert score(pipeline, ACTIVE) < 0.5 < score(pipeline, INACTIVE)


@pytest.mark.parametrize('customer', [ACTIVE, INACTIVE])
def test_explanation_adds_up_to_the_score(pipeline, customer):
    average, impact = explain(pipeline, customer)
    assert len(impact) == 8
    assert average + impact.sum() == pytest.approx(score(pipeline, customer), abs=1e-6)


def test_api_scores_known_names_and_rejects_unknown_ones(pipeline):
    with TestClient(app) as client:
        response = client.post('/predict', json=INACTIVE)
        assert response.status_code == 200
        assert response.json()['risk_label'] == 'High Risk'
        assert response.json()['risk_probability'] == pytest.approx(score(pipeline, INACTIVE), abs=1e-4)
        assert client.post('/predict', json={**ACTIVE, 'ProductCategory': 'Airtime'}).status_code == 422
