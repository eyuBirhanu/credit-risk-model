from typing import Literal

from pydantic import BaseModel, Field

from src.predict import CHANNELS, PRICING_STRATEGIES, PRODUCT_CATEGORIES

class CreditScoringRequest(BaseModel):
    # --- NUMERICAL FEATURES ---
    Total_Spend: float = Field(..., description="Sum of all transaction values")
    Avg_Transaction_Value: float = Field(..., description="Average value per transaction")
    Transaction_Frequency: float = Field(..., description="Total number of transactions")
    Transaction_Variability: float = Field(..., description="Standard deviation of transaction amounts")
    Recency: float = Field(..., description="Days since last transaction")
    
    # --- CATEGORICAL FEATURES ---
    # Only names the model was trained on. Any other name gets a 422 error,
    # because the model would otherwise ignore it without a warning.
    ProductCategory: Literal[tuple(PRODUCT_CATEGORIES)] = Field(..., examples=["airtime"])
    ChannelId: Literal[tuple(CHANNELS)] = Field(..., examples=["ChannelId_3"])
    PricingStrategy: Literal[tuple(PRICING_STRATEGIES)] = Field(..., examples=[2])

class CreditScoringResponse(BaseModel):
    risk_probability: float
    risk_label: str
    model_version: str