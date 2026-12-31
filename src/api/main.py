from fastapi import FastAPI, HTTPException
import logging

from src.predict import load_pipeline, score
from .pydantic_models import CreditScoringRequest, CreditScoringResponse

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Bati Bank Credit Scoring API")

# Global variable to hold the model
model = None

@app.on_event("startup")
def load_model():
    """
    On startup, load the pipeline directly from the local file.
    This is more robust than relying on MLflow's dynamic paths.
    """
    global model
    try:
        model = load_pipeline()
        logger.info("✅ Model loaded successfully from local artifact.")
        
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        # We don't raise e here to allow the API to start, 
        # but predictions will fail if model is None
        pass

@app.get("/")
def health_check():
    status = "active" if model is not None else "inactive (model missing)"
    return {"status": status}

@app.post("/predict", response_model=CreditScoringResponse)
def predict_credit_risk(request: CreditScoringRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Check server logs.")
    
    try:
        prob_high_risk = score(model, request.model_dump())
        label = "High Risk" if prob_high_risk > 0.5 else "Low Risk"
        
        return {
            "risk_probability": round(prob_high_risk, 4),
            "risk_label": label,
            "model_version": "v2_production"
        }
        
    except Exception as e:
        logger.error(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))