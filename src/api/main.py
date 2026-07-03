import os
import yaml
import json
import logging
import hashlib
from fastapi import FastAPI, HTTPException, Query
from contextlib import asynccontextmanager
from src.api.schemas import TransactionInput, InferenceResponse
from src.api.inference import FraudPredictor

# Setup logging config
log_path = "logs/predictions.log"
os.makedirs(os.path.dirname(log_path), exist_ok=True)

logger = logging.getLogger("fraud_predictions")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    file_handler = logging.FileHandler(log_path)
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

predictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model and scaler on startup
    global predictor
    try:
        predictor = FraudPredictor()
    except Exception as e:
        print(f"Warning: Predictor failed to initialize at startup: {e}")
    yield
    # Clean up resources on shutdown if any

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time transaction scoring system using tuned tree-based models.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health")
def health():
    """Health check endpoint to verify container status and model loading."""
    global predictor
    if predictor is None or predictor.model is None:
        return {"status": "degraded", "detail": "Model artifacts not loaded"}
    return {"status": "healthy", "detail": "API running and model loaded successfully"}

@app.post("/predict", response_model=InferenceResponse)
def predict(
    transaction: TransactionInput,
    threshold: float = Query(None, description="Custom decision threshold (overrides configuration)")
):
    """Scores a credit card transaction and returns fraud classification."""
    global predictor
    if predictor is None or predictor.model is None:
        try:
            # Try lazy initialization if it failed on startup
            predictor = FraudPredictor()
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail=f"Predictor service unavailable (failed to load artifacts): {e}"
            )
            
    try:
        prob, is_fraud, threshold_used = predictor.predict(transaction, threshold=threshold)
        
        # Calculate MD5 hash of input features for unique prediction signature and audit trail
        input_bytes = json.dumps(transaction.model_dump()).encode("utf-8")
        input_hash = hashlib.md5(input_bytes).hexdigest()
        
        # Log entry in JSON format for parsing ease
        log_entry = {
            "input_hash": input_hash,
            "amount": transaction.Amount,
            "time": transaction.Time,
            "fraud_probability": round(prob, 6),
            "is_fraud": is_fraud,
            "threshold_used": threshold_used
        }
        logger.info(json.dumps(log_entry))
        
        return InferenceResponse(
            fraud_probability=prob,
            is_fraud=is_fraud,
            threshold_used=threshold_used
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution error: {str(e)}")
