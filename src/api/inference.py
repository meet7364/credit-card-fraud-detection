import os
import yaml
import joblib
import pandas as pd
from src.api.schemas import TransactionInput
from typing import Dict, Any, Tuple

class FraudPredictor:
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.model_path = self.config["api"]["model_path"]
        self.scaler_path = self.config["api"]["scaler_path"]
        
        # Load default threshold from config, fallback to 0.5 if not set
        self.default_threshold = self.config["evaluation"].get("default_threshold", 0.5)
        self.cols_to_scale = self.config["preprocessing"]["cols_to_scale"]
        
        self.model = None
        self.scaler = None
        self.load_artifacts()
        
    def load_artifacts(self) -> None:
        """Loads the saved model and RobustScaler artifacts."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}. Train the model first.")
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Scaler file not found at {self.scaler_path}. Preprocess data first.")
            
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        print(f"Loaded model from {self.model_path} and RobustScaler from {self.scaler_path}")
        
    def predict(self, input_data: TransactionInput, threshold: float = None) -> Tuple[float, bool, float]:
        """Predicts fraud probability and classification for a transaction.

        Processes and scales input features, performs model prediction, and applies
        a threshold cutoff.

        Args:
            input_data: TransactionInput pydantic model.
            threshold: Custom decision threshold. Defaults to config default.
            
        Returns:
            Tuple of (fraud_probability, is_fraud, threshold_used)
        """
        if threshold is None:
            threshold = self.default_threshold
            
        # 1. Convert input to DataFrame
        data_dict = input_data.model_dump()
        df = pd.DataFrame([data_dict])
        
        # Ensure column order matches exact expected training structure
        cols_order = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
        df = df[cols_order]
        
        # 2. Scale Amount and Time features using loaded RobustScaler
        df[self.cols_to_scale] = self.scaler.transform(df[self.cols_to_scale])
        
        # 3. Model Inference
        if hasattr(self.model, "score_samples") and not hasattr(self.model, "predict_proba"):
            # If unsupervised IsolationForest
            scores = -self.model.score_samples(df)[0]
            prob = float(scores)
        else:
            # Classification models
            prob = float(self.model.predict_proba(df)[0, 1])
            
        is_fraud = bool(prob >= threshold)
        
        return prob, is_fraud, threshold
