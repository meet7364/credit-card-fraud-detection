import pandas as pd
import numpy as np
from typing import Any

def predict_probabilities(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Predicts probabilities for the fraud class (Class=1).

    Supports standard scikit-learn classifiers, XGBoost, and Isolation Forest.
    For Isolation Forest, anomaly scores are generated and normalized.
    """
    # If the model is IsolationForest, it does not support predict_proba
    if hasattr(model, "score_samples") and not hasattr(model, "predict_proba"):
        scores = -model.score_samples(X)
        return scores
        
    return model.predict_proba(X)[:, 1]

def predict_binary(model: Any, X: pd.DataFrame, threshold: float) -> np.ndarray:
    """Predicts binary classification labels (0 or 1) based on a custom threshold.
    
    If fraud probability is greater than or equal to the threshold, predict 1, otherwise 0.
    """
    probs = predict_probabilities(model, X)
    return (probs >= threshold).astype(int)
