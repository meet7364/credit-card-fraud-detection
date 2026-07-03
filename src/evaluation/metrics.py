import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix, precision_score, recall_score, f1_score
from typing import Dict, Any, Tuple

def precision_recall_auc(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    """Computes Precision-Recall Area Under the Curve (PR-AUC / Average Precision).
    
    PR-AUC is highly preferred over ROC-AUC for imbalanced datasets because it focuses
    on the minority class, ignoring the True Negatives which can overwhelm ROC-AUC.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    return float(auc(recall, precision))

def confusion_matrix_at_threshold(y_true: np.ndarray, y_probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    """Computes standard classification metrics and a confusion matrix at a specific classification threshold.
    
    Args:
        y_true: Ground truth labels (0 or 1).
        y_probs: Predicted probabilities of the positive class.
        threshold: Decision boundary probability threshold.
    """
    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        # Fallback if binary labels are not fully represented
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        tp = np.sum((y_true == 1) & (y_pred == 1))
        cm = np.array([[tn, fp], [fn, tp]])
        
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return {
        "threshold": threshold,
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }

def cost_based_threshold_search(
    y_true: np.ndarray, 
    y_probs: np.ndarray, 
    cost_fn: float = 10.0, 
    cost_fp: float = 1.0
) -> Tuple[float, float, Dict[float, float]]:
    """Sweeps thresholds and returns the threshold that minimizes the cost-based objective.

    Objective function to minimize: Total Cost = (FN * cost_fn) + (FP * cost_fp)
    
    - False Negatives (FN): Missed fraud. Highly costly because the bank absorbs the loss.
    - False Positives (FP): Blocked legitimate transactions. Moderately costly (customer friction).
    
    We sweep thresholds from 0.01 to 0.99 and select the one minimizing the total cost.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    min_cost = float("inf")
    best_threshold = 0.5
    cost_history = {}
    
    for t in thresholds:
        y_pred = (y_probs >= t).astype(int)
        
        # Calculate FP and FN
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
            
        cost = fn * cost_fn + fp * cost_fp
        cost_history[float(t)] = float(cost)
        
        if cost < min_cost:
            min_cost = float(cost)
            best_threshold = float(t)
            
    return best_threshold, min_cost, cost_history

def plot_pr_curve(y_true: np.ndarray, y_probs: np.ndarray, model_name: str, save_path: str = None) -> None:
    """Plots and optionally saves the Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f"{model_name} (PR-AUC = {pr_auc:.4f})", lw=2)
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision (Positive Predictive Value)")
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.6)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
