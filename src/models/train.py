import os
import joblib
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from src.evaluation.metrics import precision_recall_auc, confusion_matrix_at_threshold
from src.features.resampling import apply_smote, get_class_weights
from typing import Dict, Any, Tuple, List

def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_cv(
    model_name: str,
    model_class: Any,
    model_params: Dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
    resample_method: str = "none"
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Runs Stratified K-Fold CV for a classification model and returns evaluation metrics.
    
    Resample method options: 'none', 'smote', 'class_weight'.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    pr_aucs = []
    precisions = []
    recalls = []
    f1s = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train_fold, y_train_fold = X.iloc[train_idx], y.iloc[train_idx]
        X_val_fold, y_val_fold = X.iloc[val_idx], y.iloc[val_idx]
        
        # Instantiate model copy
        params = model_params.copy()
        
        # Apply resampling only on training fold
        if resample_method == "smote":
            X_train_fold_res, y_train_fold_res = apply_smote(X_train_fold, y_train_fold, random_state=random_state)
            clf = model_class(**params)
            clf.fit(X_train_fold_res, y_train_fold_res)
        elif resample_method == "class_weight":
            if "class_weight" in params or model_name == "logistic_regression" or model_name == "random_forest":
                params["class_weight"] = "balanced"
            elif model_name == "xgboost":
                # For XGBoost, scale_pos_weight = count(negative) / count(positive)
                ratio = (y_train_fold == 0).sum() / (y_train_fold == 1).sum()
                params["scale_pos_weight"] = ratio
            clf = model_class(**params)
            clf.fit(X_train_fold, y_train_fold)
        else:
            clf = model_class(**params)
            clf.fit(X_train_fold, y_train_fold)
            
        # Predict probabilities
        y_probs = clf.predict_proba(X_val_fold)[:, 1]
        
        # Evaluate
        pr_auc = precision_recall_auc(y_val_fold, y_probs)
        metrics = confusion_matrix_at_threshold(y_val_fold.values, y_probs, 0.5)
        
        pr_aucs.append(pr_auc)
        precisions.append(metrics["precision"])
        recalls.append(metrics["recall"])
        f1s.append(metrics["f1_score"])
        
    return pr_aucs, precisions, recalls, f1s

def run_cv_isolation_forest(
    model_params: Dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Runs Stratified K-Fold CV for Isolation Forest (unsupervised anomaly detection)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    pr_aucs = []
    precisions = []
    recalls = []
    f1s = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train_fold = X.iloc[train_idx]
        X_val_fold, y_val_fold = X.iloc[val_idx], y.iloc[val_idx]
        
        # Isolation Forest is fit only on Class = 0 (normal transactions) in the training fold
        # to treat fraud as true anomalies.
        X_train_normal = X_train_fold[y.iloc[train_idx] == 0]
        
        clf = IsolationForest(**model_params)
        clf.fit(X_train_normal)
        
        # Anomaly score is negated score_samples. Lower score_samples = more anomalous.
        # -score_samples gives higher value for anomalies (fraud)
        y_scores = -clf.score_samples(X_val_fold)
        
        # Normalize scores to 0-1 range to represent a pseudo-probability
        y_scores_min = y_scores.min()
        y_scores_max = y_scores.max()
        if y_scores_max - y_scores_min > 0:
            y_probs = (y_scores - y_scores_min) / (y_scores_max - y_scores_min)
        else:
            y_probs = y_scores
            
        pr_auc = precision_recall_auc(y_val_fold, y_probs)
        
        # Sweeping for optimal threshold to classify (since 0.5 is meaningless for Isolation Forest scores)
        # Using a default percentile-based threshold based on expected contamination
        threshold = np.percentile(y_probs, 100 * (1 - model_params.get("contamination", 0.0017)))
        metrics = confusion_matrix_at_threshold(y_val_fold.values, y_probs, threshold)
        
        pr_aucs.append(pr_auc)
        precisions.append(metrics["precision"])
        recalls.append(metrics["recall"])
        f1s.append(metrics["f1_score"])
        
    return pr_aucs, precisions, recalls, f1s

def train_and_save_best_model(
    best_model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: Dict[str, Any],
    resample_method: str = "smote"
) -> Any:
    """Trains the selected best model on the complete training set and saves it as a joblib artifact."""
    model_params = config["models"][best_model_name].copy()
    random_state = config["data"]["random_state"]
    
    print(f"Training final {best_model_name} model on full training set using resample_method={resample_method}...")
    
    if best_model_name == "logistic_regression":
        model_class = LogisticRegression
        if resample_method == "class_weight":
            model_params["class_weight"] = "balanced"
    elif best_model_name == "random_forest":
        model_class = RandomForestClassifier
        if resample_method == "class_weight":
            model_params["class_weight"] = "balanced"
    elif best_model_name == "xgboost":
        model_class = XGBClassifier
        if resample_method == "class_weight":
            ratio = (y_train == 0).sum() / (y_train == 1).sum()
            model_params["scale_pos_weight"] = ratio
    else:
        raise ValueError(f"Unknown supervised model name {best_model_name}")
        
    if resample_method == "smote":
        X_train_res, y_train_res = apply_smote(X_train, y_train, random_state=random_state)
        model = model_class(**model_params)
        model.fit(X_train_res, y_train_res)
    else:
        model = model_class(**model_params)
        model.fit(X_train, y_train)
        
    # Save best model
    best_model_path = config["artifacts"]["best_model_path"]
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    joblib.dump(model, best_model_path)
    print(f"Successfully saved final model to {best_model_path}")
    return model

if __name__ == "__main__":
    # Test loading and executing
    config = load_config()
    train_path = config["data"]["processed_train_path"]
    if os.path.exists(train_path):
        df_train = pd.read_csv(train_path)
        X = df_train.drop(columns=["Class"])
        y = df_train["Class"]
        
        # Test a simple LogReg CV
        pr, prec, rec, f1 = run_cv(
            "logistic_regression",
            LogisticRegression,
            config["models"]["logistic_regression"],
            X, y,
            n_splits=3,
            resample_method="none"
        )
        print(f"Test CV Logistic Regression PR-AUC: {np.mean(pr):.4f}")
    else:
        print("Processed train path does not exist. Run preprocess.py first.")
