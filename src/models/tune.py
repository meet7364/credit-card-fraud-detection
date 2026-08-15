import optuna
import xgboost as xgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.evaluation.metrics import precision_recall_auc
from src.features.resampling import apply_smote
from typing import Dict, Any, Tuple

def tune_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 15,
    n_splits: int = 3,
    resample_method: str = "smote",
    random_state: int = 42
) -> Tuple[Dict[str, Any], float]:
    """Tunes XGBoost hyperparameters using Optuna to maximize cross-validated PR-AUC.

    Args:
        X: Training features.
        y: Training labels.
        n_trials: Number of parameter combination trials.
        n_splits: K-Fold splits for evaluation.
        resample_method: Strategy to use ('none', 'smote', 'class_weight').
        random_state: Random state for reproducibility.
    """
    
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 250),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state": random_state,
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "n_jobs": -1
        }
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        pr_aucs = []
        
        for train_idx, val_idx in skf.split(X, y):
            X_train_fold, y_train_fold = X.iloc[train_idx], y.iloc[train_idx]
            X_val_fold, y_val_fold = X.iloc[val_idx], y.iloc[val_idx]
            
            # Create a localized copy of params because scale_pos_weight varies by fold
            fold_params = params.copy()
            
            if resample_method == "smote":
                X_train_fold_res, y_train_fold_res = apply_smote(X_train_fold, y_train_fold, random_state=random_state)
                model = xgb.XGBClassifier(**fold_params)
                model.fit(X_train_fold_res, y_train_fold_res)
            elif resample_method == "class_weight":
                ratio = (y_train_fold == 0).sum() / (y_train_fold == 1).sum()
                fold_params["scale_pos_weight"] = ratio
                model = xgb.XGBClassifier(**fold_params)
                model.fit(X_train_fold, y_train_fold)
            else:
                model = xgb.XGBClassifier(**fold_params)
                model.fit(X_train_fold, y_train_fold)
                
            y_probs = model.predict_proba(X_val_fold)[:, 1]
            pr_aucs.append(precision_recall_auc(y_val_fold, y_probs))
            
        return float(np.mean(pr_aucs))
        
    # Disable optuna logs to avoid cluttering output
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    print(f"Running Optuna study with {n_trials} trials to tune XGBoost, resample_method={resample_method}...")
    study.optimize(objective, n_trials=n_trials)
    
    print(f"Optuna tuning completed. Best cross-validated PR-AUC: {study.best_value:.4f}")
    print(f"Best trial parameters: {study.best_params}")
    return study.best_params, float(study.best_value)
