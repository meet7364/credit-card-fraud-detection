import pandas as pd
from imblearn.over_sampling import SMOTE
from typing import Tuple, Dict

def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """Applies SMOTE to oversample the minority (fraud) class in the training data.

    CRITICAL METHODOLOGICAL STEP:
    SMOTE must ONLY be applied to the training data. Applying it to the validation/test fold
    or to the dataset before the split is data leakage, as it introduces synthetic examples
    derived from validation/test distributions, leading to artificially inflated performance metrics.
    """
    print(f"Applying SMOTE... Original training shape: {X_train.shape}, positive class ratio: {y_train.mean():.4%}")
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"SMOTE applied. New training shape: {X_resampled.shape}, positive class ratio: {y_resampled.mean():.4%}")
    return X_resampled, y_resampled

def get_class_weights(y_train: pd.Series) -> Dict[int, float]:
    """Computes class weights inversely proportional to class frequencies to handle imbalance.
    
    Weights are computed as: weight = total_samples / (n_classes * class_samples)
    These can be directly passed to sklearn models using `class_weight='balanced'` or as
    a dictionary.
    """
    n_samples = len(y_train)
    n_classes = len(y_train.unique())
    class_counts = y_train.value_counts()
    
    class_weights = {}
    for cls, count in class_counts.items():
        class_weights[int(cls)] = float(n_samples / (n_classes * count))
        
    print(f"Computed class weights: {class_weights}")
    return class_weights
