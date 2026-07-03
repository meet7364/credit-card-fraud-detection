import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from src.data.load_data import load_raw_data, load_config
from typing import Tuple

def preprocess_and_split(config_path: str = "config/config.yaml") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Preprocesses raw credit card data by scaling 'Time' and 'Amount' and performing
    a stratified train/test split.

    CRITICAL METHODOLOGICAL STEP:
    The train/test split is performed BEFORE scaling or resampling to prevent any data leakage.
    Fitting a scaler on the entire dataset would leak the test set's mean/std/median/IQR into the training set.
    Thus, RobustScaler is fit ONLY on the training split, and applied to both train and test.
    """
    config = load_config(config_path)
    df = load_raw_data(config_path)
    
    # 1. Stratified split BEFORE scaling to prevent data leakage.
    X = df.drop(columns=["Class"])
    y = df["Class"]
    
    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    
    print(f"Performed stratified split: Train size={len(X_train)}, Test size={len(X_test)}")
    print(f"Train Class distribution: {y_train.value_counts().to_dict()}")
    print(f"Test Class distribution: {y_test.value_counts().to_dict()}")
    
    # 2. Scale Amount and Time. Fit ONLY on X_train.
    cols_to_scale = config["preprocessing"]["cols_to_scale"]
    scaler = RobustScaler()
    
    # Create copy to avoid SettingWithCopyWarning
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    
    # Combine back with Class for saving
    train_processed = pd.concat([X_train_scaled, y_train], axis=1)
    test_processed = pd.concat([X_test_scaled, y_test], axis=1)
    
    # 3. Save scaler artifact
    scaler_dir = os.path.dirname(config["artifacts"]["scaler_path"])
    os.makedirs(scaler_dir, exist_ok=True)
    joblib.dump(scaler, config["artifacts"]["scaler_path"])
    print(f"Saved fitted RobustScaler to {config['artifacts']['scaler_path']}")
    
    # 4. Save processed train and test sets
    os.makedirs(os.path.dirname(config["data"]["processed_train_path"]), exist_ok=True)
    train_processed.to_csv(config["data"]["processed_train_path"], index=False)
    test_processed.to_csv(config["data"]["processed_test_path"], index=False)
    print(f"Saved processed train and test sets to data/processed/")
    
    return train_processed, test_processed

if __name__ == "__main__":
    preprocess_and_split()
