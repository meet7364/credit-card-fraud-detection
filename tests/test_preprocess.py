import os
import pandas as pd
import yaml
from src.features.resampling import apply_smote

def test_stratification():
    """Verifies that the train/test split preserves class ratio (stratification)."""
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    train_path = config["data"]["processed_train_path"]
    test_path = config["data"]["processed_test_path"]
    
    assert os.path.exists(train_path), "Train data file does not exist"
    assert os.path.exists(test_path), "Test data file does not exist"
    
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    train_ratio = df_train["Class"].mean()
    test_ratio = df_test["Class"].mean()
    
    # Class ratios should be close (around 0.17%)
    assert abs(train_ratio - test_ratio) < 0.0001, f"Imbalance ratio mismatch: Train={train_ratio:.6f}, Test={test_ratio:.6f}"
    
    # Original total positive: 492. Train split: 394 (80%). Test split: 98 (20%).
    assert df_train["Class"].sum() == 394
    assert df_test["Class"].sum() == 98

def test_smote_leakage():
    """Verifies that applying SMOTE correctly oversamples the training set and does not contaminate the test set."""
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    train_path = config["data"]["processed_train_path"]
    test_path = config["data"]["processed_test_path"]
    
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    X_train = df_train.drop(columns=["Class"])
    y_train = df_train["Class"]
    
    # Apply SMOTE
    X_res, y_res = apply_smote(X_train, y_train, random_state=42)
    
    # Check that minority class is perfectly balanced (1:1) in SMOTE output
    assert len(X_res) > len(X_train)
    assert y_res.mean() == 0.5
    
    # Verify that test set sizes and class counts remain unchanged
    assert len(df_test) == 56962
    assert df_test["Class"].sum() == 98
