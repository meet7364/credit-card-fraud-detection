import os
import urllib.request
import pandas as pd
import yaml
from typing import Dict, Any

def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Loads configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def download_dataset(download_url: str, raw_path: str) -> None:
    """Downloads the creditcard dataset if it doesn't exist locally."""
    if os.path.exists(raw_path):
        return

    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    print(f"Downloading dataset from {download_url} to {raw_path}...")
    urllib.request.urlretrieve(download_url, raw_path)
    print("Download completed.")

def validate_schema(df: pd.DataFrame) -> bool:
    """Validates the schema of the loaded dataset.

    Expected columns: Time, V1-V28, Amount, Class.
    """
    expected_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    
    missing_cols = set(expected_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Schema validation failed: Missing columns {missing_cols}")
    
    if df.shape[0] == 0:
        raise ValueError("Dataset is empty.")
    
    if df["Class"].isnull().any():
        raise ValueError("Dataset has null values in target Class column.")
        
    return True

def load_raw_data(config_path: str = "config/config.yaml") -> pd.DataFrame:
    """Loads the raw credit card fraud dataset from the local path.
    Downloads it first if not present.
    """
    config = load_config(config_path)
    raw_path = config["data"]["raw_path"]
    download_url = config["data"]["download_url"]
    
    if not os.path.exists(raw_path):
        download_dataset(download_url, raw_path)
        
    df = pd.read_csv(raw_path)
    validate_schema(df)
    print(f"Loaded dataset with shape {df.shape}")
    return df

if __name__ == "__main__":
    # Test script locally
    try:
        load_raw_data()
    except Exception as e:
        print(f"Error loading data: {e}")
