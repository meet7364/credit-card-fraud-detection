import os
import shap
import matplotlib.pyplot as plt
import pandas as pd
from typing import Any

def explain_model_shap(model: Any, X_test: pd.DataFrame, save_dir: str = "models/artifacts") -> shap.Explainer:
    """Initializes a SHAP TreeExplainer on the final model and generates/saves a global summary plot.

    SHAP values represent the additive contribution of each feature to the model's prediction
    relative to the baseline expectation.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # TreeExplainer is optimized for tree-based ensembles (XGBoost, LightGBM, Random Forest)
    explainer = shap.TreeExplainer(model)
    
    # We sample 1000 observations from the test set for SHAP computation.
    # Computing SHAP values on the entire test set (~57k rows) can be computationally expensive.
    sample_size = min(1000, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=42)
    
    print(f"Calculating SHAP values for {sample_size} test samples...")
    shap_values = explainer(X_sample)
    
    # Generate and save summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False)
    summary_plot_path = os.path.join(save_dir, "shap_summary_plot.png")
    plt.savefig(summary_plot_path, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summary plot to {summary_plot_path}")
    
    return explainer

def explain_single_prediction_shap(
    explainer: shap.Explainer,
    instance: pd.DataFrame,
    save_path: str = None
) -> None:
    """Generates a SHAP waterfall plot to explain a single prediction.

    Args:
        explainer: The fitted SHAP TreeExplainer.
        instance: A single-row DataFrame containing the transaction to explain.
        save_path: Path where the resulting plot will be saved.
    """
    # Calculate SHAP values for the instance
    shap_values = explainer(instance)
    
    # Plot waterfall explanation
    plt.figure(figsize=(10, 6))
    
    # waterfall takes the Explanation object for a single instance
    shap.plots.waterfall(shap_values[0], show=False)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"Saved SHAP single prediction plot to {save_path}")
    else:
        plt.show()
