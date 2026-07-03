import numpy as np
from src.evaluation.metrics import cost_based_threshold_search, precision_recall_auc

def test_cost_based_threshold_search():
    """Verifies cost-based threshold search on a deterministic toy dataset.

    Given:
        y_true = [0, 0, 0, 1, 1]
        y_probs = [0.1, 0.2, 0.4, 0.3, 0.8]
        cost_fp = 1.0, cost_fn = 10.0

    Cost analysis per threshold interval:
        - t in (0.2, 0.3] -> predictions: [0, 0, 1, 1, 1] -> FP=1 (idx 2), FN=0 -> Cost = 1*1 + 0*10 = 1.0 (Optimal)
        - t in (0.3, 0.4] -> predictions: [0, 0, 1, 0, 1] -> FP=1 (idx 2), FN=1 (idx 3) -> Cost = 1*1 + 1*10 = 11.0
        - t in (0.4, 0.8] -> predictions: [0, 0, 0, 0, 1] -> FP=0, FN=1 (idx 3) -> Cost = 0*1 + 1*10 = 10.0
        - t in (0.8, 1.0] -> predictions: [0, 0, 0, 0, 0] -> FP=0, FN=2 -> Cost = 0*1 + 2*10 = 20.0
    """
    y_true = np.array([0, 0, 0, 1, 1])
    y_probs = np.array([0.1, 0.2, 0.4, 0.3, 0.8])
    
    best_threshold, min_cost, cost_history = cost_based_threshold_search(
        y_true, y_probs, cost_fn=10.0, cost_fp=1.0
    )
    
    # Best threshold should lie in (0.2, 0.3] (e.g. 0.25)
    assert 0.2 < best_threshold <= 0.3, f"Unexpected best threshold: {best_threshold}"
    # Minimum cost should be exactly 1.0
    assert min_cost == 1.0, f"Unexpected min cost: {min_cost}"

def test_pr_auc_bounds():
    """Verifies that PR-AUC is bounded between 0.0 and 1.0."""
    y_true = np.array([0, 0, 1, 1])
    y_probs = np.array([0.1, 0.4, 0.3, 0.8])
    
    score = precision_recall_auc(y_true, y_probs)
    assert 0.0 <= score <= 1.0, f"PR-AUC {score} out of bounds"
