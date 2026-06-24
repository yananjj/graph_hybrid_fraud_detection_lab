
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_generator import generate_data
from src.feature_engineering import build_graph_features
from src.baseline_isolation_forest import build_iforest
from src.hybrid_model import build_hybrid, combine_scores
from src.evaluation import evaluate
from src.visualization import plot_scores

def main():
    data = generate_data()

    data = build_graph_features(data)

    features = ["amount","acc_freq","acc_mean","merch_freq","pair_strength","log_amount"]

    X = data[features]
    y = data["is_fraud"]

    # baseline unsupervised
    iforest = build_iforest()
    iforest.fit(X)
    base_scores = -iforest.decision_function(X)

    # hybrid
    clf = build_hybrid()
    X2 = X.copy()
    X2["anomaly"] = base_scores
    clf.fit(X2, y)

    final_scores = clf.predict_proba(X2)[:,1]

    metrics = {
        "iforest": evaluate(y, base_scores),
        "hybrid": evaluate(y, final_scores)
    }

    Path("outputs").mkdir(exist_ok=True)
    pd.Series(metrics).to_json("outputs/metrics.json")

    plot_scores(y.values, final_scores, "outputs/scores.png")

    print(metrics)

if __name__ == "__main__":
    main()
