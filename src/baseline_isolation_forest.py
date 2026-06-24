
from sklearn.ensemble import IsolationForest

def build_iforest():
    return IsolationForest(
        n_estimators=120,
        contamination=0.1,
        random_state=42
    )
