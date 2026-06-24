
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def build_hybrid():
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")

    return clf

def combine_scores(iforest, clf, X):
    anomaly = -iforest.decision_function(X)
    X2 = X.copy()
    X2["anomaly"] = anomaly
    return clf.predict_proba(X2)[:, 1]
