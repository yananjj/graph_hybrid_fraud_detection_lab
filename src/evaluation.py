
from sklearn.metrics import roc_auc_score, average_precision_score

def evaluate(y_true, y_score):
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score))
    }
