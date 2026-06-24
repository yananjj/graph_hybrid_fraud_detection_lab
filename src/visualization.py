
import matplotlib.pyplot as plt

def plot_scores(y_true, scores, path):
    plt.figure()
    plt.hist(scores[y_true==0], bins=40, alpha=0.6, label="non-fraud")
    plt.hist(scores[y_true==1], bins=40, alpha=0.6, label="fraud")
    plt.legend()
    plt.title("Risk Score Distribution")
    plt.savefig(path)
    plt.close()
