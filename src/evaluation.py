import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

def overall_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }

def group_fpr_fnr(y_true, y_prob, group, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    results = {}

    for g in sorted(set(group)):
        idx = (group == g)
        yt = np.asarray(y_true)[idx]
        yp = np.asarray(y_pred)[idx]

        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

        fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
        fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
        acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else np.nan

        results[g] = {"fpr": float(fpr), "fnr": float(fnr), "accuracy": float(acc)}

    return results

def print_group_report(group_stats):
    for g, m in group_stats.items():
        print(f"{g:16s}  FPR={m['fpr']:.3f}  FNR={m['fnr']:.3f}  ACC={m['accuracy']:.3f}")

def gaps(group_stats, g1="African-American", g2="Caucasian"):
    # gap = g1 - g2
    return {
        "fpr_gap": group_stats[g1]["fpr"] - group_stats[g2]["fpr"],
        "fnr_gap": group_stats[g1]["fnr"] - group_stats[g2]["fnr"],
        "acc_gap": group_stats[g1]["accuracy"] - group_stats[g2]["accuracy"],
    }
