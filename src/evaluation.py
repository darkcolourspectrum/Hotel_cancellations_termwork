"""Метрики и диагностика ошибок прогноза отмены."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics(y, probability, threshold):
    """Положительный класс соответствует отмене, равенство порогу дает сигнал."""
    signal = np.asarray(probability) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, signal, labels=[0, 1]).ravel()
    return {"ROC_AUC": roc_auc_score(y, probability), "accuracy": accuracy_score(y, signal),
                "precision": precision_score(y, signal, zero_division=0), "recall": recall_score(y, signal),
                "F1": f1_score(y, signal), "TN": tn, "FP": fp, "FN": fn, "TP": tp}


def choose_threshold(y, probability, miss_cost):
    """Перебрать все разные решения, при равных потерях выбрать меньше сигналов."""
    outcomes = pd.DataFrame({"p": probability, "y": np.asarray(y)})
    counts = outcomes.groupby("p").y.agg(["size", "sum"]).sort_index(ascending=False)
    fp = (counts["size"] - counts["sum"]).cumsum().to_numpy()
    fn = outcomes.y.sum() - counts["sum"].cumsum().to_numpy()
    loss = np.r_[miss_cost * outcomes.y.sum(), miss_cost * fn + fp]
    thresholds = np.r_[np.nextafter(counts.index[0], np.inf), counts.index]
    return thresholds[loss.argmin()]


def segment_errors(category, y, signals):
    """Числа ошибок и условные частоты с разными знаменателями."""
    y = np.asarray(y)
    frames = []
    for model, signal in signals.items():
        signal = np.asarray(signal, dtype=bool)
        rows = pd.DataFrame({"группа": category.reset_index(drop=True), "отмен": y,
                             "FP": (y == 0) & signal, "FN": (y == 1) & ~signal})
        counts = rows.groupby("группа", observed=True).agg(
            брони=("отмен", "size"), отмен=("отмен", "sum"), FP=("FP", "sum"), FN=("FN", "sum"))
        counts["ошибки %"] = 100 * (counts.FP + counts.FN) / counts.брони
        counts["FNR %"] = 100 * counts.FN / counts.отмен.replace(0, np.nan)
        counts["FPR %"] = 100 * counts.FP / (counts.брони - counts.отмен).replace(0, np.nan)
        frames.append(counts.assign(модель=model))
    return pd.concat(frames).reset_index()
