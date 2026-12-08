
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu


def lead_test(frame):
    canceled = frame.loc[frame["is_canceled"].eq(1), "lead_time"]
    completed = frame.loc[frame["is_canceled"].eq(0), "lead_time"]
    result = mannwhitneyu(canceled, completed, alternative="two-sided",
                          method="asymptotic")
    return {"медиана, отмена": canceled.median(),
            "медиана, заезд": completed.median(),
            "U": result.statistic, "p": result.pvalue,
            "вероятность превосходства": result.statistic / (len(canceled) * len(completed))}


def category_test(frame, feature):
    counts = pd.crosstab(frame[feature], frame["is_canceled"])
    chi, p, dof, expected = chi2_contingency(counts, correction=False)
    return {"χ²": chi, "df": dof, "p": p, "V Крамера": np.sqrt(chi / len(frame)),
            "мин. ожидаемая частота": expected.min()}


def format_p(value):
    return "< 1e-300" if value < 1e-300 else f"{value:.2g}"
