"""Спецификация входов, групповое разбиение и оценки важности."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
NUMERIC = ["lead_time", "arrival_date_year", "arrival_month", "arrival_date_day_of_month",
           "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
           "babies", "is_repeated_guest", "previous_cancellations",
           "previous_bookings_not_canceled", "has_agent", "has_company"]
CATEGORICAL = ["meal", "market_segment", "distribution_channel", "reserved_room_type",
               "customer_type"]
FEATURES = NUMERIC + CATEGORICAL
SENSITIVE = ["country", "deposit_type", "adr", "required_car_parking_spaces",
             "total_of_special_requests"]


def holdout_indices(y, groups):
    """Выбрать один из пяти фолдов по близости размера и доли отмен."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = splitter.split(np.zeros(len(y)), y, groups)
    return min(folds, key=lambda pair: abs(len(pair[1]) / len(y) - 0.2)
               + abs(y.iloc[pair[1]].mean() - y.mean()))


def make_forest(columns):
    cats = [c for c in columns if c in CATEGORICAL + ["country", "deposit_type"]]
    nums = [c for c in columns if c not in cats]
    encode = ColumnTransformer([("num", "passthrough", nums),
                                ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])
    forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                    max_features=0.7, n_jobs=2, random_state=SEED)
    return make_pipeline(encode, forest)


def associations(frame, columns):
    rows = []
    for c in columns:
        if c in CATEGORICAL + ["country", "deposit_type"]:
            counts = pd.crosstab(frame[c], frame.is_canceled)
            chi = chi2_contingency(counts, correction=False).statistic
            rows.append((c, "V Крамера", np.sqrt(chi / counts.to_numpy().sum())))
        else:
            rows.append((c, "Спирмен", frame[c].corr(frame.is_canceled, method="spearman")))
    return pd.DataFrame(rows, columns=["признак", "мера", "связь"]).set_index("признак")


def forest_importance(model):
    encoder, forest = model.steps[0][1], model.steps[1][1]
    nums, cats = encoder.transformers_[0][2], encoder.transformers_[1][2]
    owners = list(nums)
    for col, categories in zip(cats, encoder.named_transformers_["cat"].categories_):
        owners.extend([col] * len(categories))
    return pd.Series(forest.feature_importances_, index=owners).groupby(level=0).sum()
