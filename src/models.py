"""Подбор моделей и оценка на групповой перекрестной проверке."""
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterSampler,
    RandomizedSearchCV,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .feature_analysis import CATEGORICAL, NUMERIC, SEED

SCORING = {
    "roc_auc": "roc_auc",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
}


def pipeline(model):
    """Обучать преобразования заново внутри каждого фолда."""
    pre = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def tune_models(X, y, folds):
    """Сравнить веса на одних и тех же конфигурациях каждой модели."""
    settings = {"cv": folds, "scoring": SCORING, "refit": "roc_auc", "error_score": "raise"}
    linear = GridSearchCV(
        pipeline(LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED)),
        {"model__C": [0.1, 1, 10], "model__l1_ratio": [1.0, 0.0],
         "model__class_weight": [None, "balanced"]}, **settings,
    )
    space = {"model__n_estimators": [80, 140, 200], "model__max_depth": [3, 5, 7],
             "model__learning_rate": [0.04, 0.08, 0.15], "model__subsample": [0.75, 1.0]}
    candidates = ParameterSampler(space, n_iter=8, random_state=SEED)
    ratio = (y == 0).sum() / (y == 1).sum()
    paired = [dict({k: [v] for k, v in params.items()}, model__scale_pos_weight=[1.0, ratio])
              for params in candidates]
    boost = RandomizedSearchCV(
        pipeline(XGBClassifier(tree_method="hist", n_jobs=2, random_state=SEED,
                               eval_metric="logloss")),
        paired, n_iter=2 * len(paired), random_state=SEED, **settings,
    )
    return {name: search.fit(X, y) for name, search in
            [("LogisticRegression", linear), ("XGBoost", boost)]}


def compare(X, y, folds, searches):
    """Средние значения по фолдам и разброс основной метрики."""
    dummy = pipeline(DummyClassifier(strategy="prior"))
    scores = cross_validate(dummy, X, y, cv=folds, scoring=SCORING, error_score="raise")
    rows = {"DummyClassifier": {m: scores["test_" + m].mean() for m in SCORING}}
    rows["DummyClassifier"]["roc_auc_sd"] = scores["test_roc_auc"].std()
    for name, search in searches.items():
        i = search.best_index_
        rows[name] = {m: search.cv_results_["mean_test_" + m][i] for m in SCORING}
        rows[name]["roc_auc_sd"] = search.cv_results_["std_test_roc_auc"][i]
    return pd.DataFrame.from_dict(rows, orient="index")


def save_models(X, y, searches, directory):
    """Замерить одно обучение и медиану пяти пакетных прогнозов с предобработкой."""
    directory.mkdir(exist_ok=True, parents=True)
    models = {"DummyClassifier": pipeline(DummyClassifier(strategy="prior"))}
    models.update({k: clone(v.best_estimator_) for k, v in searches.items()})
    rows = []
    for name, model in models.items():
        start = perf_counter()
        model.fit(X, y)
        fit_seconds = perf_counter() - start
        durations = []
        for _ in range(5):
            start = perf_counter()
            model.predict_proba(X)
            durations.append(perf_counter() - start)
        path = directory / (name + ".joblib")
        joblib.dump(model, path, compress=3)
        rows.append((name, fit_seconds, np.median(durations), path.stat().st_size / 1024))
    return pd.DataFrame(rows, columns=["модель", "обучение с", "прогноз с", "размер КиБ"])
