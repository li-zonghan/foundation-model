"""The models compared in the paper. Each one is fitted to a training sample and predicts the test participants.

    statistical models              OLS / logistic regression, LASSO / L1-penalized logistic regression
    conventional machine learning   random forest (RF), XGBoost, LightGBM, each tuned within the training sample
    tabular foundation models       TabPFN, TabDPT, TabFM, with their default settings

`predict` returns the predicted values for a continuous outcome and the predicted probabilities of category 1 for a
binary outcome. It raises FitError when a model cannot be fitted to the sample; no other model is substituted.
"""
from __future__ import annotations

import os
import random
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LogisticRegression, LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, log_loss, make_scorer, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STATISTICAL = ("OLS / Logistic", "LASSO / L1")
TREES = ("RF", "XGBoost", "LightGBM")
TABULAR = ("TabPFN", "TabDPT", "TabFM")
MODELS = (*STATISTICAL, *TREES, *TABULAR)
SEED = 42
CANDIDATES = 24  # hyperparameter settings tried per tree model and sample


class FitError(RuntimeError):
    """The model could not be fitted to this sample."""


# ----------------------------------------------------------------------------------------------------------------
# Predictors
# ----------------------------------------------------------------------------------------------------------------

def clean(predictors: pd.DataFrame, continuous: list[str], categorical: list[str]) -> pd.DataFrame:
    """Continuous predictors as numbers, categorical predictors as text; empty text is missing."""
    table = predictors[[*continuous, *categorical]].copy()
    for column in continuous:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    for column in categorical:
        table[column] = table[column].map(
            lambda value: np.nan if value is None or pd.isna(value) or not str(value).strip() else str(value).strip())
    return table


def encode(train: pd.DataFrame, test: pd.DataFrame, continuous: list[str], categorical: list[str],
           drop: tuple[str, ...], standardize: bool) -> tuple[np.ndarray, np.ndarray]:
    """Number matrices for the models. Everything is estimated in the training sample and applied to the test set.

    Missing continuous values become the training median, missing categories are a category of their own, and
    categorical predictors are dummy coded. The statistical models also get standardized continuous predictors.
    """
    steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if standardize:
        steps.append(("scale", StandardScaler()))
    encoder = ColumnTransformer([
        ("continuous", Pipeline(steps), continuous),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False, dtype=float)),
        ]), categorical),
    ], sparse_threshold=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # categories that occur only in the test set
        x_train = np.asarray(encoder.fit_transform(train), dtype=float)
        x_test = np.asarray(encoder.transform(test), dtype=float)
    keep = [name not in drop for name in encoder.get_feature_names_out()]
    return x_train[:, keep], x_test[:, keep]


# ----------------------------------------------------------------------------------------------------------------
# Statistical models
# ----------------------------------------------------------------------------------------------------------------

def fit_regression(x: np.ndarray, y: np.ndarray, x_test: np.ndarray, binary: bool) -> np.ndarray:
    """OLS or logistic regression without a penalty."""
    x, x_test = (np.column_stack([np.ones(len(values)), values]) for values in (x, x_test))
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise FitError("rank-deficient design matrix")
    if not binary:
        return x_test @ np.linalg.lstsq(x, y, rcond=None)[0]
    model = LogisticRegression(penalty=None, fit_intercept=False, max_iter=10_000, tol=1e-8, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(x, y)
        except ConvergenceWarning as error:
            raise FitError("logistic regression did not converge") from error
        if np.all((2 * y - 1) * (x @ model.coef_[0]) > 1e-7):
            raise FitError("the two categories are completely separated")
        return model.predict_proba(x_test)[:, 1]


def fit_lasso(x: np.ndarray, y: np.ndarray, x_test: np.ndarray, binary: bool, jobs: int) -> np.ndarray:
    """LASSO or L1-penalized logistic regression; five-fold cross-validation picks one of 100 penalty strengths."""
    largest = max(float(np.max(np.abs(x.T @ (y - y.mean()))) / len(y)), np.finfo(float).eps)
    penalties = np.geomspace(largest, largest * 0.001, 100)
    if binary:
        model = LogisticRegressionCV(
            Cs=1 / (len(y) * penalties), cv=StratifiedKFold(5, shuffle=True, random_state=SEED), l1_ratios=(1.0,),
            penalty="elasticnet", solver="saga",
            scoring=make_scorer(log_loss, response_method="predict_proba", greater_is_better=False),
            max_iter=10_000, tol=1e-5, random_state=SEED, n_jobs=jobs)
    else:
        model = LassoCV(alphas=penalties, cv=KFold(5, shuffle=True, random_state=SEED), max_iter=100_000, tol=1e-6,
                        n_jobs=jobs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(x, y)
        except ConvergenceWarning as error:
            raise FitError("the penalized regression did not converge") from error
        return model.predict_proba(x_test)[:, 1] if binary else model.predict(x_test)


# ----------------------------------------------------------------------------------------------------------------
# Conventional machine learning
# ----------------------------------------------------------------------------------------------------------------

SETTINGS: dict[str, dict[str, list[Any]]] = {
    "RF": {
        "max_features": ["sqrt", 0.5, 1.0],
        "max_depth": [None, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
    },
    "XGBoost": {
        "max_depth": [2, 3, 5, 7],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "min_child_weight": [1, 3, 5, 10],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0.1, 1.0, 5.0, 10.0],
        "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    },
    "LightGBM": {
        "num_leaves": [3, 7, 15, 31],
        "max_depth": [2, 3, 5, 7],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "min_child_samples": [5, 10, 20, 40],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0.1, 1.0, 5.0, 10.0],
        "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    },
}


def tree_model(name: str, binary: bool, jobs: int) -> Any:
    """A tree model before tuning; tuning replaces the settings listed in SETTINGS."""
    if name == "RF":
        model = RandomForestClassifier if binary else RandomForestRegressor
        return model(n_estimators=500, random_state=SEED, n_jobs=jobs)
    if name == "XGBoost":
        import xgboost
        shared = dict(n_estimators=200, random_state=SEED, n_jobs=jobs, verbosity=0)
        if binary:
            return xgboost.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **shared)
        return xgboost.XGBRegressor(objective="reg:squarederror", **shared)
    import lightgbm
    shared = dict(n_estimators=200, subsample_freq=1, random_state=SEED, n_jobs=jobs, verbosity=-1)
    if binary:
        return lightgbm.LGBMClassifier(objective="binary", **shared)
    return lightgbm.LGBMRegressor(objective="regression", **shared)


def fit_tree(name: str, x: np.ndarray, y: np.ndarray, x_test: np.ndarray, binary: bool, jobs: int) -> np.ndarray:
    """Tune a tree model with Optuna within the training sample, then refit it to the sample.

    Optuna tries 24 settings and keeps the one with the lowest MAE or the highest balanced accuracy in five-fold
    cross-validation. It picks new settings from the results so far and stops settings early that do worse than the
    median.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    model = tree_model(name, binary, jobs)
    folds = (StratifiedKFold if binary else KFold)(5, shuffle=True, random_state=SEED)
    splits = list(folds.split(x, y))

    def score(trial: Any) -> float:
        setting = {key: trial.suggest_categorical(key, values) for key, values in SETTINGS[name].items()}
        scores = []
        for step, (train, validation) in enumerate(splits, start=1):
            predicted = clone(model).set_params(**setting).fit(x[train], y[train]).predict(x[validation])
            scores.append(balanced_accuracy_score(y[validation], predicted) if binary
                          else -mean_absolute_error(y[validation], predicted))
            trial.report(float(np.mean(scores)), step)
            if step < len(splits) and trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2))
    study.optimize(score, n_trials=CANDIDATES)
    model.set_params(**study.best_params).fit(x, y)
    return model.predict_proba(x_test)[:, 1] if binary else model.predict(x_test)


# ----------------------------------------------------------------------------------------------------------------
# Tabular foundation models
# ----------------------------------------------------------------------------------------------------------------

def fit_tabpfn(x: np.ndarray, y: np.ndarray, x_test: np.ndarray, binary: bool) -> np.ndarray:
    """TabPFN-3 (package tabpfn 8.1.0). Set TABPFN_DEVICE to cuda, mps (the paper) or cpu."""
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    model = (TabPFNClassifier if binary else TabPFNRegressor).create_default_for_version(
        ModelVersion.V3, n_estimators=8, auto_scale_n_estimators=False, categorical_features_indices=[],
        device=os.environ.get("TABPFN_DEVICE", "cpu"), inference_precision=torch.float32,
        fit_mode="fit_preprocessors", memory_saving_mode=True, keep_cache_on_device=False, random_state=SEED,
        n_preprocessing_jobs=1, show_progress_bar=False)
    model.fit(x, y)
    return model.predict_proba(x_test)[:, 1] if binary else model.predict(x_test)


def seed_torch() -> None:
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def fit_tabdpt(x: np.ndarray, y: np.ndarray, x_test: np.ndarray, binary: bool) -> np.ndarray:
    """TabDPT 1.3 (package tabdpt 1.3.1) on a GPU. TABDPT_CHECKPOINT is the path of the downloaded model file."""
    from tabdpt import TabDPTClassifier, TabDPTRegressor
    seed_torch()
    model = (TabDPTClassifier if binary else TabDPTRegressor)(
        device="cuda", model_weight_path=os.environ["TABDPT_CHECKPOINT"], context_reduction="retrieval",
        normalizer="standard", feature_reduction="pca", compile=False, use_flash=True, verbose=False)
    model.fit(x, y)
    options = dict(n_ensembles=8, context_size=2048, batch_size=16, seed=SEED)
    if binary:
        return np.asarray(model.ensemble_predict_proba(x_test, **options))[:, 1]
    return np.asarray(model.predict(x_test, **options, output_type="mean"))


def fit_tabfm(x: np.ndarray, y: np.ndarray, x_test: np.ndarray, binary: bool) -> np.ndarray:
    """TabFM 1.0.0 (package tabfm 1.0.1) on a GPU with bfloat16. TABFM_CHECKPOINT is the downloaded model folder."""
    import torch
    from tabfm import TabFMClassifier, TabFMRegressor, tabfm_v1_0_0_pytorch
    seed_torch()
    network = tabfm_v1_0_0_pytorch.load(
        model_type="classification" if binary else "regression", checkpoint_path=os.environ["TABFM_CHECKPOINT"],
        device="cuda", dtype=torch.bfloat16, use_cache=False)
    options: dict[str, Any] = dict(
        model=network, n_estimators=8, random_state=SEED, batch_size=1, max_num_rows=None, max_num_features=500,
        norm_methods=["none", "power"], n_feature_crosses=0, n_svd_features=0, enable_nnls=False, verbose=False)
    if binary:
        options.update(binary_calibration_method=None, multiclass_calibration_method=None)
    model = (TabFMClassifier if binary else TabFMRegressor)(**options)
    model.fit(x, y)
    # The test participants are predicted in groups of 128, each with the whole training sample as context.
    groups = [x_test[start:start + 128] for start in range(0, len(x_test), 128)]
    if binary:
        positive = list(model.classes_).index(1)
        return np.concatenate([np.asarray(model.predict_proba(group))[:, positive] for group in groups])
    return np.concatenate([np.asarray(model.predict(group)).reshape(-1) for group in groups])


def predict(model: str, train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, continuous: list[str],
            categorical: list[str], drop: tuple[str, ...], binary: bool, jobs: int = 1) -> np.ndarray:
    """Fit one model to a training sample and predict the test participants."""
    x, x_test = encode(train, test, continuous, categorical, drop, standardize=model in STATISTICAL)
    if model == "OLS / Logistic":
        predicted = fit_regression(x, y, x_test, binary)
    elif model == "LASSO / L1":
        predicted = fit_lasso(x, y, x_test, binary, jobs)
    elif model in TREES:
        predicted = fit_tree(model, x, y, x_test, binary, jobs)
    else:
        predicted = {"TabPFN": fit_tabpfn, "TabDPT": fit_tabdpt, "TabFM": fit_tabfm}[model](x, y, x_test, binary)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if not np.isfinite(predicted).all():
        raise FitError("the predictions are not finite numbers")
    return predicted
