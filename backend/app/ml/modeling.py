from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass(frozen=True)
class TrainedModel:
    pipeline: Pipeline
    feature_columns: list[str]
    target_columns: list[str]


def build_model_pipeline(feature_columns: list[str]) -> Pipeline:
    numeric_features = feature_columns
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ],
        remainder="drop",
    )

    base = HistGradientBoostingRegressor(
        max_depth=6,
        learning_rate=0.08,
        max_iter=500,
        random_state=42,
    )
    reg = MultiOutputRegressor(base)

    return Pipeline(
        steps=[
            ("pre", pre),
            ("reg", reg),
        ]
    )


def fit_multioutput_model(X: pd.DataFrame, Y: pd.DataFrame) -> TrainedModel:
    feature_columns = list(X.columns)
    target_columns = list(Y.columns)
    pipe = build_model_pipeline(feature_columns)
    pipe.fit(X, Y)
    return TrainedModel(pipeline=pipe, feature_columns=feature_columns, target_columns=target_columns)


def predict_one(model: TrainedModel, features_row: pd.DataFrame) -> dict[str, float]:
    """
    features_row: 1-row dataframe with at least model.feature_columns.
    """
    X = features_row[model.feature_columns]
    pred = model.pipeline.predict(X)
    pred = np.array(pred).reshape(-1)  # shape (n_targets,)
    out: dict[str, float] = {}
    for col, val in zip(model.target_columns, pred):
        out[col] = float(val)
    return out


def save_model(path: str, model: TrainedModel) -> None:
    dump(
        {
            "pipeline": model.pipeline,
            "feature_columns": model.feature_columns,
            "target_columns": model.target_columns,
        },
        path,
    )


def load_model(path: str) -> TrainedModel:
    obj = load(path)
    return TrainedModel(
        pipeline=obj["pipeline"],
        feature_columns=list(obj["feature_columns"]),
        target_columns=list(obj["target_columns"]),
    )











