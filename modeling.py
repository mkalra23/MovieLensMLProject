from typing import Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from movielens_dataset import MovieLensDataset


def train_test_split_basic(dataset: MovieLensDataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = dataset.get_base_model_frame()

    X = df[["user_id", "movie_id"]]
    y = df["liked"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def make_preprocessor() -> ColumnTransformer:
    categorical_features = ["user_id", "movie_id"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    return preprocessor


def build_logreg_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    logreg = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", logreg),
        ]
    )
    return model


def build_rf_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", rf),
        ]
    )
    return model


def evaluate_model(name: str, model: Pipeline, X_test, y_test) -> None:
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print()
    print(f"{name} performance on test set")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 score : {f1:.4f}")
    print("Confusion matrix [ [TN FP] [FN TP] ]")
    print(cm)


def run_simple_models(dataset: MovieLensDataset) -> None:
    print()
    print("Preparing data for modeling...")

    X_train, X_test, y_train, y_test = train_test_split_basic(dataset)

    preprocessor = make_preprocessor()

    # Logistic Regression
    logreg_model = build_logreg_pipeline(preprocessor)
    print()
    print("Training Logistic Regression...")
    logreg_model.fit(X_train, y_train)
    evaluate_model("Logistic Regression", logreg_model, X_test, y_test)

    # Random Forest
    rf_model = build_rf_pipeline(preprocessor)
    print()
    print("Training Random Forest...")
    rf_model.fit(X_train, y_train)
    evaluate_model("Random Forest", rf_model, X_test, y_test)