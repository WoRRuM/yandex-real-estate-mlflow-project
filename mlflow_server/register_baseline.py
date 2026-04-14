from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPRINT1_ROOT = PROJECT_ROOT / "mle-project-sprint-1-v001-main"
DEFAULT_MODEL_PATH = SPRINT1_ROOT / "part2_dvc" / "models" / "fitted_model.pkl"
DEFAULT_DATA_CANDIDATES = [
    SPRINT1_ROOT / "part2_dvc" / "data" / "real_estate_data.csv",
    SPRINT1_ROOT / "part2_dvc" / "data" / "real_estate_sample.csv",
]
DEFAULT_METRICS_PATH = SPRINT1_ROOT / "part2_dvc" / "cv_results" / "cv_results.json"
DEFAULT_PARAMS_PATH = SPRINT1_ROOT / "part2_dvc" / "params.yaml"
DEFAULT_BOOL_COLUMNS = {"is_apartment", "studio", "has_elevator"}


def _existing_path(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _build_db_uri(prefix: str) -> str | None:
    host = os.getenv(f"{prefix}_HOST")
    port = os.getenv(f"{prefix}_PORT")
    name = os.getenv(f"{prefix}_NAME")
    user = os.getenv(f"{prefix}_USER")
    password = os.getenv(f"{prefix}_PASSWORD")

    if not all([host, port, name, user, password]):
        return None

    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"


def _normalize_boolean_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    bool_like = {
        True: 1,
        False: 0,
        "True": 1,
        "False": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
    }

    for column in result.columns:
        if result[column].dtype == bool:
            result[column] = result[column].astype(int)
            continue

        non_null = result[column].dropna()
        if column in DEFAULT_BOOL_COLUMNS and not non_null.empty:
            allowed_values = set(bool_like.keys())
            if set(non_null.unique()).issubset(allowed_values):
                result[column] = result[column].map(bool_like).astype("Int64")

    return result


def _load_dataset() -> pd.DataFrame:
    csv_path_env = os.getenv("BASELINE_DATA_PATH")
    if csv_path_env:
        csv_path = Path(csv_path_env)
        if not csv_path.exists():
            raise FileNotFoundError(f"BASELINE_DATA_PATH does not exist: {csv_path}")
        df = pd.read_csv(csv_path)
        return _normalize_boolean_columns(df)

    db_uri = _build_db_uri("DATA_DB") or _build_db_uri("DB_DESTINATION")
    if db_uri:
        table = os.getenv("DATA_SOURCE_TABLE", "clean_real_estate")
        schema = os.getenv("DATA_SOURCE_SCHEMA")
        sslmode = os.getenv("DATA_DB_SSLMODE", os.getenv("DB_SSLMODE", "require"))
        query = f"SELECT * FROM {schema}.{table}" if schema else f"SELECT * FROM {table}"
        engine = create_engine(db_uri, connect_args={"sslmode": sslmode})
        try:
            df = pd.read_sql(query, engine)
        finally:
            engine.dispose()
        return _normalize_boolean_columns(df)

    fallback_path = _existing_path(DEFAULT_DATA_CANDIDATES)
    if fallback_path is None:
        raise FileNotFoundError(
            "Training data was not found. Set BASELINE_DATA_PATH or configure DATA_DB_/DB_DESTINATION_ variables."
        )

    df = pd.read_csv(fallback_path)
    return _normalize_boolean_columns(df)


def _load_yaml_params() -> dict[str, Any]:
    params_path = Path(os.getenv("BASELINE_PARAMS_PATH", DEFAULT_PARAMS_PATH))
    if not params_path.exists():
        return {
            "target_col": "price",
            "test_size": 0.2,
            "random_state": 42,
        }

    with params_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _load_cv_metrics() -> dict[str, float]:
    metrics_path = Path(os.getenv("BASELINE_METRICS_PATH", DEFAULT_METRICS_PATH))
    if not metrics_path.exists():
        return {}

    with metrics_path.open("r", encoding="utf-8") as file:
        raw_metrics = json.load(file)

    metrics: dict[str, float] = {}
    for key, value in raw_metrics.items():
        if isinstance(value, (int, float)):
            metrics[f"cv_{key}"] = float(value)
    return metrics


def _extract_model_params(model: Any) -> dict[str, Any]:
    params: dict[str, Any] = {}

    if hasattr(model, "steps"):
        params["pipeline_steps"] = ",".join(step_name for step_name, _ in model.steps)

    model_step = getattr(model, "named_steps", {}).get("model")
    if model_step is not None and hasattr(model_step, "get_params"):
        for key, value in model_step.get_params(deep=False).items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                params[f"model__{key}"] = value

    return params

def _force_single_thread(model: Any) -> Any:
    if hasattr(model, "get_params"):
        params = model.get_params(deep=False)
        if "n_jobs" in params:
            model.set_params(n_jobs=1)

    model_step = getattr(model, "named_steps", {}).get("model")
    if model_step is not None and hasattr(model_step, "get_params"):
        step_params = model_step.get_params(deep=False)
        if "n_jobs" in step_params:
            model_step.set_params(n_jobs=1)

    return model

def _build_baseline_pipeline(params: dict[str, Any]) -> Pipeline:
    model_params = params.get("model_params", {})
    default_model_params = {
        "n_estimators": 100,
        "max_depth": 10,
        "random_state": 42,
        "n_jobs": 1,
    }
    default_model_params.update(model_params)

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(**default_model_params)),
        ]
    )


def _load_or_retrain_baseline_model(
    model_path: Path,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, Any],
) -> tuple[Pipeline, str, float]:
    if model_path.exists():
        loaded_object = joblib.load(model_path)
        if hasattr(loaded_object, "predict"):
            return loaded_object, "loaded_artifact", float(_load_cv_metrics().get("cv_fit_time", 0.0))

        print(
            f"WARNING: {model_path} exists, but does not look like a trained model. "
            "Baseline will be retrained from sprint-1 parameters."
        )
    else:
        print(
            f"WARNING: baseline model file not found at {model_path}. "
            "Baseline will be retrained from sprint-1 parameters."
        )

    baseline_model = _build_baseline_pipeline(params)
    training_start = perf_counter()
    baseline_model.fit(X_train, y_train)
    training_time_seconds = perf_counter() - training_start
    return baseline_model, "retrained_from_params", float(training_time_seconds)


def register_baseline_model() -> str:
    load_dotenv(PROJECT_ROOT / ".env")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "real_estate_model_improvement")
    model_name = os.getenv("MLFLOW_MODEL_NAME", "real-estate-price-model")
    run_name = os.getenv("BASELINE_RUN_NAME", "stage_1_baseline_registration")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    model_path = Path(os.getenv("BASELINE_MODEL_PATH", DEFAULT_MODEL_PATH))
    dataset = _load_dataset()
    params = _load_yaml_params()
    target_col = params.get("target_col", "price")
    test_size = float(params.get("test_size", 0.2))
    random_state = int(params.get("random_state", 42))

    if target_col not in dataset.columns:
        raise ValueError(f"Target column '{target_col}' is missing in the training dataset.")

    X = dataset.drop(columns=[target_col]).copy()
    y = dataset[target_col].copy()

    index_col = params.get("index_col", "id")
    columns_to_drop = [column for column in [index_col] if column and column in X.columns]
    if columns_to_drop:
        X = X.drop(columns=columns_to_drop)

    X = _normalize_boolean_columns(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    baseline_model, baseline_source, training_time_seconds = _load_or_retrain_baseline_model(
        model_path=model_path,
        X_train=X_train,
        y_train=y_train,
        params=params,
    )

    baseline_model = _force_single_thread(baseline_model)

    prediction_start = perf_counter()
    y_pred = baseline_model.predict(X_test)
    prediction_time_seconds = perf_counter() - prediction_start
    holdout_metrics = {
        "test_r2": float(r2_score(y_test, y_pred)),
        "test_mae": float(mean_absolute_error(y_test, y_pred)),
        "test_rmse": float(mean_squared_error(y_test, y_pred, squared=False)),
        "prediction_time_seconds": float(prediction_time_seconds),
        "training_time_seconds": float(training_time_seconds),
    }
    cv_metrics = _load_cv_metrics()
    signature = infer_signature(X_test.head(50), y_pred[:50])

    pip_requirements = PROJECT_ROOT / "requirements.txt"
    if not pip_requirements.exists():
        raise FileNotFoundError(f"requirements.txt not found: {pip_requirements}")
    model_kwargs: dict[str, Any] = {
        "sk_model": baseline_model,
        "artifact_path": "model",
        "registered_model_name": model_name,
        "signature": signature,
        "input_example": X_test.head(2),
        "await_registration_for": 0,
        "pip_requirements": str(pip_requirements),
    }

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "project": "yandex_real_estate",
                "stage": "baseline",
                "source": baseline_source,
                "model_family": "RandomForestRegressor",
            }
        )
        mlflow.log_params(
            {
                "target_col": target_col,
                "test_size": test_size,
                "random_state": random_state,
                "baseline_model_path": str(model_path),
            }
        )
        extracted_params = _extract_model_params(baseline_model)
        if extracted_params:
            mlflow.log_params(extracted_params)

        mlflow.log_metrics(holdout_metrics)
        if cv_metrics:
            mlflow.log_metrics(cv_metrics)

        artifacts_to_log = [
            model_path,
            Path(os.getenv("BASELINE_PARAMS_PATH", DEFAULT_PARAMS_PATH)),
            Path(os.getenv("BASELINE_METRICS_PATH", DEFAULT_METRICS_PATH)),
            PROJECT_ROOT / "mlflow_server" / "start_mlflow.sh",
        ]
        artifacts_to_log.append(pip_requirements)

        for artifact_path in artifacts_to_log:
            if artifact_path.exists():
                mlflow.log_artifact(str(artifact_path), artifact_path="supporting_files")

        dataset_profile = {
            "rows": int(dataset.shape[0]),
            "columns": int(dataset.shape[1]),
            "feature_columns": X.columns.tolist(),
            "target_column": target_col,
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "dataset_profile.json"
            profile_path.write_text(
                json.dumps(dataset_profile, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(profile_path), artifact_path="supporting_files")

        mlflow.sklearn.log_model(**model_kwargs)
        print(f"MLflow run_id: {run.info.run_id}")
        return run.info.run_id


if __name__ == "__main__":
    register_baseline_model()
