"""
Обучение модели регрессии для прогнозирования стоимости недвижимости.

Используется датасет King County House Sales (Kaggle).
Модель: LinearRegression (scikit-learn).

Результат:
  - models/baseline_model.pkl  — сериализованная модель
  - models/model_features.pkl  — список признаков
"""

import argparse
import logging
import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils import setup_logging, load_config, load_dataset

logger = logging.getLogger(__name__)


def train(config: dict) -> None:
    """
    Полный цикл обучения модели.

    Параметры
    ----------
    config : dict
        Конфигурация из config.yaml.
    """
    # Параметры
    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]
    model_params = config["model"]["params"]
    model_path = Path(config["paths"]["model"])
    features_path = Path(config["paths"]["features"])

    # 1. Загрузка данных
    logger.info("Загрузка данных...")
    df = load_dataset(config)
    logger.info("Загружено %d записей, %d колонок", df.shape[0], df.shape[1])

    # 2. Определение признаков и целевой переменной
    target_col = [c for c in df.columns if "price" in c.lower()]
    target_col = target_col[0] if target_col else df.columns[-1]
    logger.info("Целевая переменная: %s", target_col)

    # Числовые признаки (исключаем target и id)
    feature_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    feature_cols.remove(target_col)
    if "id" in feature_cols:
        feature_cols.remove("id")
    logger.info("Признаки (%d): %s", len(feature_cols), feature_cols)

    X = df[feature_cols]
    y = df[target_col]

    # 3. Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info("Train: %s, Test: %s", X_train.shape, X_test.shape)

    # 4. Обучение
    logger.info("Обучение модели...")
    model = LinearRegression(**model_params)
    model.fit(X_train, y_train)
    logger.info("Модель обучена")

    # 5. Оценка
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(mse**0.5)
    r2 = r2_score(y_test, y_pred)

    logger.info("=" * 50)
    logger.info("МЕТРИКИ")
    logger.info("=" * 50)
    logger.info("MAE:  %,.2f", mae)
    logger.info("MSE:  %,.2f", mse)
    logger.info("RMSE: %,.2f", rmse)
    logger.info("R2:   %.4f", r2)
    logger.info("=" * 50)
    logger.info("Модель объясняет %.1f%% дисперсии", r2 * 100)

    # 6. Сохранение модели и признаков
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(features_path, "wb") as f:
        pickle.dump(feature_cols, f)

    logger.info("Модель сохранена: %s", model_path)
    logger.info("Признаки сохранены: %s", features_path)


def main() -> None:
    """Точка входа для CLI."""
    parser = argparse.ArgumentParser(description="Обучение модели регрессии")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Путь к файлу конфигурации",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config.get("logging", {}))
    train(config)


if __name__ == "__main__":
    main()