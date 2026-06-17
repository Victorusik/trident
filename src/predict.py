"""
Загрузка модели и выполнение предсказания.

Модель: LinearRegression (USA Housing)
Файлы: baseline_model.pkl, model_features.pkl
"""

import pickle
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import load_config

logger = logging.getLogger(__name__)


class Predictor:
    """
    Загрузчик и обёртка для модели регрессии.

    Пример использования:
        predictor = Predictor()
        predictor.load()
        price = predictor.predict({"sqft_living": 2000, ...})
    """

    def __init__(self, config_path: str = "config.yaml"):
        config = load_config(config_path)
        self.model_path = Path(config["paths"]["model"])
        self.features_path = Path(config["paths"]["features"])
        self._model = None
        self._features: list[str] = []

    def load(self) -> None:
        """Загружает модель и список признаков из pickle-файлов."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {self.model_path}")
        if not self.features_path.exists():
            raise FileNotFoundError(
                f"Файл признаков не найден: {self.features_path}"
            )

        with open(self.model_path, "rb") as f:
            self._model = pickle.load(f)
        with open(self.features_path, "rb") as f:
            self._features = pickle.load(f)

        logger.info(
            "Модель загружена: %s (%d признаков)",
            self.model_path.name,
            len(self._features),
        )

    @property
    def is_loaded(self) -> bool:
        """Проверяет, загружена ли модель."""
        return self._model is not None

    @property
    def features(self) -> list[str]:
        """Возвращает список признаков модели."""
        return list(self._features)

    def predict(self, data: dict[str, float]) -> float:
        """
        Выполняет предсказание для одного объекта.

        Параметры
        ----------
        data : dict
            Словарь вида {'feature_name': value, ...}.
            Должен содержать все признаки, на которых обучалась модель.

        Возвращает
        ----------
        float
            Предсказанная цена.
        """
        if self._model is None:
            raise RuntimeError(
                "Модель не загружена. Вызовите load() перед predict()."
            )

        missing = set(self._features) - set(data.keys())
        if missing:
            raise ValueError(f"Отсутствуют признаки: {missing}")

        X = pd.DataFrame([data], columns=self._features)
        pred = self._model.predict(X)
        return float(pred[0])

    def predict_batch(self, records: list[dict[str, float]]) -> list[float]:
        """
        Выполняет предсказание для нескольких объектов.

        Параметры
        ----------
        records : list[dict]
            Список словарей с признаками.

        Возвращает
        ----------
        list[float]
            Список предсказанных цен.
        """
        if self._model is None:
            raise RuntimeError(
                "Модель не загружена. Вызовите load() перед predict()."
            )

        X = pd.DataFrame(records, columns=self._features)
        preds = self._model.predict(X)
        return [float(p) for p in preds]


# Глобальный экземпляр для использования в API
predictor = Predictor()