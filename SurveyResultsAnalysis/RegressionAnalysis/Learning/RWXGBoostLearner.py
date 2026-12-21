"""ИО: прямой прогноз на заданный горизонт с опорой на последнее известное ИО."""
import numpy as np

from SurveyResultsAnalysis.RegressionAnalysis.Learning.XGBoostLearner import XGBoostLearner


class RWXGBoostLearner(XGBoostLearner):
    """X01 + weight * XGBoost(X). Использовать с IE, isDelta=False.

    feature_names — фактический порядок столбцов конкретной матрицы X.
    weight=0 даёт обычный Random Walk без обучения.
    embeddings_only=True оставляет бустингу только X_emb_*;
    X01 тогда используется исключительно как исходный уровень прогноза.
    """

    def __init__(self, isDummy=False, *, feature_names, weight=1.0, embeddings_only=False):
        super().__init__(isDummy)
        names = tuple(feature_names)
        if "X01" not in names or len(names) != len(set(names)):
            raise ValueError("Нужны уникальные имена признаков, включая X01.")
        if ("X7" in names) != bool(isDummy) or (isDummy and names[-1] != "X7"):
            raise ValueError("X7 должен быть последним и только при isDummy=True.")
        if not 0 <= weight <= 1:
            raise ValueError("weight должен быть от 0 до 1.")
        self.weight = float(weight)
        self.width = len(names)
        self.lag = names.index("X01")
        self.keep = None
        if embeddings_only:
            self.keep = [i for i, name in enumerate(names) if name.startswith("X_emb_")]
            if not self.keep:
                raise ValueError("Для embeddings_only нужны признаки X_emb_*.")

    def _parts(self, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.width:
            raise ValueError("Размер матрицы не соответствует feature_names.")
        lag = x[:, self.lag].astype(np.float64, copy=True)
        if not np.isfinite(lag).all():
            raise ValueError("X01 содержит NaN или inf.")
        return lag, x if self.keep is None else x[:, self.keep]

    def train(self, x_train, y_train):
        lag, features = self._parts(x_train)
        y = np.asarray(y_train, dtype=float)
        if y.shape == (len(lag), 1):
            y = y[:, 0]
        if y.shape != lag.shape or not y.size or not np.isfinite(y).all():
            raise ValueError("Нужен один конечный уровень ИО на строку train.")
        if self.weight == 0:
            return None
        return super().train(features, y - lag)

    def test(self, model, x_test):
        lag, features = self._parts(x_test)
        if self.weight == 0:
            return lag
        delta = np.asarray(super().test(model, features), dtype=float).reshape(-1)
        if delta.shape != lag.shape or not np.isfinite(delta).all():
            raise ValueError("Неверный размер или неконечное значение поправки.")
        return lag + self.weight * delta
