"""PCA только для X_emb_*. Для стандартного SurveyRegressionService, без Optuna.

Передавайте в сервис исходные targetModelVariables. Внутренний learner видит
[PC1, ..., PCk, остальные признаки в прежнем порядке]. Для совместимости с
ARElasticNetLearner и ARHDElasticNetLearner компоненты имеют имена X_emb_0..k-1.
Состояние каждого окна хранится в возвращаемом объекте, а не в обёртке.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner


@dataclass
class PCAModel:
    scaler: StandardScaler | None
    pca: PCA | None
    active: np.ndarray
    inner_model: object

    @property
    def explained_variance(self):
        """Доля дисперсии train, объяснённая выбранными PC. Для константы — 0."""
        if self.pca is None:
            return 0.0
        return float(self.pca.explained_variance_ratio_[self.active].sum())


class PCALearner(BaseLearner):
    """Обёртка над learner с train(x, y) и test(model, x).

    XGBoost: PCALearner(XGBoostLearner(isDummy), targetModelVariables[0], 3)
    Для learner, требующего feature_names, используйте PCALearner.for_named().
    standardize=False: только центрирование; True: также деление на train std.
    """

    @staticmethod
    def _layout(feature_names, n_components):
        names = tuple(feature_names)
        if not names or len(names) != len(set(names)):
            raise ValueError("Нужны уникальные названия исходных признаков.")
        emb = [j for j, name in enumerate(names) if name.startswith("X_emb_")]
        if not emb:
            raise ValueError("Нет X_emb_*; базовую модель создавайте без PCALearner.")
        if (not isinstance(n_components, Integral) or isinstance(n_components, bool)
                or not 1 <= n_components <= len(emb)):
            raise ValueError(f"n_components должен быть целым от 1 до {len(emb)}.")
        other = [j for j, name in enumerate(names) if not name.startswith("X_emb_")]
        out = tuple(f"X_emb_{j}" for j in range(n_components)) + tuple(names[j] for j in other)
        return names, emb, other, out

    def __init__(self, learner, feature_names, n_components=3, *, standardize=False):
        self.names, self.emb, self.other, self.output_names = self._layout(
            feature_names, n_components)
        self.n_components = int(n_components)
        self.standardize = bool(standardize)
        self.learner = learner
        self.isDummy = "X7" in self.names
        if self.isDummy and self.names[-1] != "X7":
            raise ValueError("Добавьте X7 последним до создания PCALearner.")
        if getattr(learner, "isDummy", self.isDummy) != self.isDummy:
            raise ValueError("isDummy внутренней модели не совпадает с наличием X7.")
        if hasattr(learner, "names") and tuple(learner.names) != self.output_names:
            raise ValueError("Внутренней модели нужны имена после PCA: используйте for_named().")
        # Сохранить совместимость с params в ForecastRobustness.
        for key in ("fraction", "l1_ratio", "hd_fraction", "hd_l1_ratio", "max_iter", "tol"):
            if hasattr(learner, key):
                setattr(self, key, getattr(learner, key))

    @classmethod
    def for_named(cls, learner_cls, feature_names, n_components=3, *,
                  standardize=False, **kwargs):
        """Создаёт внутренний learner с правильным числом и порядком колонок."""
        names, _, _, out = cls._layout(feature_names, n_components)
        kwargs.setdefault("isDummy", "X7" in names)
        inner = learner_cls(feature_names=list(out), **kwargs)
        return cls(inner, names, n_components, standardize=standardize)

    def _split(self, x):
        if hasattr(x, "columns") and tuple(x.columns) != self.names:
            raise ValueError("Порядок колонок отличается от feature_names.")
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.names) or not len(x):
            raise ValueError(f"Ожидается X с {len(self.names)} столбцами, получено {x.shape}.")
        emb = x[:, self.emb]
        if not np.isfinite(emb).all():
            raise ValueError("В X_emb_* есть NaN или inf.")
        # Пропуски в HD обрабатывает сам внутренний learner.
        return emb, x[:, self.other]

    def train(self, x_train, y_train):
        emb, base = self._split(x_train)
        if len(emb) <= self.n_components:
            raise ValueError(f"Для {self.n_components} PC нужно хотя бы "
                             f"{self.n_components + 1} обучающих наблюдений.")
        if len(y_train) != len(emb):
            raise ValueError("Длины X_train и y_train различаются.")
        scaler = None
        pca = None
        active = np.zeros(self.n_components, dtype=bool)
        scores = np.zeros((len(emb), self.n_components))
        # Не использовать произвольные направления SVD при нулевой дисперсии.
        if np.any(emb != emb[0]):
            if self.standardize:
                scaler = StandardScaler().fit(emb)
                emb = scaler.transform(emb)
            pca = PCA(n_components=self.n_components, svd_solver="full").fit(emb)
            s = pca.singular_values_
            active = s > np.finfo(s.dtype).eps * max(emb.shape) * s[0]
            scores = pca.transform(emb)
            scores[:, ~active] = 0.0
        fitted = self.learner.train(np.column_stack((scores, base)), y_train)
        return PCAModel(scaler, pca, active, fitted)

    def test(self, model, x_test):
        emb, base = self._split(x_test)
        if model.pca is None:
            scores = np.zeros((len(emb), self.n_components))
        else:
            if model.scaler is not None:
                emb = model.scaler.transform(emb)
            scores = model.pca.transform(emb)
            scores[:, ~model.active] = 0.0
        x = np.column_stack((scores, base))
        if self.isDummy:
            x[:, -1] = 0.0
        return self.learner.test(model.inner_model, x)
