"""Train-only Ridge residualization of embeddings for SurveyRegressionService."""
from copy import copy
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

if __package__:
    from .SurveyRegressionService import SurveyRegressionService
else:
    from SurveyRegressionService import SurveyRegressionService


def _spec(variables):
    if isinstance(variables[0], (str, set, frozenset)):
        raise ValueError("Укажите признаки списком в фиксированном порядке.")
    cols, target = list(variables[0]), variables[1]
    if not isinstance(target, str):
        if len(target) != 1:
            raise ValueError("Нужна ровно одна цель.")
        target = target[0]
    if not cols or len(cols) != len(set(cols)):
        raise ValueError("Пустой или повторяющийся список признаков.")
    if any(c == "X3" or c.startswith("X_dist_") for c in cols):
        raise ValueError("Для этого эксперимента уберите Survey (X3) и X_dist_*.")
    return cols, target


def _base_spec(variables):
    cols, target = _spec(variables)
    if any(c.startswith("X_emb_") for c in cols) or not set(cols) - {"X7"}:
        raise ValueError("Ожидается база без LLM с лагами и/или Hard Data.")
    return cols, target


@dataclass
class _Fitted:
    model: object
    fill: np.ndarray
    scaler: StandardScaler
    ridge: Ridge

    def __getattr__(self, name):
        # В том числе rsquared_adj для старого in-sample интерфейса.
        return getattr(object.__getattribute__(self, "model"), name)


class _RidgeLearner:
    """Независимый fit для каждой переданной родительским сервисом выборки."""

    def __init__(self, learner, cols, controls, alpha):
        self.learner = learner
        self.isDummy = getattr(learner, "isDummy", False)
        self.h = [cols.index(c) for c in controls]
        self.e = [j for j, c in enumerate(cols) if c.startswith("X_emb_")]
        self.alpha = alpha

    @staticmethod
    def _filled(z, fill):
        return np.where(np.isnan(z), fill, z)

    def _transform(self, x, z, ridge):
        changed = x.copy()
        changed[:, self.e] -= ridge.predict(z).reshape(len(x), len(self.e))
        return changed

    def train(self, x, y):
        # Только X_train. Отсутствующие H заменяем средним train только в Ridge.
        # Если весь столбец отсутствует, он после центрирования равен нулю.
        h = x[:, self.h]
        count = np.sum(~np.isnan(h), axis=0)
        fill = np.nansum(h, axis=0) / np.maximum(count, 1)
        scaler = StandardScaler()
        z = scaler.fit_transform(self._filled(h, fill))
        # Один solve для всех правых частей, без штрафа на константу.
        ridge = Ridge(alpha=self.alpha, fit_intercept=True, solver="cholesky")
        ridge.fit(z, x[:, self.e])
        model = self.learner.train(self._transform(x, z, ridge), y)
        return _Fitted(model, fill, scaler, ridge)

    def test(self, fitted, x):
        z = fitted.scaler.transform(self._filled(x[:, self.h], fitted.fill))
        return self.learner.test(fitted.model, self._transform(x, z, fitted.ridge))


class RidgeEmbeddingRegressionService(SurveyRegressionService):
    """Очищает X_emb_* от всех базовых признаков, кроме X7, отдельно на каждом train.

    При projection_columns=None используются все лаги и Hard Data.
    Передайте projection_columns=["X01", "X02"] для контрольного прогона.
    Базовый learner работает с теми же данными, что в SurveyRegressionService.
    """

    def __init__(self, *args, baseModelVariables=None, ridge_alpha=10.0,
                 projection_columns=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ridge_alpha = float(ridge_alpha)
        if not np.isfinite(self.ridge_alpha) or self.ridge_alpha <= 0:
            raise ValueError("ridge_alpha должна быть конечной и > 0.")
        if isinstance(projection_columns, (str, set, frozenset)):
            raise ValueError("projection_columns — список имён в фиксированном порядке.")
        self.projection_columns = None if projection_columns is None else list(projection_columns)
        self.base_spec = None if baseModelVariables is None else _base_spec(baseModelVariables)
        self.last_projection_columns = None
        self._pending = None

    def _base(self, variables):
        spec = _base_spec(variables)
        if self.base_spec is not None and spec != self.base_spec:
            raise ValueError("Состав, порядок или цель базы отличаются от baseModelVariables.")
        return spec

    def _full(self, variables, base=None):
        cols, target = _spec(variables)
        base = self.base_spec if base is None else base
        emb = [c for c in cols if c.startswith("X_emb_")]
        if not emb or any(not c[6:].isdecimal() for c in emb):
            raise ValueError("Необходимы координаты X_emb_0, X_emb_1, ...")
        raw = [c for c in cols if not c.startswith("X_emb_")]
        if not raw and base is not None:
            # Совместимость с вариантом targetModelVariables = (только embeddings, Y).
            raw = list(base[0])
            pos = raw.index("X7") if "X7" in raw else len(raw)
            cols = raw[:pos] + emb + raw[pos:]
        if base is not None and (set(raw) != set(base[0]) or target != base[1]):
            raise ValueError("База и полная спецификация должны отличаться только X_emb_*.")
        controls = [c for c in raw if c != "X7"]
        if self.projection_columns is not None:
            requested = self.projection_columns
            if len(set(requested)) != len(requested) or not set(requested) <= set(controls):
                raise ValueError("Для Ridge нужны уникальные базовые колонки без X7 и LLM.")
            controls = list(requested)
        if not controls:
            raise ValueError("Нет лагов/Hard Data для Ridge. Проверьте baseModelVariables.")
        if getattr(self.learner, "isDummy", False) and cols[-1] != "X7":
            raise ValueError("При learner.isDummy=True X7 должен стоять последним.")
        self.last_projection_columns = list(controls)
        return (cols, target), _RidgeLearner(self.learner, cols, controls, self.ridge_alpha)

    def _data(self, survey, vars, nMonth):
        data = super()._data(survey, vars, nMonth)
        df, x, y, _ = data
        cols = list(vars[0])
        emb = [j for j,c in enumerate(cols) if c.startswith("X_emb_")]
        if emb and not np.isfinite(x[:, emb]).all():
            raise ValueError("В эмбеддингах есть NaN/inf. Проверьте исходные данные.")
        if getattr(self, "_matching", False):
            fields = ["D", "survey_date", "target_month", "target_available_date", "YT"]
            fields += sorted(c for c in cols if not c.startswith("X_emb_"))
            self._snapshot = (df[fields].copy(), y.copy(), vars[1])
            if self._expected is not None:
                frame, actual, target = self._expected
                if (not frame.equals(self._snapshot[0]) or target != vars[1]
                        or not np.array_equal(actual, y)):
                    raise ValueError("Для базы и модели различаются даты, цель или базовые данные.")
        return data

    def _save_dataset(self, df, x, y, variables, nMonth, base, mode, audit=None):
        if self.dataset_dir is not None and not base:
            mode = f"ridge{self.ridge_alpha:g}_{mode}"
            if audit is not None:
                audit = audit.copy()
                audit["ridge_alpha"] = self.ridge_alpha
                audit["ridge_controls"] = ", ".join(self.last_projection_columns)
        super()._save_dataset(df, x, y, variables, nMonth, base, mode, audit)

    def _call(self, method, survey, variables, base, nMonth, cutoff, **kw):
        # Локальная копия: не изменяем self.learner или объект базы даже при ошибке.
        pending, self._pending = self._pending, None
        if base:
            spec, learner = self._base(variables), self.learner
        else:
            spec, learner = self._full(variables)
        runner = copy(self)
        runner.learner = learner
        runner._matching = True
        key = (id(survey), nMonth, method.__name__, cutoff, kw.get("train_share"))
        runner._expected = pending[1] if base and pending and pending[0] == key else None
        try:
            out = method(runner, survey, spec, useBaseLearner=base, nMonth=nMonth, **kw)
        finally:
            self.last_oos_audit = runner.last_oos_audit
            self.last_dataset_path = runner.last_dataset_path
        if not base:
            self._pending = (key, runner._snapshot)
        return out

    def fit_oos(self, survey, vars, useBaseLearner=False, cutoff_date=None, nMonth=1):
        return self._call(SurveyRegressionService.fit_oos, survey, vars, useBaseLearner,
                          nMonth, cutoff_date, cutoff_date=cutoff_date)

    def fit_oos_fixedsplit(self, survey, vars, train_share=0.8, nMonth=1, *,
                           useBaseLearner=False, cutoff_date=None):
        return self._call(SurveyRegressionService.fit_oos_fixedsplit, survey, vars,
                          useBaseLearner, nMonth, cutoff_date,
                          train_share=train_share, cutoff_date=cutoff_date)

    def fit(self, survey, vars, nMonth=1, *, useBaseLearner=False):
        return self._call(SurveyRegressionService.fit, survey, vars, useBaseLearner,
                          nMonth, None)

    def fit_pair_oos(self, survey, targetModelVariables, baseModelVariables,
                     nMonth=1, cutoff_date=None):
        self._pending = None
        base = self._base(baseModelVariables)
        full, learner = self._full(targetModelVariables, base)
        runner = copy(self)
        runner.learner = learner
        try:
            return SurveyRegressionService.fit_pair_oos(
                runner, survey, full, base, nMonth=nMonth, cutoff_date=cutoff_date)
        finally:
            self.last_oos_audit = runner.last_oos_audit
            self.last_dataset_path = runner.last_dataset_path

    def diagnose_oos(self, survey, vars, nMonth=1, cutoff_date=None):
        if any(c.startswith("X_emb_") for c in vars[0]):
            vars, _ = self._full(vars)
        return super().diagnose_oos(survey, vars, nMonth, cutoff_date)

