"""Train-only Ridge residualization of X_emb_* or X_dist_* for SurveyRegressionService."""
from copy import copy
from inspect import signature
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

if __package__:
    from .SurveyRegressionService import SurveyRegressionService, _one
else:
    from SurveyRegressionService import SurveyRegressionService, _one


_PREFIXES = ("X_emb_", "X_dist_")


def _vector(name):
    return name.startswith(_PREFIXES)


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
    for c in cols:
        if _vector(c):
            suffix = c.rsplit("_", 1)[1]
            if not suffix.isdecimal() or str(int(suffix)) != suffix:
                raise ValueError(f"Некорректный индекс признака: {c}")
            if c.startswith("X_dist_") and int(suffix) > 110:
                raise ValueError(f"{c}: допустимы X_dist_0..X_dist_110.")
    if len({c.split("_")[1] for c in cols if _vector(c)}) > 1:
        raise ValueError("Укажите один блок за прогон: X_emb_* либо X_dist_*.")
    return cols, target


def _base_spec(variables):
    cols, target = _spec(variables)
    if any(_vector(c) for c in cols) or not set(cols) - {"X7"}:
        raise ValueError("В базе не должно быть X_emb_* и X_dist_*; передайте лаги и/или Hard Data.")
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
        self.e = [j for j, c in enumerate(cols) if _vector(c)]
        self.alpha = alpha
        self.capture_test = self.capture_train = False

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
        transformed = self._transform(x, z, ridge)
        if self.capture_train:
            self.train_input = transformed.copy()
        model = self.learner.train(transformed, y)
        return _Fitted(model, fill, scaler, ridge)

    def test(self, fitted, x):
        z = fitted.scaler.transform(self._filled(x[:, self.h], fitted.fill))
        transformed = self._transform(x, z, fitted.ridge)
        if self.capture_test:
            self.test_input = transformed.copy()
        return self.learner.test(fitted.model, transformed)


def _capture_one(learner, x, y, train, i, dummy, last):
    # Не пишем Excel и не меняем общие объекты в процессах joblib.
    local = copy(learner)
    local.capture_test = True
    local.capture_train = i == last
    _, prediction = _one(local, x, y, train, i, dummy)
    return i, prediction, local.test_input[0], local.train_input if i == last else None


class RidgeEmbeddingRegressionService(SurveyRegressionService):
    """Очищает X_emb_* или X_dist_* от всех базовых признаков, кроме X7, отдельно на каждом train.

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
        self.last_projection_columns = self.last_vector_columns = None
        self.last_full_dataset_path = self.last_base_dataset_path = None
        self._pending = None

    def _base(self, variables):
        spec = _base_spec(variables)
        if self.base_spec is not None and spec != self.base_spec:
            raise ValueError("Состав, порядок или цель базы отличаются от baseModelVariables.")
        return spec

    def _full(self, variables, base=None):
        cols, target = _spec(variables)
        base = self.base_spec if base is None else base
        vectors = [c for c in cols if _vector(c)]
        if not vectors:
            raise ValueError("Нет X_dist_* или X_emb_* в targetModelVariables. X3 — скаляр Survey.")
        if "X3" in cols and (base is None or "X3" not in base[0]):
            raise ValueError("Уберите X3 из targetModelVariables для чистого векторного "
                             "эксперимента либо явно включите X3 в обе модели для контроля Survey.")
        raw = [c for c in cols if not _vector(c)]
        if not raw and base is not None:
            # Совместимость с вариантом targetModelVariables = (только координаты, Y).
            raw = list(base[0])
            pos = raw.index("X7") if "X7" in raw else len(raw)
            cols = raw[:pos] + vectors + raw[pos:]
        if base is not None and (set(raw) != set(base[0]) or target != base[1]):
            raise ValueError("База и полная спецификация должны отличаться только блоком X_emb_* или X_dist_*.")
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
        self.last_vector_columns = vectors
        return (cols, target), _RidgeLearner(self.learner, cols, controls, self.ridge_alpha)

    def _data(self, survey, vars, nMonth):
        data = super()._data(survey, vars, nMonth)
        df, x, y, _ = data
        cols = list(vars[0])
        emb = [j for j,c in enumerate(cols) if _vector(c)]
        if emb and not np.isfinite(x[:, emb]).all():
            raise ValueError("В X_emb_* или X_dist_* есть NaN/inf. Проверьте исходные данные.")
        if getattr(self, "_matching", False):
            fields = ["D", "survey_date", "target_month", "target_available_date", "YT"]
            fields += sorted(c for c in cols if not _vector(c))
            self._snapshot = (df[fields].copy(), y.copy(), vars[1])
            if self._expected is not None:
                frame, actual, target = self._expected
                if (not frame.equals(self._snapshot[0]) or target != vars[1]
                        or not np.array_equal(actual, y)):
                    raise ValueError("Для базы и модели различаются даты, цель или базовые данные.")
        return data

    def _save_dataset(self, df, x, y, variables, nMonth, base, mode, audit=None):
        if self.dataset_dir is None:
            return
        if base:
            super()._save_dataset(df, x, y, variables, nMonth, base, mode, audit)
            self.last_base_dataset_path = self.last_dataset_path
            return
        # Полную книгу пишем один раз, когда получены матрицы после Ridge.
        self._export = df, x, y, variables, nMonth, mode, audit
        if mode != "expanding":
            self.learner.capture_train = True
            self.learner.capture_test = mode == "fixed"

    def _finish_export(self, train, train_input, test=None, test_input=None):
        df, x, y, variables, nMonth, mode, audit = self._export
        cols = list(variables[0])

        def inputs(indices, values):
            frame = pd.DataFrame(values, columns=cols)
            frame.insert(0, "Y", y[indices])
            frame.insert(0, "YT", df.YT.to_numpy()[indices])
            frame.insert(0, "D", df.D.to_numpy()[indices])
            return frame

        sheets = []
        if test is not None:
            sheets.append(("Ridge_OOS", inputs(test, test_input)))
        sheets.append(("Ridge_train_last", inputs(train, train_input)))
        if audit is not None:
            audit = audit.copy()
            audit["ridge_alpha"] = self.ridge_alpha
            audit["ridge_controls"] = ", ".join(self.last_projection_columns)
            audit["in_last_train"] = np.isin(np.arange(len(df)), train)
        prefix = self.last_vector_columns[0].rsplit("_", 1)[0]
        if audit is not None:
            audit["vector_type"] = prefix
            audit["vector_size"] = len(self.last_vector_columns)
        export_mode = f"ridge{self.ridge_alpha:g}_{prefix}_{mode}"
        save = super()._save_dataset
        if "extra_sheets" in signature(save).parameters:
            save(df, x, y, variables, nMonth, False, export_mode, audit, extra_sheets=sheets)
        else:
            # Совместимость с предыдущим SurveyRegressionService (без extra_sheets).
            save(df, x, y, variables, nMonth, False, export_mode, audit)
            with pd.ExcelWriter(self.last_dataset_path, engine="openpyxl", mode="a") as writer:
                for name, frame in sheets:
                    frame.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 1))
        self.last_full_dataset_path = self.last_dataset_path
        if self.logger is not None:
            self.logger.logDebug(f"Ridge full: {len(self.learner.e)} {prefix}_* | {self.last_dataset_path}")
        del self._export

    def _run_jobs(self, df, x, y, dummy, jobs, learner):
        if self.dataset_dir is None or learner is not self.learner or not isinstance(learner, _RidgeLearner):
            return super()._run_jobs(df, x, y, dummy, jobs, learner)
        test = np.array([i for i, _ in jobs], dtype=int)
        last, train = jobs[-1]
        pred = np.full(len(df), np.nan)
        processed = np.empty_like(x)
        with parallel_config(backend="loky", n_jobs=self.n_jobs, inner_max_num_threads=1):
            results = Parallel(return_as="generator_unordered")(
                delayed(_capture_one)(learner, x, y, tr, i, dummy, last) for i, tr in jobs)
            for k, (i, value, row, snapshot) in enumerate(results, 1):
                pred[i], processed[i] = value, row
                if i == last:
                    last_input = snapshot
                if self.logger is not None:
                    self.logger.logDebug(f"OOS progress: {k / len(jobs):.1%}")
        self._finish_export(train, last_input, test, processed[test])
        return self._result(df, test, y, pred[test])

    def _sync_paths(self, runner):
        self.last_oos_audit = runner.last_oos_audit
        self.last_dataset_path = runner.last_dataset_path
        self.last_full_dataset_path = runner.last_full_dataset_path
        self.last_base_dataset_path = runner.last_base_dataset_path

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
            if not base and hasattr(runner, "_export"):
                df, _, _, _, _, mode, audit = runner._export
                if mode == "fixed":
                    runner._finish_export(np.flatnonzero(audit.status == "train"), learner.train_input,
                                          np.flatnonzero(audit.status == "test"), learner.test_input)
                else:
                    runner._finish_export(np.arange(len(df)), learner.train_input)
        finally:
            self._sync_paths(runner)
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
            self._sync_paths(runner)

    def diagnose_oos(self, survey, vars, nMonth=1, cutoff_date=None):
        if any(_vector(c) for c in vars[0]):
            vars, _ = self._full(vars)
        return super().diagnose_oos(survey, vars, nMonth, cutoff_date)

