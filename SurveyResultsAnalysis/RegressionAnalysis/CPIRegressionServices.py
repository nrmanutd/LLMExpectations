"""Два эксперимента для CPI. Поместите модуль рядом с календарным SurveyRegressionService."""
from copy import copy
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

if __package__:
    from .SurveyRegressionService import SurveyRegressionService
else:
    from SurveyRegressionService import SurveyRegressionService


def _llm(name):
    return name == "X3" or name.startswith(("X_emb_", "X_dist_"))


def _target(v):
    t = v[1]
    return t if isinstance(t, str) else t[0]


def _check_dummy(learner, columns):
    # В исходном XGBoostLearner.test isDummy=True обнуляет именно последний столбец.
    if getattr(learner, "isDummy", False) and columns[-1] != "X7":
        raise ValueError("При learner.isDummy=True поставьте X7 последним или выключите isDummy.")


def _fit_one(learner, xt, yt, xv, dummy):
    model = learner.train(xt, yt)
    if dummy is not None:
        xv[:, dummy] = 0.
    p = np.asarray(learner.test(model, xv), dtype=float).ravel()
    if p.size != 1 or not np.isfinite(p[0]):
        raise ValueError("Ожидался один конечный прогноз.")
    return float(p[0])


def _plain(learner, x, y, train, i, dummy):
    return _fit_one(learner, x[train], y[train], x[[i]], dummy)


def _orthogonal(learner, x, y, train, i, dummy, lags, extra):
    # Все три массива — отдельные копии. Не пишем в общую матрицу joblib.
    xt, xv = x[train], x[[i]]
    z = np.column_stack((np.ones(len(train)), xt[:, lags]))
    zv = np.column_stack((np.ones(1), xv[:, lags]))
    # Псевдообратная только для узкой матрицы (n x 3).
    # Одна OLS-проекция сразу для всех координат, включая случай неполного ранга.
    coef = np.linalg.pinv(z) @ xt[:, extra]
    xt[:, extra] -= z @ coef
    xv[:, extra] -= zv @ coef
    return _fit_one(learner, xt, y[train], xv, dummy)


class _CPIService(SurveyRegressionService):
    """Общий интерфейс process_one_j. Не использует Bridge или вменённые таргеты."""

    def __init__(self, *args, baseModelVariables=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.datasetCreator.targetVariable != "CPI":
            raise ValueError("Сервис предназначен для targetVariable='CPI'.")
        self._base_spec = None
        if baseModelVariables is not None:
            cols = list(baseModelVariables[0])
            if not cols or len(set(cols)) != len(cols) or any(_llm(c) for c in cols):
                raise ValueError("Проверьте базовые признаки: нужны уникальные колонки без LLM.")
            self._base_spec = (cols, _target(baseModelVariables))
        self.last_forecasts = None
        self._pending = None

    def fit(self, *args, **kwargs):
        raise NotImplementedError("Требуется строгий expanding OOS: isOOS=True, isExpandingOOS=True.")

    def fit_oos_fixedsplit(self, *args, **kwargs):
        raise NotImplementedError("Требуется isExpandingOOS=True.")

    def _run(self, jobs, fn, args, label):
        # Parallel по умолчанию возвращает результаты в порядке отправки.
        if not jobs:
            return np.empty(0)
        learner, x, y, *tail = args
        with parallel_config(backend="loky", n_jobs=self.n_jobs, inner_max_num_threads=1):
            stream = Parallel(return_as="generator")(
                delayed(fn)(learner, x, y, tr, i, *tail) for i, tr in jobs)
            out = np.empty(len(jobs))
            for j, value in enumerate(stream):
                out[j] = value
                if self.logger is not None and ((j+1) % 10 == 0 or j+1 == len(jobs)):
                    self.logger.logDebug(f"{label}: {j+1}/{len(jobs)}")
        return out

    def fit_oos(self, survey, vars, useBaseLearner=False, cutoff_date=None, nMonth=1):
        pending, self._pending = self._pending, None
        cols = list(vars[0])
        df, x, y, dummy = self._data(survey, (cols, vars[1]), nMonth)
        jobs = self._plan(df, cutoff_date)
        if not jobs:
            raise ValueError(f"Нет OOS при nMonth={nMonth}: "
                             f"{self.last_oos_audit.status.value_counts().to_dict()}")
        idx = np.array([i for i, _ in jobs], dtype=int)
        base = [c for c in cols if not _llm(c)]
        if self._base_spec is not None:
            expected, target = self._base_spec
            if set(base) != set(expected) or _target(vars) != target:
                print('base: ', base)
                print('expected: ', expected)
                print('difference:', set(base)^set(expected))
                print('targets:', repr(_target(vars)), repr(target))
                print('self._base_spec:', self._base_spec)
                raise ValueError("Набор базовых колонок или цель отличаются от baseModelVariables.")
            if useBaseLearner and cols != expected:
                raise ValueError("Неверный порядок или состав колонок базы.")
            base = expected
        if not base or (useBaseLearner and any(_llm(c) for c in cols)):
            raise ValueError("Для базы укажите непустой список без признаков LLM.")
        _check_dummy(self.baseLearner, base)
        key = (id(survey), int(nMonth), None if cutoff_date is None else pd.Timestamp(cutoff_date))
        if useBaseLearner:
            if pending is not None and pending[0] == key:
                # Повторно проверяем календарь, факты, порядок и значения регрессоров.
                _, oldcols, oldx, oldy, oldyt, audit, pred = pending
                if (oldcols != cols or not audit.equals(self.last_oos_audit)
                        or not np.array_equal(x, oldx, equal_nan=True)
                        or not np.array_equal(y, oldy)
                        or not np.array_equal(df.YT.to_numpy(), oldyt)):
                    raise ValueError("Расхождение с базой: проверьте даты, y, YT, признаки "
                                     "и порядок. Передайте baseModelVariables в конструктор.")
                if pred is not None:
                    return self._result(df, idx, y, pred)
            pred = self._run(jobs, _plain, (self.baseLearner, x, y, dummy), "CPI base")
            return self._result(df, idx, y, pred)

        self.last_forecasts = None
        lookup = {c: j for j, c in enumerate(cols)}
        extra = [j for j, c in enumerate(cols) if _llm(c)]
        if not extra or not np.isfinite(x[:, extra]).all():
            raise ValueError("Ожидаются конечные значения X3, X_emb_* или X_dist_*.")
        xb = np.ascontiguousarray(x[:, [lookup[c] for c in base]])
        pred, direct, details = self._augment(
            df, x, y, cols, dummy, extra, xb, base, jobs, idx)
        actual, forecast, model, dates = self._result(df, idx, y, pred)
        self.last_forecasts = pd.DataFrame({
            "actual": actual, "prediction": forecast,
            "train_n": [len(tr) for _, tr in jobs], **details,
        })
        self.last_forecasts.index.name = "D"
        self._pending = (key, base, xb, y.copy(), df.YT.to_numpy(copy=True),
                         self.last_oos_audit.copy(), direct)
        return actual, forecast, model, dates


class CPIOrthogonalRegressionService(_CPIService):
    """LLM минус OLS на константу, X01 и X02. Все остальные признаки как в исходной модели."""

    def _augment(self, df, x, y, cols, dummy, extra, xb, base, jobs, idx):
        if not {"X01", "X02"}.issubset(cols):
            raise ValueError("Для ортогонализации нужны оба регрессора X01, X02.")
        lags = [cols.index("X01"), cols.index("X02")]
        if not np.isfinite(x[:, lags]).all():
            raise ValueError("Для OLS нужны конечные X01 и X02.")
        _check_dummy(self.learner, cols)
        pred = self._run(jobs, _orthogonal, (self.learner, x, y, dummy, lags, extra),
                         "CPI orthogonal")
        return pred, None, {}


class CPIResidualRegressionService(_CPIService):
    """Прогноз базы + прогноз её исторической OOS-ошибки по исходным LLM-признакам."""

    def __init__(self, *args, min_error_train_size=20, **kwargs):
        super().__init__(*args, **kwargs)
        if (not isinstance(min_error_train_size, (int, np.integer))
                or isinstance(min_error_train_size, bool) or min_error_train_size < 1):
            raise ValueError("min_error_train_size должно быть целым >= 1.")
        self.min_error_train_size = int(min_error_train_size)
        self.last_error_history = None

    def _augment(self, df, x, y, cols, dummy, extra, xb, base, jobs, idx):
        # cutoff ограничивает оценку, а не доступную историю ошибок.
        # Каждую базовую модель обучаем один раз со своим историческим train.
        score_audit = self.last_oos_audit
        try:
            history = self._plan(df, None)
        finally:
            self.last_oos_audit = score_audit
        b_dummy = base.index("X7") if "X7" in base else None
        bp = np.full(len(df), np.nan)
        origins = np.array([i for i, _ in history], dtype=int)
        bp[origins] = self._run(history, _plain, (self.baseLearner, xb, y, b_dummy),
                                "CPI historical base")
        if not np.isfinite(bp[idx]).all():
            raise ValueError("Не все даты оценки имеют исторический прогноз базы.")
        error = y - bp
        self.last_error_history = pd.DataFrame({
            "D": df.D.to_numpy()[origins],
            "available": df.target_available_date.to_numpy()[origins],
            "base": bp[origins] + df.YT.to_numpy()[origins],
            "error": error[origins],
        }).set_index("D")
        # train уже ограничен target_available_date <= D и D_train < D_test.
        # На этапе 2 нет hard data, лагов и X7: только LLM за дату исходного прогноза.
        eligible = [(i, tr[np.isfinite(error[tr])]) for i, tr in jobs]
        active = [(i, tr) for i, tr in eligible if len(tr) >= self.min_error_train_size]
        correction = np.zeros(len(df))
        if active:
            learner = self.learner
            if getattr(learner, "isDummy", False):
                # Не позволяем test() затереть последнюю координату LLM.
                learner = copy(learner)
                learner.isDummy = False
            xe = np.ascontiguousarray(x[:, extra])
            correction[[i for i, _ in active]] = self._run(
                active, _plain, (learner, xe, error, None), "CPI error")
        n = np.array([len(tr) for _, tr in eligible])
        release = df.target_available_date.to_numpy()
        details = {
            "base": bp[idx] + df.YT.to_numpy()[idx],
            "correction": correction[idx],
            "error_train_n": n,
            "max_error_release": [release[tr].max() if len(tr) else pd.NaT for _, tr in eligible],
            "correction_active": n >= self.min_error_train_size,
        }
        if not active:
            warnings.warn(
                f"Этап 2 не включался: максимум {int(n.max())} ошибок при пороге "
                f"{self.min_error_train_size}. Возвращён прогноз базы. "
                "Пропустите этот эксперимент при расчёте значимости.",
                RuntimeWarning, stacklevel=3)
        return bp[idx] + correction[idx], bp[idx], details

