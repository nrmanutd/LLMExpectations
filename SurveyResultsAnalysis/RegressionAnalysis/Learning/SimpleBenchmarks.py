"""Простые прогнозы для SurveyRegressionService (уровни ИО и накопленный CPI).

Положить в SurveyResultsAnalysis/RegressionAnalysis/Learning/SimpleBenchmarks.py.
Пример для обеих целей (при isDelta=False):

    creator, v, avg, rw = make_benchmarks(datasetCreator, baseModelVariables)
    service = SurveyRegressionService(creator, avg, rw, logger, n_jobs=1)
    (y, f_avg, _, dates), (y2, f_rw, _, dates2) = service.fit_pair_oos(
        survey, v, v, nMonth=19, cutoff_date=None)
    assert y.equals(y2)
    for f in (f_avg, f_rw):
        print("N =", len(y), "RMSE, п.п. =", 100 * np.sqrt(((y - f)**2).mean()))

    # Вместо fit_pair_oos для process_one_j передать сервис и v в ОБА аргумента
    # targetModelVariables, baseModelVariables. В этом случае прогноз "llm" —
    # среднее, а прогноз "base" — RW. Для сравнения с настоящей LLM см. ниже.

    # Сравнить обучаемую модель с одним из этих прогнозов на тех же датах:
    compare = SurveyRegressionService(creator, xgbLearner, rw, logger, n_jobs=1)
    full, baseline = compare.fit_pair_oos(survey, targetModelVariables, v, nMonth=19)
    # Для сравнения со средним замените rw на avg. Не добавляйте служебные
    # колонки v в targetModelVariables обучаемой модели.

Для ИО nMonth=1 означает неделю, nMonth=19 — 18 мес. и неделю.
Для CPI nMonth=2 означает месяц, nMonth=19 — 18 полных месяцев.
Для получения среднего только по y_train используйте HistoricalMeanLearner()
или make_benchmarks(..., ie_mean="train"). Для CPI требуется история цен
как минимум за h месяцев к каждой тестовой дате. Используется календарная
версия StandardDatasetCreator с releases, _waves и cpi_lag_month.
"""
from numbers import Integral

import numpy as np
import pandas as pd

from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner


def _vector(a):
    v = np.asarray(a, dtype=np.float64)
    if v.ndim == 2 and v.shape[1] == 1:
        v = v[:, 0]
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError("Нужен непустой конечный y_train размера (n,) или (n, 1).")
    return v


def _index(i):
    if isinstance(i, bool) or not isinstance(i, Integral) or i < 0:
        raise ValueError("Индекс колонки должен быть целым, начиная с нуля.")
    return int(i)


def _column(x, i):
    a = np.asarray(x)
    if a.ndim != 2 or i >= a.shape[1]:
        raise ValueError(f"Не найдена колонка {i} в x_test формы {a.shape}.")
    v = np.array(a[:, i], dtype=np.float64, copy=True)
    if not np.isfinite(v).all():
        raise ValueError("В прогнозном признаке есть NaN/inf.")
    return v


class HistoricalMeanLearner(BaseLearner):
    """По умолчанию — среднее текущего y_train. Для полного ряда ИО см. make_benchmarks."""
    def __init__(self, isDummy=False, *, mean_index=None):
        self.isDummy = isDummy
        self.mean_index = None if mean_index is None else _index(mean_index)

    def train(self, x_train, y_train):
        return float(_vector(y_train).mean())

    def test(self, model, x_test):
        if self.mean_index is not None:
            return _column(x_test, self.mean_index)
        return np.full(len(x_test), model, dtype=np.float64)


class RandomWalkLearner(BaseLearner):
    """Прогноз уровня = последнее известное значение из x_test, НЕ y_train[-1].

    Для ИО в уровнях укажите lag_index=cols.index('X01').
    Для CPI на h месяцев используйте make_benchmarks: X01 не равен CPI за h месяцев.
    """
    def __init__(self, isDummy=False, *, lag_index=0):
        self.isDummy = isDummy
        self.lag_index = _index(lag_index)

    def train(self, x_train, y_train):
        _vector(y_train)
        x = np.asarray(x_train)
        if x.ndim != 2 or x.shape[1] <= self.lag_index:
            raise ValueError("Проверьте lag_index и состав x_train.")
        return self.lag_index

    def test(self, model, x_test):
        return _column(x_test, model)


_MEAN = "X_benchmark_mean"
_RW = "X_benchmark_rw"


def _known_ie(creator, survey, start, dates):
    # Повторяем правила публикации StandardDatasetCreator:
    # явные даты имеют приоритет над концом полевых работ.
    ie = creator.inflationExpectations.sort_index()
    periods = creator._waves(ie, 0)
    values = ie["expected_inflation"].to_numpy(dtype=float) / 100.0
    releases = creator.releases["IE"]
    if releases is None:
        releases = dict(zip(periods, ie.index))
        waves = creator._waves(survey, creator.surveyLeadDays)
        releases.update(zip(waves, pd.DatetimeIndex(survey.index)
                            + pd.Timedelta(days=creator.surveyLeadDays)))
    obs = [(period, pd.Timestamp(releases[period]), v)
           for period, v in zip(periods, values) if period >= start and np.isfinite(v)]
    if any(pd.isna(d) for _, d, _ in obs):
        raise ValueError("Отсутствует дата публикации ИО.")
    ans = []
    for date in dates:
        known = [v for _, d, v in obs if d <= date]
        if not known:
            raise ValueError(f"Нет опубликованных ИО на {date}; проверьте ie_start.")
        ans.append((np.mean(known), known[-1]))
    return np.asarray(ans, dtype=float).reshape(-1, 2)


def _last_cpi(creator, frame, h):
    if h < 1:
        raise ValueError("Для CPI nMonth = h + 1, где h >= 1.")
    release = creator.releases["CPI"]
    result = []
    for date, end in zip(frame["D"], frame["cpi_lag_month"]):
        end = pd.Period(end, freq="M")
        if end >= pd.Timestamp(date).to_period("M"):
            raise ValueError(f"Месяц CPI {end} ещё не завершён на {date}.")
        if release is not None:
            for j in range(h):
                t = end - j
                if t not in release or not pd.Timestamp(release[t]) <= date:
                    raise ValueError(f"CPI за {t} не опубликован на {date}.")
        # Провайдер отдаёт годовой темп по h месяцам ДО указанной даты.
        a = creator.inflationProvider.getAverageCommonYearInflationLastNMonth(
            (end + 1).start_time, h)
        if a is None or not np.isfinite(a) or a <= -1:
            result.append(np.nan)  # допускается на ранних строках только в train
        else:
            result.append(np.expm1(np.log1p(a) * (h / 12.0)))
    return result


class _BenchmarkCreator:
    """Добавляет признаки только бенчмаркам, не меняя состав строк и Y."""
    def __init__(self, creator, start, use_all):
        self.creator = creator
        self.start = start
        self.use_all = use_all

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "creator"), name)

    def getDataset(self, survey, variables, nMonth=1):
        cols = [x for x in variables if x not in (_MEAN, _RW)]
        frame = self.creator.getDataset(survey, cols, nMonth).copy()
        if (frame["YT"] != 0).any():
            raise ValueError("Нужны уровни с YT=0.")
        if self.creator.targetVariable == "IE":
            if self.use_all:
                mean, last = _known_ie(self.creator, survey.sort_index(), self.start, frame.D).T
                frame[_MEAN] = mean
                frame[_RW] = last
            else:
                frame[_RW] = frame["X01"]
        else:
            frame[_RW] = _last_cpi(self.creator, frame, int(nMonth) - 1)
        return frame


def make_benchmarks(datasetCreator, baseModelVariables, *,
                    ie_start="2014-04", ie_mean="all_available"):
    """Возвращает (creator, vars, learner среднего, learner RW) для fit_pair_oos.

    Обе модели получают одинаковую выборку. Для IE: all_available — все
    опубликованные с ie_start ИО; train — среднее доступных train-целей.
    Для CPI — всегда среднее обучающих целей за h месяцев.
    """
    if datasetCreator.isDelta or datasetCreator.targetVariable not in ("IE", "CPI"):
        raise ValueError("Нужны IE или CPI и isDelta=False.")
    if ie_mean not in ("all_available", "train"):
        raise ValueError("ie_mean: all_available или train.")
    cols, target = list(baseModelVariables[0]), baseModelVariables[1]
    if not cols or any(name in cols for name in (_MEAN, _RW)):
        raise ValueError("Передайте исходные переменные базы.")
    if (target if isinstance(target, str) else list(target)) not in ("Y", ["Y"]):
        raise ValueError("Ожидается цель Y.")
    is_ie = datasetCreator.targetVariable == "IE"
    use_all = is_ie and ie_mean == "all_available"
    if is_ie and not use_all and "X01" not in cols:
        raise ValueError("Для IE в режиме train передайте X01 среди признаков базы.")
    cols.append(_RW)
    if use_all:
        cols.append(_MEAN)
    adapter = _BenchmarkCreator(datasetCreator, pd.Period(ie_start, freq="M"), use_all)
    return (adapter, (cols, target),
            HistoricalMeanLearner(mean_index=cols.index(_MEAN) if use_all else None),
            RandomWalkLearner(lag_index=cols.index(_RW)))
