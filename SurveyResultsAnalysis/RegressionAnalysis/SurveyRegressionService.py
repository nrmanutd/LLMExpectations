"""Расширяющееся окно с проверкой времени публикации каждого таргета."""
import numpy as np
import pandas as pd
import hashlib
import pickle
from joblib import Parallel, delayed, parallel_config

from SurveyResultsAnalysis.RegressionAnalysis.BaseSurveyRegressionService import BaseSurveyRegressionService


def _predict(learner, x, y, train, test, dummy):
    # Копия нужна в том числе для learner.test, меняющего X на месте.
    model = learner.train(x[train].copy(), y[train].copy())
    xt = x[test].copy()
    if dummy is not None:
        xt[:, dummy] = 0
    pred = np.asarray(learner.test(model, xt), dtype=float).reshape(-1)
    if pred.size != len(test) or not np.isfinite(pred).all():
        raise ValueError("Неверное число прогнозов либо NaN/inf в прогнозе.")
    return pred


def _one(learner, x, y, train, i, dummy):
    return i, _predict(learner, x, y, train, [i], dummy)[0]


class SurveyRegressionService(BaseSurveyRegressionService):
    def __init__(self, datasetCreator, learner, baseLearner, logger,
                 filteringDates=None, *, min_train_size=30, n_jobs=-1):
        self.logger = logger
        self.learner = learner
        self.baseLearner = baseLearner
        self.datasetCreator = datasetCreator
        self.filteringDates = set() if filteringDates is None else filteringDates
        if not isinstance(min_train_size, int) or min_train_size < 1:
            raise ValueError("min_train_size должно быть положительным целым")
        self.min_train_size, self.n_jobs = min_train_size, n_jobs
        self.last_oos_audit = None

    def fitWithConfig(self, survey, v, isOOS, isExpandingOOS, nMonth=1,
                      cutoff_date=None, train_share=0.8, useBaseLearner=False):
        if not isOOS:
            return self.fit(survey, v, nMonth, useBaseLearner=useBaseLearner)
        if isExpandingOOS:
            return self.fit_oos(survey, v, useBaseLearner, cutoff_date, nMonth)
        return self.fit_oos_fixedsplit(survey, v, train_share, nMonth,
                                       useBaseLearner=useBaseLearner, cutoff_date=cutoff_date)

    def fitBaseVariablesWithConfig(self, survey, v, isOOS, isExpandingOOS,
                                   nMonth=1, cutoff_date=None, train_share=0.8):
        return self.fitWithConfig(survey, v, isOOS, isExpandingOOS, nMonth,
                                  cutoff_date, train_share, useBaseLearner=True)

    def _data(self, survey, vars, nMonth):
        cols, target = list(vars[0]), vars[1]
        if not cols or len(set(cols)) != len(cols):
            raise ValueError("Нужен непустой список признаков без дублей")
        if isinstance(target, (list, tuple, pd.Index, np.ndarray)):
            if len(target) != 1:
                raise ValueError("Ожидается одна целевая переменная")
            target = target[0]
        if target in cols:
            raise ValueError("Цель включена в регрессоры")
        df = self.datasetCreator.getDataset(survey, cols, nMonth).copy()
        for col in ("D", "target_available_date"):
            df[col] = pd.to_datetime(df[col], errors="raise")
            if df[col].isna().any():
                raise ValueError(f"В {col} есть NaT")
        df = df.sort_values("D").reset_index(drop=True)
        if not df.D.is_unique or (df.target_available_date <= df.D).any():
            raise ValueError("Проверьте дубли D и доступность таргетов в момент прогноза")
        x = df[cols].to_numpy(dtype=float)
        y = df[target].to_numpy(dtype=float)
        if not np.isfinite(y).all() or not np.isfinite(df.YT).all() or np.isinf(x).any():
            raise ValueError("Недопустимые значения X, Y или YT")
        dummy = cols.index("X7") if "X7" in cols else None
        return df, x, y, dummy

    def getStartIdx(self, dates, cutoff_date):
        """Только нижняя граница поиска. Сам допуск определяет _plan."""
        if cutoff_date is None:
            return self.min_train_size
        idx = np.flatnonzero(pd.DatetimeIndex(dates) > pd.Timestamp(cutoff_date))
        return int(idx[0]) if len(idx) else None

    def _plan(self, df, cutoff_date=None):
        dates = df.D.to_numpy(dtype="datetime64[ns]")
        ready = df.target_available_date.to_numpy(dtype="datetime64[ns]")
        excluded = set(pd.Timestamp(d) for d in self.filteringDates)
        cutoff = None if cutoff_date is None else pd.Timestamp(cutoff_date)
        audit = df[["D", "origin_month", "target_month", "target_available_date", "lag_month"]].copy()
        jobs, counts, last, max_ready, reasons = [], [], [], [], []
        for i, date in enumerate(dates):
            # Не сдвигаем test-индекс: пропущенный месяц не является наблюдением.
            train = np.flatnonzero((dates < date) & (ready <= date))
            counts.append(len(train))
            last.append(dates[train[-1]] if len(train) else pd.NaT)
            max_ready.append(ready[train].max() if len(train) else pd.NaT)
            if cutoff is not None and pd.Timestamp(date) <= cutoff:
                why = "before_cutoff"
            elif pd.Timestamp(date) in excluded:
                why = "excluded_from_score"
            elif len(train) < self.min_train_size:
                why = "short_train"
            else:
                why = "test"
                jobs.append((i, train))
            reasons.append(why)
        audit["train_n"] = counts
        audit["last_train_origin"] = last
        audit["max_train_release"] = max_ready
        audit["status"] = reasons
        self.last_oos_audit = audit
        return jobs

    def diagnose_oos(self, survey, vars, nMonth=1, cutoff_date=None):
        """Полный календарь train/test без обучения и вызовов joblib."""
        df, *_ = self._data(survey, vars, nMonth)
        self._plan(df, cutoff_date)
        return self.last_oos_audit.copy()

    @staticmethod
    def _result(df, indices, y, pred, model=""):
        dates = df.D.to_numpy()[indices]
        yt = df.YT.to_numpy(dtype=float)[indices]
        actual = pd.Series(y[indices] + yt, index=dates, name="actual")
        forecast = pd.Series(np.asarray(pred).reshape(-1) + yt, index=dates, name="prediction")

        return actual, forecast, model, list(dates)

    def fit_oos(self, survey, vars, useBaseLearner=False,
                cutoff_date=None, nMonth=1):

        df, x, y, dummy = self._data(survey, vars, nMonth)
        jobs = self._plan(df, cutoff_date)

        if not jobs:
            raise ValueError(
                f"Нет OOS для nMonth={nMonth}: "
                f"{self.last_oos_audit.status.value_counts().to_dict()}"
            )

        learner = self.baseLearner if useBaseLearner else self.learner

        # ================= ДИАГНОСТИКА =================
        def fingerprint(arr):
            arr = np.ascontiguousarray(arr)
            return hashlib.sha256(arr.tobytes()).hexdigest()[:16]

        def fingerprint_object(obj):
            return hashlib.sha256(
                pickle.dumps(obj, protocol=5)
            ).hexdigest()[:16]

        if useBaseLearner:
            dates = df["D"].to_numpy(dtype="datetime64[ns]")
            yt = df["YT"].to_numpy(dtype=float)
            available = df["target_available_date"].to_numpy(
                dtype="datetime64[ns]"
            )

            jobs_normalized = [
                (int(i), tuple(map(int, train)))
                for i, train in jobs
            ]

            print(
                f"\n========== BASE nMonth={nMonth} ==========\n"
                f"Columns:       {vars[0]}\n"
                f"Shape:         {x.shape}\n"
                f"Dummy index:   {dummy}\n"
                f"Learner:       {type(learner).__name__}\n"
                f"X:             {fingerprint(x)}\n"
                f"X float32:     {fingerprint(x.astype(np.float32))}\n"
                f"Y:             {fingerprint(y)}\n"
                f"Y float32:     {fingerprint(y.astype(np.float32))}\n"
                f"Y round 10:    {fingerprint(np.round(y, 10))}\n"
                f"Y round 6:     {fingerprint(np.round(y, 6))}\n"
                f"YT:            {fingerprint(yt)}\n"
                f"Dates:         {fingerprint(dates)}\n"
                f"Available:     {fingerprint(available)}\n"
                f"Jobs:          {fingerprint_object(jobs_normalized)}\n"
                f"OOS count:     {len(jobs)}\n"
                
                f"==========================================",
                flush=True
            )
        # ================================================

        pred = np.full(len(df), np.nan)

        with parallel_config(
                backend="loky",
                n_jobs=self.n_jobs,
                inner_max_num_threads=1
        ):
            results = Parallel(return_as="generator_unordered")(
                delayed(_one)(learner, x, y, train, i, dummy)
                for i, train in jobs
            )

            for k, (i, value) in enumerate(results, 1):
                pred[i] = value

                if self.logger is not None:
                    self.logger.logDebug(
                        f"OOS progress: {k / len(jobs):.1%}"
                    )

        test = np.array([i for i, _ in jobs], dtype=int)

        # ============ ДИАГНОСТИКА ПРОГНОЗОВ ============
        if useBaseLearner:
            print(
                f"BASE nMonth={nMonth} | "
                f"Predictions: {fingerprint(pred[test])} | "
                f"RMSE: {np.sqrt(np.mean((y[test] - pred[test]) ** 2)):.12f}",
                flush=True
            )
        # ================================================

        return self._result(df, test, y, pred[test])

    def fit_oos_fixedsplit(self, survey, vars, train_share=0.8, nMonth=1, *,
                           useBaseLearner=False, cutoff_date=None):
        if not 0 < train_share < 1:
            raise ValueError("train_share должен быть между 0 и 1")
        df, x, y, dummy = self._data(survey, vars, nMonth)
        split = int(len(df) * train_share)
        if split == 0:
            raise ValueError("Пустой train")
        dates = df.D.to_numpy()
        train = np.flatnonzero((dates < dates[split]) &
                               (df.target_available_date.to_numpy() <= dates[split]))
        test = np.arange(split, len(df))
        if cutoff_date is not None:
            test = test[dates[test] > pd.Timestamp(cutoff_date).to_datetime64()]
        test = test[~pd.DatetimeIndex(dates[test]).isin(pd.to_datetime(list(self.filteringDates)))]
        if not len(test) or not len(train):
            raise ValueError("Пустой train/test после проверки доступности таргетов")
        learner = self.baseLearner if useBaseLearner else self.learner
        pred = _predict(learner, x, y, train, test, dummy)
        return self._result(df, test, y, pred)

    def fit(self, survey, vars, nMonth=1, *, useBaseLearner=False):
        df, x, y, _ = self._data(survey, vars, nMonth)
        learner = self.baseLearner if useBaseLearner else self.learner
        model = learner.train(x.copy(), y.copy())
        pred = learner.test(model, x.copy())
        return self._result(df, np.arange(len(df)), y, pred, model)

    def estimateCorr(self, survey, vars, nMonth=1):
        df = self.datasetCreator.getDataset(survey, vars[0], nMonth)

        r = df['X3']  # pandas Series
        y = df['Y']  # pandas Series

        y_diff = y.diff().dropna()
        r_minus_y_prev = (r - y.shift(1)).dropna()
        r_diff = r.diff().dropna()

        #print('corr(y(t)-y(t-1), llm(t) - y(t-1))')
        #self._estimateCorrInternal(y_diff, r_minus_y_prev)

        #print('corr(y(t)-y(t-1), llm(t) - llm(t-1))')
        self._estimateCorrInternal(y_diff, r_diff)

    def _estimateCorrInternal(self, y_diff, r_diff):
        # Проверяем, что длины совпадают
        print(f"Длина y(t) - y(t-1): {len(y_diff)}")
        print(f"Длина llm(t) - llm(t-1): {len(r_diff)}")

        # Считаем корреляцию
        correlation = np.corrcoef(y_diff, r_diff)[0, 1]
        print(f"Корреляция: {correlation}")
        return correlation
