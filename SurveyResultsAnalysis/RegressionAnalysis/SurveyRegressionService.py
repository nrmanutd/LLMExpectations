"""Расширяющееся окно с проверкой времени публикации каждого таргета."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from SurveyResultsAnalysis.RegressionAnalysis.BaseSurveyRegressionService import BaseSurveyRegressionService


def _predict(learner, x, y, train, test, dummy):
    # Копия нужна в том числе для learner.test, меняющего X на месте.
    if getattr(learner, "isDummy", False) and dummy != x.shape[1] - 1:
        raise ValueError("learner.isDummy=True: последний признак должен быть X7")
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
                 filteringDates=None, *, min_train_size=30, n_jobs=-1,
                 dataset_dir=None):
        self.logger = logger
        self.learner = learner
        self.baseLearner = baseLearner
        self.datasetCreator = datasetCreator
        self.filteringDates = set() if filteringDates is None else filteringDates
        if not isinstance(min_train_size, int) or min_train_size < 1:
            raise ValueError("min_train_size должно быть положительным целым")
        self.min_train_size, self.n_jobs = min_train_size, n_jobs
        self.last_oos_audit = None
        self.dataset_dir = None if dataset_dir is None else Path(dataset_dir).expanduser().resolve()
        self.last_dataset_path = None

    def _save_dataset(self, df, x, y, variables, nMonth, base, mode, audit=None):
        """Один снимок исходной матрицы перед fit; никаких файлов внутри OOS-цикла."""
        if self.dataset_dir is None:
            return
        cols = list(variables[0])
        creator = self.datasetCreator
        kind = creator.targetVariable
        calendar = creator.cpiMode if kind == "CPI" else "wave"
        role = "base" if base else "full"
        prefix = f"{kind}_{calendar}_h{nMonth-1:02d}_nMonth{nMonth:02d}_{role}_{mode}_"
        meta = ["D", "survey_date", "llm_age_days", "origin_month", "target_start_month",
                "target_month", "target_available_date", "lag_month", "cpi_lag_month",
                "ie_lag_month", "horizon_months", "YT"]
        check = df[[k for k in meta if k in df]].copy()
        check["Y"] = y
        check["actual"] = y + df.YT.to_numpy(dtype=float)
        check["cpi_feature_scale"] = getattr(creator, "cpiFeatureScale", "annualized")
        # Все имена и все координаты матрицы — в точном порядке, заданном моделью.
        matrix = pd.DataFrame(x, columns=cols)
        matrix.insert(0, "Y", y)
        matrix.insert(0, "YT", df.YT)
        matrix.insert(0, "D", df.D)
        if matrix.shape[1] > 16384:
            raise ValueError("Матрица превышает лимит ширины Excel (16384 столбца)")
        for col in cols:
            if col.startswith(("X_emb_", "X_dist_")):
                continue
            check[col] = matrix[col]
            for suffix in ("month", "from", "to", "previous_date", "available"):
                key = f"source_{col}_{suffix}"
                if key in df:
                    check[key] = df[key]
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        # Уникальный суффикс: одновременные расчёты разных LLM не затирают друг друга.
        with NamedTemporaryFile(dir=self.dataset_dir, prefix=prefix, suffix=".xlsx",
                                delete=False) as f:
            path = Path(f.name)
        try:
            with pd.ExcelWriter(path, datetime_format="yyyy-mm-dd hh:mm") as writer:
                for name, frame in (("Lag_check", check), ("Dataset", matrix), ("OOS", audit)):
                    if frame is None:
                        continue
                    frame.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 1))
                    sheet = writer.sheets[name]
                    width = min(100, len(frame.columns))
                    if writer.engine == "xlsxwriter":
                        sheet.set_column(0, width-1, 24)
                        sheet.autofilter(0, 0, len(frame), len(frame.columns)-1)
                    elif writer.engine == "openpyxl":
                        from openpyxl.utils import get_column_letter
                        for i in range(1, width+1):
                            sheet.column_dimensions[get_column_letter(i)].width = 24
                        sheet.auto_filter.ref = sheet.dimensions
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self.last_dataset_path = path
        if self.logger is not None:
            self.logger.logDebug(f"Dataset: {path}")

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
        for col in ("D", "survey_date", "forecast_date", "target_available_date"):
            if col not in df and col in ("survey_date", "forecast_date"):
                df[col] = df["D"]  # совместимость со старым creator
            df[col] = pd.to_datetime(df[col], errors="raise")
            if df[col].isna().any():
                raise ValueError(f"В {col} есть NaT")
        df = df.sort_values("D").reset_index(drop=True)
        if not df.D.is_unique or (df.target_available_date <= df.D).any():
            raise ValueError("Проверьте дубли D и доступность таргетов в момент прогноза")
        if (df.survey_date > df.D).any() or (df.forecast_date != df.D).any():
            raise ValueError("Нарушено survey_date <= D == forecast_date")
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
        fields = ["D", "survey_date", "forecast_date", "llm_age_days", "origin_month",
                  "target_start_month", "target_month", "target_available_date",
                  "horizon_months", "lag_month", "cpi_lag_month", "ie_lag_month"]
        audit = df[[c for c in fields if c in df]].copy()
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

    def fit_oos(self, survey, vars, useBaseLearner=False, cutoff_date=None, nMonth=1):
        df, x, y, dummy = self._data(survey, vars, nMonth)
        jobs = self._plan(df, cutoff_date)
        if not jobs:
            raise ValueError(f"Нет OOS для nMonth={nMonth}: "
                             f"{self.last_oos_audit.status.value_counts().to_dict()}")
        learner = self.baseLearner if useBaseLearner else self.learner
        self._save_dataset(df, x, y, vars, nMonth, useBaseLearner, "expanding", self.last_oos_audit)
        return self._run_jobs(df, x, y, dummy, jobs, learner)

    def fit_pair_oos(self, survey, targetModelVariables, baseModelVariables,
                     nMonth=1, cutoff_date=None):
        """Две модели с общей выборкой расширяющегося OOS; возвращает две четвёрки."""
        full = self._data(survey, targetModelVariables, nMonth)
        base = self._data(survey, baseModelVariables, nMonth)
        frame, base_frame = full[0], base[0]
        keys = ["D", "survey_date", "target_month", "target_available_date", "YT"]
        if not frame[keys].equals(base_frame[keys]) or not np.array_equal(full[2], base[2]):
            raise ValueError("Разные даты или цели базы и модели. Сверьте diagnose_oos.")
        common = [c for c in baseModelVariables[0] if c in targetModelVariables[0]]
        if not frame[common].equals(base_frame[common]):
            raise ValueError("Общие признаки базы и модели различаются")
        jobs = self._plan(frame, cutoff_date)
        if not jobs:
            raise ValueError(f"Нет OOS для nMonth={nMonth}: "
                             f"{self.last_oos_audit.status.value_counts().to_dict()}")
        for data, variables, is_base in ((full, targetModelVariables, False),
                                         (base, baseModelVariables, True)):
            self._save_dataset(*data[:3], variables, nMonth, is_base, "expanding",
                               self.last_oos_audit)
        return (self._run_jobs(*full, jobs, self.learner),
                self._run_jobs(*base, jobs, self.baseLearner))

    def _run_jobs(self, df, x, y, dummy, jobs, learner):
        pred = np.full(len(df), np.nan)
        with parallel_config(backend="loky", n_jobs=self.n_jobs, inner_max_num_threads=1):
            results = Parallel(return_as="generator_unordered")(
                delayed(_one)(learner, x, y, train, i, dummy) for i, train in jobs)
            for k, (i, value) in enumerate(results, 1):
                pred[i] = value
                if self.logger is not None:
                    self.logger.logDebug(f"OOS progress: {k / len(jobs):.1%}")
        test = np.array([i for i, _ in jobs], dtype=int)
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
        if self.dataset_dir is not None:
            split_audit = df[["D", "target_available_date"]].copy()
            split_audit["status"] = "unused"
            split_audit.loc[train, "status"] = "train"
            split_audit.loc[test, "status"] = "test"
            self._save_dataset(df, x, y, vars, nMonth, useBaseLearner, "fixed", split_audit)
        pred = _predict(learner, x, y, train, test, dummy)
        return self._result(df, test, y, pred)

    def fit(self, survey, vars, nMonth=1, *, useBaseLearner=False):
        df, x, y, _ = self._data(survey, vars, nMonth)
        learner = self.baseLearner if useBaseLearner else self.learner
        self._save_dataset(df, x, y, vars, nMonth, useBaseLearner, "insample")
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
