"""Восстановление недозревших таргетов CPI. См. README_CPI.md."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

if __package__:
    from .SurveyRegressionService import SurveyRegressionService
else:
    from SurveyRegressionService import SurveyRegressionService


class _AR:
    """МНК с константой; вход содержит только явно выбранные регрессоры."""
    def fit(self, x, y):
        if len(y) <= x.shape[1] + 1:
            raise ValueError("Недостаточно месячных данных для AR, уменьшите mom_lags.")
        self.coef = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
        return self

    def predict(self, x):
        return self.coef[0] + x @ self.coef[1:]


def _xgb_model():
    from xgboost import XGBRegressor
    # Короткий ряд. Настройки фиксированы, подбор на OOS не выполняется.
    return XGBRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                        objective="reg:squarederror", tree_method="hist",
                        subsample=1., colsample_bytree=1., n_jobs=1, random_state=42)


def _features(hist, month, lags, seasonal):
    # Лаги в п.п. и календарная сезонность. Внешние X из будущего не нужны.
    values = [100 * v for v in hist[-lags:][::-1]]
    if not seasonal:
        return values
    phase = 2 * np.pi * (month.month - 1) / 12
    return values + [np.sin(phase), np.cos(phase)]


def _fill(months, known, stop, lags, factory, seasonal):
    """На входе уже скрыты все неопубликованные факты; единый путь до stop."""
    path = known.copy()
    X, y = [], []
    for k in range(lags, len(known)):
        if np.isfinite(known[k-lags:k+1]).all():
            X.append(_features(known[:k], months[k], lags, seasonal))
            y.append(100 * known[k])
    if not y:
        raise ValueError("Нет обучающих пар для месячной модели. Уменьшите mom_lags.")
    model = factory()
    model.fit(np.asarray(X), np.asarray(y))
    for k in range(stop + 1):
        if np.isfinite(path[k]):
            continue
        if k < lags or not np.isfinite(path[k-lags:k]).all():
            raise ValueError(f"Недостаточно опубликованных лагов для {months[k]}")
        xx = np.asarray([_features(path[:k], months[k], lags, seasonal)])
        path[k] = float(np.asarray(model.predict(xx)).item()) / 100
        if not np.isfinite(path[k]) or path[k] <= -1:
            raise ValueError(f"Недопустимый прогноз m/m за {months[k]}: {path[k]}")
    return path, len(y)


def _fit_one(learner, x, train, labels, i, dummy, pseudo_mask=None):
    xt, xs = x[train].copy(), x[[i]].copy()
    if dummy is not None:
        xs[:, dummy] = 0.
        if pseudo_mask is not None:
            xt[pseudo_mask, dummy] = 0.
    model = learner.train(xt, labels.copy())
    value = float(np.asarray(learner.test(model, xs)).item())
    if not np.isfinite(value):
        raise ValueError(f"Некорректный прогноз OOS: строка {i}")
    return value


def _step(learner, x, real, labels, i, dummy, date, months, starts, h, known,
          mom_lags, factory, seasonal, max_missing, compare):
    # Здесь labels содержит только уже опубликованные накопленные таргеты.
    if compare:
        direct = _fit_one(learner, x, real, labels, i, dummy)
    else:
        direct = np.nan
    published = np.isfinite(known)
    counts = np.r_[0, np.cumsum(~published)]
    a = starts[:i]
    missing = counts[a+h] - counts[a]
    if not np.array_equal(np.flatnonzero(missing == 0), real):
        raise ValueError(f"{date}: календарь CPI расходится с _plan")
    # Сопоставить формулу произведения и единицы измерения с исходным Y.
    observed = np.r_[0., np.cumsum(np.log1p(np.where(published, known, 0.)))]
    ref = np.expm1(observed[a[real]+h] - observed[a[real]])
    if not np.allclose(ref, labels, rtol=1e-7, atol=1e-9):
        raise ValueError(f"{date}: Y не равен росту цен за t+1..t+h. Проверьте CPI и единицы.")
    pseudo = np.flatnonzero((missing > 0) & (missing <= max_missing))
    details, steps = [], []
    n_aux = 0
    if len(pseudo):
        stop = int((a[pseudo] + h - 1).max())
        path, n_aux = _fill(months, known, stop, mom_lags, factory, seasonal)
        for k in np.flatnonzero(~published[:stop+1]):
            steps.append((date, months[k], path[k]))
        extra = []
        for j in pseudo:
            part = slice(a[j], a[j]+h)
            value = float(np.expm1(np.log1p(path[part]).sum()))
            extra.append(value)
            details.append((date, j, months[a[j]]-1, months[a[j]+h-1],
                            h-missing[j], missing[j], value))
        train = np.sort(np.r_[real, pseudo])
        mask = missing[train] > 0
        y_aug = np.empty(len(train))
        y_aug[~mask], y_aug[mask] = labels, extra
        value = _fit_one(learner, x, train, y_aug, i, dummy, mask)
    elif compare:
        value = direct
    else:
        value = _fit_one(learner, x, real, labels, i, dummy)
    return i, direct, value, details, steps, n_aux


class CPIBridgeRegressionService(SurveyRegressionService):
    """Календарный expanding OOS. Остальные методы унаследованы без изменений.

    max_missing=None: вернуть все старые строки. 0: строгий OOS.
    1..h: максимум неизвестных месяцев на один восстанавливаемый таргет.
    mom_model="ar" (по умолчанию): AR(mom_lags) + константа.
    "ar_seasonal": также sin/cos месяца; "xgboost": XGBoost предыдущей версии.
    mom_factory(): собственный регрессор с fit/predict, как ранее, с сезонностью.
    """
    def __init__(self, *args, mom_lags=2, max_missing=None, mom_factory=None,
                 mom_model="ar", **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(mom_lags, int) or mom_lags < 1:
            raise ValueError("mom_lags должен быть положительным целым")
        if max_missing is not None and (not isinstance(max_missing, int) or max_missing < 0):
            raise ValueError("max_missing: None или неотрицательное целое")
        self.mom_lags = mom_lags
        self.max_missing = max_missing
        if mom_model not in ("ar", "ar_seasonal", "xgboost"):
            raise ValueError("mom_model: ar, ar_seasonal или xgboost")
        if mom_factory is not None and not callable(mom_factory):
            raise TypeError("mom_factory должна быть функцией без аргументов")
        self.mom_model = "custom" if mom_factory is not None else mom_model
        self.mom_factory = (mom_factory if mom_factory is not None else
                            _xgb_model if mom_model == "xgboost" else _AR)
        self._reset()

    def _reset(self):
        self.last_bridge_audit = pd.DataFrame()
        self.last_pseudo_targets = pd.DataFrame()
        self.last_mom_path = pd.DataFrame()
        self.last_comparison = pd.DataFrame()

    def fit_oos(self, survey, vars, useBaseLearner=False, cutoff_date=None, nMonth=1):
        self._reset()
        if self.datasetCreator.targetVariable != "CPI" or self.max_missing == 0:
            return super().fit_oos(survey, vars, useBaseLearner, cutoff_date, nMonth)
        return self._run(survey, vars, useBaseLearner, cutoff_date, nMonth, False)

    def compare_oos(self, survey, vars, useBaseLearner=False, cutoff_date=None, nMonth=1):
        """Один исходный df и один план OOS для обоих методов."""
        self._reset()
        self._run(survey, vars, useBaseLearner, cutoff_date, nMonth, True)
        return self.last_comparison.copy()

    def _run(self, survey, vars, use_base, cutoff, nMonth, compare):
        creator = self.datasetCreator
        if creator.targetVariable != "CPI" or getattr(creator, "isDelta", False):
            raise ValueError("Восстановление предназначено для CPI в уровнях.")
        if nMonth < 2:
            raise ValueError("Для месячной CPI nMonth=h+1, минимум 2")
        df, x, y, dummy = self._data(survey, vars, nMonth)
        jobs = self._plan(df, cutoff)
        if not jobs:
            raise ValueError(f"Нет OOS для nMonth={nMonth}: "
                             f"{self.last_oos_audit.status.value_counts().to_dict()}")
        h = int(nMonth)-1
        origins = pd.PeriodIndex(df.origin_month, freq="M")
        if (not origins.is_unique or not origins.is_monotonic_increasing or
                not (origins+h == pd.PeriodIndex(df.target_month, freq="M")).all()
                or (df.YT != 0).any()):
            raise ValueError("Требуется календарный CPI: одна строка на месяц, YT=0, конец=t+h.")
        test = np.array([i for i, _ in jobs], dtype=int)
        # Календарь непрерывный, даже если в survey отсутствуют отдельные волны.
        months = pd.period_range(origins[0]+1, origins[test[-1]-1]+h, freq="M")
        starts = origins.asi8 - origins[0].ordinal
        dates = pd.DatetimeIndex(df.D)
        releases = pd.DatetimeIndex([creator._available("CPI", m) for m in months])
        if releases.hasnans or (releases < (months+1).to_timestamp()).any():
            raise ValueError("Некорректный календарь выхода CPI.")
        # Срезаем фактический ряд по последней дате OOS; каждой задаче передаем
        # только доступный ей префикс с маской релизов (включая задержки).
        mom = np.full(len(months), np.nan)
        get_rate = creator.inflationProvider.getAverageCommonYearInflationLastNMonth
        for k in np.flatnonzero(releases <= dates[test[-1]]):
            annual = get_rate((months[k]+1).start_time, 1)
            if annual is None or not np.isfinite(annual) or annual <= -1:
                raise ValueError(f"Нет корректной месячной CPI за {months[k]}")
            mom[k] = np.expm1(np.log1p(annual)/12.)
        learner = self.baseLearner if use_base else self.learner
        limit = h if self.max_missing is None else min(self.max_missing, h)
        pred = np.full(len(df), np.nan)
        direct = pred.copy()
        rows, details, steps = [], [], []
        with parallel_config(backend="loky", n_jobs=self.n_jobs, inner_max_num_threads=1):
            results = Parallel(return_as="generator_unordered")(
                delayed(_step)(learner, x, real, y[real], i, dummy, dates[i],
                               months, starts, h, np.where(releases <= dates[i], mom, np.nan),
                               self.mom_lags, self.mom_factory, self.mom_model != "ar", limit, compare)
                for i, real in jobs)
            for n, (i, base, new, extra, path, count) in enumerate(results, 1):
                direct[i], pred[i] = base, new
                details.extend(extra)
                steps.extend(path)
                rows.append((i, len(extra), len(path), count))
                if self.logger is not None:
                    self.logger.logDebug(f"CPI bridge OOS: {n / len(jobs):.1%}")
        info = pd.DataFrame(rows, columns=["idx","pseudo_n","mom_steps","mom_train_n"])
        audit = self.last_oos_audit.loc[test].join(info.set_index("idx"))
        audit["augmented_train_n"] = audit.train_n + audit.pseudo_n
        self.last_bridge_audit = audit
        self.last_pseudo_targets = pd.DataFrame(
            details, columns=["D","train_idx","origin_month","target_month","known_n",
                              "missing_n","pseudo_y"]).sort_values(["D","train_idx"],ignore_index=True)
        self.last_mom_path = pd.DataFrame(
            steps, columns=["D","month","mom"]).sort_values(["D","month"],ignore_index=True)
        result = self._result(df, test, y, pred[test])
        if compare:
            actual, forecast = result[:2]
            self.last_comparison = pd.DataFrame({
                "actual": actual, "strict": direct[test], "bridge": forecast,
                "real_n": audit.train_n.to_numpy(), "pseudo_n": audit.pseudo_n.to_numpy(),
                "mom_steps": audit.mom_steps.to_numpy()})
            self.last_comparison.index.name = "D"
        return result

    def bridge_snapshot(self):
        """Вызвать до следующего fit*, если требуется сверить пару расчётов."""
        return tuple(frame.copy(deep=True) for frame in (
            self.last_oos_audit, self.last_bridge_audit,
            self.last_pseudo_targets, self.last_mom_path)
            if frame is not None)

    def check_bridge_pair(self, snapshot):
        current = self.bridge_snapshot()
        if len(snapshot) != len(current) or any(
                not a.equals(b) for a, b in zip(snapshot, current)):
            raise ValueError("У модели и базы различаются план OOS или восстановленные "
                             "цели. Проверьте состав строк, лаги, релизы и mom_factory.")

    def compare_llm(self, survey, base_vars, llm_vars, *, nMonth, cutoff_date=None):
        """RMSE в п.п., эффекты в процентах; все четыре прогноза на общих датах."""
        base = self.compare_oos(survey, base_vars, True, cutoff_date, nMonth)
        snapshot = self.bridge_snapshot()
        llm = self.compare_oos(survey, llm_vars, False, cutoff_date, nMonth)
        self.check_bridge_pair(snapshot)
        if (not base.index.equals(llm.index) or
                not base[["actual", "real_n", "pseudo_n"]].equals(
                    llm[["actual", "real_n", "pseudo_n"]])):
            raise ValueError("У базы и LLM разные цели, даты или размеры выборок. "
                             "Сначала выровняйте исходные данные.")
        forecasts = base[["actual","real_n","pseudo_n"]].copy()
        for name, frame in (("base", base), ("llm", llm)):
            for mode in ("strict", "bridge"):
                forecasts[name+"_"+mode] = frame[mode]
        errors = forecasts.iloc[:,3:].rsub(forecasts.actual, axis=0)
        rmse = errors.pow(2).mean().pow(.5)*100
        summary = pd.DataFrame({
            "RMSE_base_pp": [rmse.base_strict, rmse.base_bridge],
            "RMSE_llm_pp": [rmse.llm_strict, rmse.llm_bridge],
        }, index=["strict", "bridge"])
        summary["LLM_gain_pct"] = 100*(1-summary.RMSE_llm_pp /
                                           summary.RMSE_base_pp.replace(0, np.nan))
        for key in ("base", "llm"):
            col = summary["RMSE_"+key+"_pp"]
            summary["bridge_gain_"+key+"_pct"] = 100*(1-col/col.iloc[0]) if col.iloc[0] else np.nan
        return summary, forecasts
