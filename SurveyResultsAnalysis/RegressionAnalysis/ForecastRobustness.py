"""Парное сравнение ежемесячных OOS-прогнозов на общий горизонт.

r = ForecastRobustness(e_llm, e_base, horizon=nMonth)
dm = r.diebold_mariano_test()                 # Bartlett, L=h-1, HLN, t(T-1)
cw = r.clark_west_test()                      # Bartlett, L=h-1, N(0,1)
dm_old = r.diebold_mariano_test(hac_lags=3, hln=False)
Оба ряда: actual - forecast, одна пара на волну, одинаковый факт.
Один шаг — одна следующая волна OOS, а не календарный месяц.
Для XGBoost p-values приближённые; CW — дополнительная диагностика.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats


def _integer(value, name, lower):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < lower):
        raise ValueError(f"{name} должен быть целым >= {lower}")
    return int(value)


def _periods(idx):
    """Возвращает номера месячных периодов и подписи в порядке исходных строк."""
    if isinstance(idx, pd.PeriodIndex):
        m = idx.asfreq("M")
    elif pd.api.types.is_integer_dtype(idx.dtype):
        x = idx.to_numpy(dtype=np.int64)
        # Для YYYYMM и YYYYMMDD декабрь и январь идут подряд.
        if np.all((x >= 100001) & (x <= 999912)):
            m = pd.to_datetime(x.astype(str), format="%Y%m").to_period("M")
        elif np.all((x >= 10000101) & (x <= 99991231)):
            m = pd.to_datetime(x.astype(str), format="%Y%m%d").to_period("M")
        else:
            return x, x.astype(str)
    else:
        if pd.api.types.is_numeric_dtype(idx.dtype):
            raise TypeError("Используйте DatetimeIndex, PeriodIndex или целые номера месяцев.")
        text = idx.astype(str)
        fmt = None
        for pattern, spec in [(r"\d{1,2}\.\d{1,2}\.\d{4}", "%d.%m.%Y"),
                              (r"\d{6}", "%Y%m"), (r"\d{8}", "%Y%m%d")]:
            if text.str.fullmatch(pattern).all():
                fmt = spec
                break
        dt = pd.DatetimeIndex(pd.to_datetime(idx, format=fmt, errors="raise"))
        if dt.hasnans:
            raise ValueError("В индексе обнаружены пропущенные даты.")
        m = dt.tz_localize(None).to_period("M")
    return m.asi8, m.astype(str)


class ForecastRobustness:
    """Парные ошибки выравниваются по исходным меткам, затем лаги считаются
    по позиции в ряду. Два соседних наблюдения всегда отстоят на один шаг.
    Реальные пропуски волн не заполняются. Исходные метки сохраняются для LOO.
    Даты, периоды и числовые индексы сортируются хронологически, прочие
    метки используют порядок e_llm. Для прежней проверки месячного календаря
    явно передайте strict_calendar=True либо periods (Series месяцев волн).
    """
    def __init__(self, e_llm: pd.Series, e_base: pd.Series, *, horizon: int,
                 periods: pd.Series | None = None, strict_calendar=False):
        self.horizon = _integer(horizon, "horizon", 1)
        if not e_llm.index.is_unique or not e_base.index.is_unique:
            raise ValueError("Индекс каждой серии должен быть уникальным.")
        # Не допускаем незаметного изменения окна оценки.
        if not e_llm.index.sort_values().equals(e_base.index.sort_values()):
            raise ValueError("Разные даты OOS. Согласуйте периоды обеих моделей явно.")
        errors = pd.concat([e_llm.rename("llm"), e_base.rename("base")],
                           axis=1).reindex(e_llm.index).astype(float)
        if len(errors) < 10 or not np.isfinite(errors.to_numpy()).all():
            raise ValueError("Требуется >= 10 пар конечных ошибок без пропусков.")
        idx = errors.index
        if idx.hasnans:
            raise ValueError("Индекс ошибок содержит пропуски (NaT/NaN).")
        if isinstance(idx, (pd.DatetimeIndex, pd.PeriodIndex)) or pd.api.types.is_numeric_dtype(idx.dtype):
            errors = errors.sort_index()
        else:
            # Для DD.MM.YYYY лексикографический порядок неверен.
            text = idx.astype(str)
            if text.str.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}").all():
                dates = pd.to_datetime(text, format="%d.%m.%Y")
                errors = errors.iloc[dates.argsort(kind="stable")]
            elif (text.str.fullmatch(r"\d{4}-\d{2}(-\d{2}([ T].*)?)?").all()
                  or text.str.fullmatch(r"\d{6}|\d{8}").all()
                  or pd.api.types.infer_dtype(idx) in ("date", "datetime")):
                errors = errors.sort_index()
        idx = errors.index
        self.calendar_issues = ()
        if strict_calendar or periods is not None:
            self._check_calendar(idx, periods, strict_calendar)
        self.errors = errors
        self.e_llm, self.e_base = errors["llm"], errors["base"]

    def _check_calendar(self, idx, periods, strict_calendar):
        key = idx
        if periods is not None:
            if not isinstance(periods, pd.Series) or not periods.index.is_unique:
                raise ValueError("periods: нужна Series с уникальным индексом исходных дат.")
            key = pd.Index(periods.reindex(idx))
            if key.hasnans:
                raise ValueError("Не всем датам ошибок соответствует период в periods.")
        months, labels = _periods(key)
        problems = []
        for j in np.flatnonzero(np.diff(months) != 1):
            step = int(months[j+1]) - int(months[j])
            reason = ("две даты в одном месяце" if step == 0 else
                      "нарушен порядок периодов" if step < 0 else
                      f"пропущено месяцев: {step-1}")
            problems.append(f"{idx[j]} [{labels[j]}] -> {idx[j+1]} [{labels[j+1]}]: {reason}")
        self.calendar_issues = tuple(problems)
        if problems:
            msg = (f"h={self.horizon}, T={len(idx)}. Нерегулярный индекс OOS: "
                   + "; ".join(problems)
                   + ". RMSE и LOO доступны. DM, CW и блочный bootstrap пропущены.")
            if strict_calendar:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    def _test(self, kind, hac_lags, hln):
        n, h = len(self.errors), self.horizon
        L = h - 1 if hac_lags is None else _integer(hac_lags, "hac_lags", 0)
        b, a = self.e_base.to_numpy(), self.e_llm.to_numpy()
        with np.errstate(over="raise", invalid="raise"):
            d = b**2 - a**2
            if kind == "cw":
                d = d + (a - b)**2
        scale = float(np.max(np.abs(d))) or 1.0
        z = d / scale
        mean = float(z.mean())
        residual = z - mean
        factor = np.nan if hln else 1.0
        se = raw = stat = p1 = p2 = np.nan
        # Если ряд едва длиннее горизонта, p-values очень ненадёжны.
        # T/h — описание длины окна, НЕ эффективное число наблюдений.
        if self.calendar_issues:
            status = "irregular_calendar"
        elif n <= h:
            status = "insufficient_oos_for_horizon"
        elif L >= n:
            raise ValueError("hac_lags должен быть меньше числа OOS-наблюдений.")
        elif np.ptp(z) <= 32 * np.finfo(float).eps:
            status = "degenerate_loss_differential"
        else:
            # Bartlett HAC для среднего, без дополнительной поправки n/(n-1).
            # Эквивалентно OLS на константе, use_correction=False.
            lrv = residual @ residual
            for k in range(1, L + 1):
                lrv += 2 * (1 - k / (L + 1)) * (residual[k:] @ residual[:-k])
            if not np.isfinite(lrv) or lrv <= 0:
                status = "invalid_hac_variance"
            else:
                se_z = np.sqrt(lrv) / n
                se = float(se_z * scale)
                raw = float(mean / se_z)
                if hln:
                    # HLN использует горизонт h, а не L+1 при ручном выборе L.
                    factor = float(np.sqrt((n - h) * (n - h + 1)) / n)
                stat = raw * factor
                ref = stats.t(df=n - 1) if hln else stats.norm
                p1 = float(ref.sf(stat))
                p2 = float(2 * ref.sf(abs(stat)))
                status = "ok"
        mean_key = "dm_mean_loss_difference" if kind == "dm" else "cw_mean_adjusted_gain"
        return {
            mean_key: mean * scale, f"{kind}_standard_error": se,
            f"{kind}_statistic": stat, "statistic_unadjusted": raw,
            "p_value_one_sided": p1, "p_value_two_sided": p2,
            "hac_lags": L, "horizon": h, "n_obs": n, "n_over_h": n / h,
            "calendar_issues": self.calendar_issues,
            "hln": hln, "hln_factor": factor, "status": status,
            "significant_10pct": bool(p1 < .10),
            "significant_5pct": bool(p1 < .05),
            "significant_1pct": bool(p1 < .01),
        }

    def diebold_mariano_test(self, hac_lags=None, *, hln=True):
        """H1: E[e_base² - e_llm²] > 0. Флаги односторонние.
        dm_standard_error — SE до поправки HLN. При hln=False — нормальное
        приближение. При T<=h тест не выдаёт p-value.
        """
        return self._test("dm", hac_lags, hln)

    def clark_west_test(self, hac_lags=None):
        """H1: E[e_base² - e_llm² + (e_llm-e_base)²] > 0. Без HLN."""
        return self._test("cw", hac_lags, False)

    def leave_one_out_gain(self):
        """
        По очереди исключает каждое наблюдение и пересчитывает:

            gain = 1 - SSE_LLM / SSE_base

        gain > 0:
            LLM лучше baseline.

        Returns
        -------
        results : pd.DataFrame
            gain при исключении каждого наблюдения.

        summary : dict
            Основные статистики устойчивости.
        """

        if not np.any(self.e_base):
            raise ValueError("SSE базы равна нулю.")
        full_gain = (
            1
            - np.sum(self.e_llm ** 2)
            / np.sum(self.e_base ** 2)
        )

        results = []

        for idx in self.errors.index:

            reduced = self.errors.drop(index=idx)

            sse_llm = np.sum(reduced["llm"] ** 2)
            sse_base = np.sum(reduced["base"] ** 2)

            gain = 1 - sse_llm / sse_base if sse_base > 0 else np.nan

            results.append({
                "excluded": idx,
                "gain": gain,
                "gain_percent": gain * 100
            })

        results = pd.DataFrame(results).set_index("excluded")

        summary = {
            "full_gain": full_gain,
            "full_gain_percent": full_gain * 100,

            "loo_mean": results["gain"].mean(),
            "loo_median": results["gain"].median(),

            "loo_min": results["gain"].min(),
            "loo_max": results["gain"].max(),

            "loo_min_percent":
                results["gain_percent"].min(),

            "loo_max_percent":
                results["gain_percent"].max(),

            "share_positive":
                (results["gain"] > 0).mean()
        }

        # Какие наблюдения сильнее всего влияют
        return results, summary

    # ---------------------------------------------------------
    # 2. Moving-block bootstrap
    # ---------------------------------------------------------

    def block_bootstrap_gain(
        self,
        block_size=4,
        n_boot=10_000,
        confidence_level=0.95,
        random_state=42
    ):
        """
        Moving-block bootstrap для:

            gain = 1 - SSE_LLM / SSE_base

        Ошибки LLM и baseline бутстрэпятся ПАРНО,
        сохраняя временную структуру внутри блоков.

        Parameters
        ----------
        block_size : int
            Длина временного блока. Проверьте чувствительность к выбору блока.

        n_boot : int
            Количество bootstrap-итераций.

        confidence_level : float
            Например 0.95.

        random_state : int

        Returns
        -------
        bootstrap_gains : np.ndarray

        summary : dict
        """

        block_size = _integer(block_size, "block_size", 1)
        n_boot = _integer(n_boot, "n_boot", 1)
        if not 0 < confidence_level < 1 or not np.any(self.e_base):
            raise ValueError("Проверьте confidence_level и ненулевую SSE базы.")
        rng = np.random.default_rng(random_state)

        data = self.errors[["llm", "base"]].to_numpy()

        n = len(data)

        if self.calendar_issues:
            actual = 1 - np.sum(data[:, 0] ** 2) / np.sum(data[:, 1] ** 2)
            unavailable = dict.fromkeys(
                ("bootstrap_mean", "bootstrap_median", "ci_lower", "ci_upper",
                 "ci_lower_percent", "ci_upper_percent", "prob_gain_le_zero"), np.nan)
            return np.full(n_boot, np.nan), dict(
                unavailable, original_gain=actual, original_gain_percent=100 * actual,
                block_size=block_size, n_boot=0, status="irregular_calendar",
                calendar_issues=self.calendar_issues)
        if block_size >= n:
            raise ValueError(
                "block_size должен быть меньше длины ряда."
            )

        # исходный эффект
        original_gain = (
            1
            - np.sum(data[:, 0] ** 2)
            / np.sum(data[:, 1] ** 2)
        )

        # все возможные overlapping blocks
        blocks = [
            data[i:i + block_size]
            for i in range(n - block_size + 1)
        ]

        n_blocks_needed = int(
            np.ceil(n / block_size)
        )

        bootstrap_gains = np.empty(n_boot)

        for b in range(n_boot):

            selected = rng.integers(
                0,
                len(blocks),
                size=n_blocks_needed
            )

            sample = np.vstack(
                [blocks[i] for i in selected]
            )

            # обрезаем до исходной длины
            sample = sample[:n]

            e_llm_boot = sample[:, 0]
            e_base_boot = sample[:, 1]

            sse_llm = np.sum(e_llm_boot ** 2)
            sse_base = np.sum(e_base_boot ** 2)

            if sse_base == 0:
                raise ValueError("Нулевая SSE базы в бутстрэп-выборке.")
            bootstrap_gains[b] = (
                1 - sse_llm / sse_base
            )

        alpha = 1 - confidence_level

        lower = np.quantile(
            bootstrap_gains,
            alpha / 2
        )

        upper = np.quantile(
            bootstrap_gains,
            1 - alpha / 2
        )

        # Описательная доля репликаций, не p-value под H0.
        prob_nonpositive = np.mean(
            bootstrap_gains <= 0
        )

        summary = {
            "original_gain": original_gain,
            "original_gain_percent":
                original_gain * 100,

            "bootstrap_mean":
                bootstrap_gains.mean(),

            "bootstrap_median":
                np.median(bootstrap_gains),

            "ci_lower": lower,
            "ci_upper": upper,

            "ci_lower_percent": lower * 100,
            "ci_upper_percent": upper * 100,

            "prob_gain_le_zero":
                prob_nonpositive,

            "block_size": block_size,
            "n_boot": n_boot
        }

        #print(summary)

        return bootstrap_gains, summary

    def print_robustness_report(self, block_size=None, n_boot=10_000,
                                confidence_level=.95, hac_lags=None, *, hln=True):
        """Сводка. LOO и MBB сохраняют исходную метрику SSE gain.
        Интервал RMSE получен монотонным преобразованием границ SSE gain.
        Длина блока по умолчанию max(4,h) — ориентир, а не оптимум.
        """
        dm = self.diebold_mariano_test(hac_lags, hln=hln)
        cw = self.clark_west_test(hac_lags)
        rows, loo = self.leave_one_out_gain()
        n, h = len(rows), self.horizon
        if block_size is None:
            block_size = max(4, h)
        boot = None
        if block_size < n and not self.calendar_issues:
            _, boot = self.block_bootstrap_gain(block_size, n_boot, confidence_level)
            boot["rmse_ci_percent"] = tuple(
                100 * (1 - np.sqrt(1 - boot[k])) for k in ("ci_lower", "ci_upper"))
        if self.e_base.nunique() > 1 and self.e_llm.nunique() > 1:
            corr, corr_p = stats.pearsonr(self.e_base, self.e_llm)
        else:
            corr = corr_p = np.nan
        rmse_gain = 1 - np.sqrt(1 - loo["full_gain"])
        rows["rmse_gain_percent"] = 100 * (1 - np.sqrt(1 - rows["gain"]))
        print(f"OOS: T={n}, h={h}, T/h={n/h:.2f}, HAC lags={dm['hac_lags']}")
        print(f"RMSE gain: {rmse_gain:.2%} | SSE gain: {loo['full_gain']:.2%}")
        print(f"Error correlation: {corr:.3f}")
        print(f"LOO: positive SSE gain in {loo['share_positive']:.1%} of omissions")
        print(f"LOO minimum RMSE gain: {rows['rmse_gain_percent'].min():.2f}%")
        if boot is not None:
            left, right = boot["rmse_ci_percent"]
            print(f"MBB, block={block_size}, {confidence_level:.1%} RMSE gain CI: "
                  f"[{left:.2f}%, {right:.2f}%]")
        else:
            print("MBB skipped: irregular calendar" if self.calendar_issues else "MBB skipped: block_size >= T")
        for label, key, test in [("DM-HLN" if hln else "DM", "dm", dm), ("CW", "cw", cw)]:
            print(f"{label}: {test[key + '_statistic']:.4g}, "
                  f"p(one-sided)={test['p_value_one_sided']:.4g}, "
                  f"p(two-sided)={test['p_value_two_sided']:.4g}, {test['status']}")
        return {
            "rmse_gain": rmse_gain, "error_correlation": corr,
            "error_correlation_pvalue": corr_p,  # обычный Pearson, не HAC
            "loo_results": rows, "loo_summary": loo, "bootstrap_summary": boot,
            "clark_west": cw, "diebold_mariano": dm,
        }
