"""Парное сравнение ежемесячных OOS-прогнозов на общий горизонт.

r = ForecastRobustness(e_llm, e_base, horizon=nMonth)
dm = r.diebold_mariano_test()                 # Bartlett, L=h-1, HLN, t(T-1)
cw = r.clark_west_test()                      # Bartlett, L=h-1, N(0,1)
dm_old = r.diebold_mariano_test(hac_lags=3, hln=False)
Дополнительно после fit_oos обеих моделей, внутри process_one_j:
report = r.save_time_report("ForecastingResults/chrono_cbr", service=surveyRegressionService,
                            title="ИО · Chrono CBR", scale=100, unit="п.п.")
# scale=100: ошибки в долях. Уже в п.п. → scale=1.
# Для IE: horizon = curNMonth (1 = неделя, 13 = 12 месяцев + неделя).
# service использует last_oos_audit: D → target_month. Без service/target_month
# группировка идёт по датам индекса, без догадок о горизонте или дате вопроса.
# Только экспорт использует matplotlib, openpyxl и Pillow. Старые методы не меняются.
Оба ряда: actual - forecast, одна пара на волну, одинаковый факт.
Один шаг — одна следующая волна OOS, а не календарный месяц.
Для XGBoost p-values приближённые; CW — дополнительная диагностика.
"""
import warnings
from pathlib import Path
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

    @staticmethod
    def target_months_from_audit(service):
        """Снимок календаря из последнего _plan; вызывать внутри того же joblib worker."""
        audit = getattr(service, "last_oos_audit", None)
        if audit is None or not {"D", "target_month"}.issubset(audit.columns):
            raise ValueError("Нет last_oos_audit с D и target_month. Передайте target_month явно.")
        if "status" in audit:
            audit = audit.loc[audit["status"] == "test"]
        return audit.set_index("D", verify_integrity=True)["target_month"].copy()

    def cumulative_loss_difference(self, *, target_month=None, service=None, scale=1.0):
        """По каждой дате: ошибки, квадраты, накопленные SSE и разность SSE базы и LLM.
        target_month — Series: индекс = исходная метка OOS, значение = месяц цели.
        Можно вместо неё передать service с last_oos_audit. Без обоих аргументов
        календарь берётся из индекса, который обычно означает дату прогноза D.
        scale=100 переводит ошибки из долей в п.п. до возведения в квадрат.
        """
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("scale должен быть положительным и конечным.")
        if service is not None:
            if target_month is not None:
                raise ValueError("Укажите либо service, либо target_month.")
            target_month = self.target_months_from_audit(service)
        idx = self.errors.index
        key = idx
        if target_month is not None:
            if not isinstance(target_month, pd.Series) or not target_month.index.is_unique:
                raise ValueError("target_month: нужна Series с уникальным индексом дат выпуска.")
            key = pd.Index(target_month.reindex(idx))
        if key.hasnans:
            raise ValueError("Нет даты для части ошибок: проверьте соответствие D и target_month.")
        if not isinstance(key, (pd.PeriodIndex, pd.DatetimeIndex)):
            text = key.astype(str)
            if not text.str.fullmatch(
                    r"(?:\d{4}-\d{2}(?:-\d{2}(?:[ T].*)?)?|\d{1,2}\.\d{1,2}\.\d{4}|\d{6}|\d{8})"
            ).all():
                raise ValueError("Для анализа по годам нужны даты. Для номеров волн задайте "
                                 "target_month=pd.Series(месяцы, index=e_llm.index).")
        _, labels = _periods(key)
        months = pd.PeriodIndex(labels, freq="M")
        if months.hasnans:
            raise ValueError("Пропущен месяц наблюдения.")
        if target_month is not None and not months.is_monotonic_increasing:
            raise ValueError("Месяцы целей не соответствуют порядку OOS. Проверьте target_month.")
        data = pd.DataFrame({
            "oos_label": idx.astype(str), "month": months.astype(str), "year": months.year,
            "e_base": self.e_base.to_numpy() * scale, "e_llm": self.e_llm.to_numpy() * scale,
        }).sort_values("month", kind="stable", ignore_index=True)
        with np.errstate(over="raise", invalid="raise"):
            for key in ("base", "llm"):
                data["se_" + key] = data["e_" + key] ** 2
                data["cum_sse_" + key] = data["se_" + key].cumsum()
            data["delta_sse"] = data["se_base"] - data["se_llm"]
            data["cum_delta_sse"] = data["delta_sse"].cumsum()
        data.attrs["calendar"] = "target_month" if target_month is not None else "index"
        return data

    @staticmethod
    def _year_stats(data):
        """Оценка на уже полученных прогнозах, без повторного обучения."""
        def metrics(df):
            if df.empty:
                return np.nan, np.nan, np.nan, np.nan
            base, llm = np.sqrt(df["se_base"].mean()), np.sqrt(df["se_llm"].mean())
            if base == 0:
                return base, llm, np.nan, np.nan
            return base, llm, 1 - llm/base, 1 - (llm/base)**2

        base, llm, full, sse = metrics(data)
        if base == 0:
            raise ValueError("SSE базы равна нулю: относительный выигрыш не определён.")
        rows = []
        for year, part in data.groupby("year", sort=True):
            other = data.loc[data["year"] != year]
            b, l, gain, sse_gain = metrics(other)
            _, _, annual, _ = metrics(part)
            rows.append(dict(
                excluded_year=int(year), n_excluded=len(part), n_kept=len(other),
                rmse_base=b, rmse_llm=l, rmse_gain=gain, rmse_gain_percent=100*gain,
                sse_gain=sse_gain, sse_gain_percent=100*sse_gain,
                impact_pp=100*(full-gain), year_delta_sse=part["delta_sse"].sum(),
                year_only_gain_percent=100*annual,
                status="no_remaining_data" if other.empty else "zero_base" if b == 0 else "ok",
            ))
        years = pd.DataFrame(rows).set_index("excluded_year")
        g = years["rmse_gain"].dropna()
        worst = int(g.idxmin()) if len(g) else None
        summary = dict(
            calendar=data.attrs["calendar"], n_obs=len(data), n_years=len(years),
            full_rmse_base=base, full_rmse_llm=llm, full_rmse_gain=full,
            full_rmse_gain_percent=100*full, full_sse_gain=sse,
            total_delta_sse=data["delta_sse"].sum(),
            n_valid=len(g), n_positive=int((g > 0).sum()),
            share_positive=(g > 0).mean() if len(g) else np.nan,
            worst_excluded_year=worst, loyo_min_rmse_gain=g.min(),
            loyo_min_rmse_gain_percent=100*g.min(), loyo_max_rmse_gain_percent=100*g.max(),
            loyo_median_rmse_gain_percent=100*g.median(),
        )
        return years, summary

    def leave_one_year_out_gain(self, *, target_month=None, service=None, scale=1.0):
        """Возвращает (таблица, сводка). Исключает из оценки все точки одного года.
        Включает неполные годы. n_excluded — число реально исключённых прогнозов.
        Положительный impact_pp: без этого года общий RMSE Gain уменьшается.
        year_delta_sse и year_only_gain_percent относятся ТОЛЬКО к исключённому году.
        Неприменимые исключения не входят в знаменатель share_positive.
        """
        return self._year_stats(self.cumulative_loss_difference(
            target_month=target_month, service=service, scale=scale))

    def plot_cumulative_loss_difference(self, *, target_month=None, service=None,
                                        scale=1.0, unit="", title=None, path=None):
        """Рисует график и возвращает matplotlib Figure; path необязателен."""
        data = self.cumulative_loss_difference(target_month=target_month, service=service, scale=scale)
        years, stats = self._year_stats(data)
        fig = self._time_figure(data, years, stats, title, unit)
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=160)
        return fig

    def _time_figure(self, data, years, summary, title, unit):
        from matplotlib.figure import Figure
        from matplotlib.dates import DateFormatter, YearLocator, MonthLocator
        from matplotlib.ticker import FuncFormatter, MaxNLocator
        from textwrap import fill
        ink, gray, green, red, grid = "#162F46", "#49647A", "#007B69", "#B44333", "#DCE5EB"
        target = summary["calendar"] == "target_month"
        caption = "Месяц цели" if target else "Месяц по индексу ошибок"
        title = fill(title or "Сравнение прогнозов", 78)
        extra = 0.33 * title.count("\n")
        fig = Figure(figsize=(11.5, 7.7 + extra), facecolor="white")
        height = fig.get_figheight()
        def txt(y, text, size, color=ink, bold=False):
            fig.text(.08, y/height, text, fontsize=size, color=color,
                     weight="bold" if bold else "normal", va="top")
        txt(7.48+extra, title, 16, bold=True)
        txt(7.08, f"{caption}: {data.month.iloc[0]} — {data.month.iloc[-1]}    |    "
            f"N = {len(data)}    |    h = {self.horizon}    |    "
            f"RMSE Gain: {summary['full_rmse_gain_percent']:+.2f}%", 11, gray)
        top = fig.add_axes([.08, 3.94/height, .89, 2.28/height])
        bottom = fig.add_axes([.08, .96/height, .89, 1.94/height])
        txt(6.65, "Накопленная разность квадратов ошибок" + (f", ({unit})²" if unit else ""),
            12, bold=True)
        txt(3.32, "RMSE Gain без указанного года, %", 12, bold=True)
        for ax in (top, bottom):
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0, colors=gray, labelsize=9, pad=6)
            ax.grid(axis="y", color=grid, lw=.8)
            ax.set_axisbelow(True)
            ax.axhline(0, color=gray, lw=1, zorder=2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        x = pd.to_datetime(data.month, format="%Y-%m")
        y = data.cum_delta_sse.to_numpy()
        top.plot(x, y, color=ink, lw=1.8, zorder=3)
        top.scatter(x, y, color=ink, s=6, zorder=3)
        for above, color in [(y>=0, green), (y<=0, red)]:
            top.fill_between(x, y, 0, where=above, interpolate=True, color=color, alpha=.16)
        top.scatter(x.iloc[-1], y[-1], color=green if y[-1]>=0 else red, s=33, zorder=4)
        top.margins(x=.02, y=.12)
        span = (x.iloc[-1]-x.iloc[0]).days
        if span >= 730:
            top.xaxis.set_major_locator(YearLocator(max(1, int(np.ceil(span/365.25/14)))))
            top.xaxis.set_major_formatter(DateFormatter("%Y"))
        else:
            top.xaxis.set_major_locator(MonthLocator(interval=max(1, int(np.ceil(span/365.25)))))
            top.xaxis.set_major_formatter(DateFormatter("%m.%y"))
        top.grid(axis="x", color=grid, lw=.5)
        top.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.4g}"))
        values = years.rmse_gain_percent.to_numpy()
        ticks = np.arange(len(years))
        bottom.bar(ticks, values, width=.66, color=[green if v>=0 else red for v in values])
        bottom.set_xticks(ticks, [str(y) for y in years.index], rotation=45 if len(years)>16 else 0)
        bottom.margins(x=.025, y=.28)
        bottom.axhline(summary["full_rmse_gain_percent"], color=ink, ls="--", lw=1.2)
        for tick, val in zip(ticks, values):
            if not np.isfinite(val) or len(years)<=16:
                bottom.annotate(f"{val:+.1f}" if np.isfinite(val) else "н/д",
                                (tick, val if np.isfinite(val) else 0), xytext=(0, -5 if val<0 else 5),
                                textcoords="offset points", ha="center",
                                va="top" if val<0 else "bottom", fontsize=9, color=ink,
                                bbox=dict(facecolor="white", edgecolor="none", pad=.4, alpha=.9))
        txt(.47, "Верх: рост линии — меньше ошибка у модели с LLM; снижение — у базы. Ноль означает равенство накопленных потерь.", 9, gray)
        txt(.26, "Низ: пунктир — выигрыш на всей выборке. Год исключается только из оценки, без переобучения.", 9, gray)
        return fig

    def save_time_report(self, output_dir, *, target_month=None, service=None,
                         scale=1.0, unit="", title=None):
        """Сохраняет XLSX и PNG. Для каждого вызова создаёт отдельную подпапку.
        Возвращает словарь с путями, сводкой и обеими таблицами в памяти.
        Используйте отдельный output_dir или title для каждого эксперимента.
        """
        from tempfile import mkdtemp
        from io import BytesIO
        from openpyxl.drawing.image import Image
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
        data = self.cumulative_loss_difference(target_month=target_month, service=service, scale=scale)
        years, summary = self._year_stats(data)
        title = title or "Сравнение прогнозов"
        summary.update(title=title, horizon=self.horizon, scale=scale, unit=unit)
        fig = self._time_figure(data, years, summary, title, unit)
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=160)
        fig.clear()
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix=f"h{self.horizon:02d}_", dir=root))
        png, book = folder / "time.png", folder / "time.xlsx"
        png.write_bytes(buffer.getvalue())
        with pd.ExcelWriter(book, engine="openpyxl") as writer:
            pd.DataFrame([summary]).T.rename_axis("metric").reset_index().rename(
                columns={0:"value"}).to_excel(writer, sheet_name="Summary", index=False)
            years.to_excel(writer, sheet_name="LOYO")
            data.to_excel(writer, sheet_name="Errors", index=False)
            for ws in writer.sheets.values():
                ws.freeze_panes = "B2"
                ws.sheet_view.showGridLines = False
                if ws.title != "Summary":
                    ws.auto_filter.ref = ws.dimensions
                for j, col in enumerate(ws.columns, 1):
                    header = col[0]
                    header.fill = PatternFill("solid", fgColor="16354F")
                    header.font = Font(color="FFFFFF", bold=True)
                    ws.column_dimensions[get_column_letter(j)].width = min(
                        65, max(16, len(str(header.value))+5, max(len(str(c.value)) for c in col)+2))
                    for c in col[1:]:
                        key = ws.cell(c.row, 1).value if ws.title=="Summary" else header.value
                        if isinstance(c.value, float):
                            c.number_format = "0.000000" if abs(c.value)>=0.0001 else "0.0000E+00"
                            if str(key).endswith("_percent") or key=="impact_pp":
                                c.number_format = '+0.00;-0.00;0.00'
                            if key in ("rmse_gain_percent", "year_delta_sse", "cum_delta_sse") and c.value:
                                c.fill = PatternFill("solid", fgColor="DCF2EB" if c.value>0 else "FBE4DF")
            ws = writer.sheets["Summary"]
            ws["D1"] = "Как читать таблицы"
            ws["D1"].font = Font(bold=True, color="16354F")
            ws.column_dimensions["D"].width = 105
            for i, line in enumerate([
                "LOYO: год убирается только из оценки. Уже построенные прогнозы не меняются.",
                "excluded_year — исключённый год. n_excluded / n_kept — сколько прогнозов исключено / осталось.",
                "rmse_base, rmse_llm и rmse_gain_percent считаются на остальных годах.",
                "impact_pp = полный RMSE Gain минус RMSE Gain без года, в процентных пунктах.",
                "year_only_gain_percent — RMSE Gain только в этом году; year_delta_sse — вклад года в общую сумму.",
                "Errors: oos_label — исходная метка. month — месяц цели при calendar=target_month, иначе месяц индекса.",
                "delta_sse = e_base² − e_llm². cum_delta_sse — накопленная сумма. Рост означает перевес LLM.",
                "Суффикс _percent означает проценты, остальные gain и share_positive — доли.",
                "Неполные годы включены. Пропуски не заполняются. Невычислимый выигрыш оставлен пустым.",
                "worst_excluded_year — год, без которого RMSE Gain минимален.",
            ], 2):
                ws.cell(i, 4, line)
            chart = writer.book.create_sheet("Chart")
            chart.sheet_view.showGridLines = False
            img = Image(buffer)
            img.width, img.height = 1100, round(img.height * 1100/img.width)
            chart.add_image(img, "B2")
        return dict(summary=summary, yearly=years, cumulative=data, xlsx=book, png=png)
