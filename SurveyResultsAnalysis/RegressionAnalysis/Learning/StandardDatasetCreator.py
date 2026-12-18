"""Direct forecasts. The input survey must be the one generated for nMonth."""
from collections import Counter
from functools import lru_cache
import warnings

import numpy as np
import pandas as pd

from Configuration import configuration
from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseDatasetCreator import BaseDatasetCreator


def _month(value):
    if isinstance(value, pd.Period):
        return value.asfreq("M")
    return pd.Timestamp(value).to_period("M")


def _by_date(data, label):
    obj = data.copy(deep=False)
    obj.index = pd.DatetimeIndex(obj.index)
    if obj.index.hasnans or not obj.index.is_unique or obj.index.tz is not None:
        raise ValueError(f"{label}: нужны уникальные локальные даты без NaT и timezone")
    return obj.sort_index()


def _releases(values, name):
    if values is None:
        return None
    out = {}
    for key, value in values.items():
        m, d = _month(key), pd.Timestamp(value)
        if pd.isna(m) or pd.isna(d) or m in out or d.tz is not None:
            raise ValueError(f"{name}: некорректная или повторная запись {key}")
        if name == "CPI" and d < (m + 1).start_time:
            raise ValueError(f"CPI {m}: дата публикации раньше конца месяца")
        out[m] = d
    return out


class StandardDatasetCreator(BaseDatasetCreator):
    """Одна строка на дату прогноза D. h=nMonth-1 в календарных месяцах.

    IE — уровень ожиданий в волне t+h; CPI — накопленный рост за t+1..t+h.
    t — месяц завершения волны (по умолчанию D+7 дней). Для нестандартных
    дат задайте survey['wave_month'] и/или inflationExpectations['wave_month'].
    cpiReleaseDates и ieReleaseDates: dict/Series {месяц: момент доступности}.
    Без календаря используется приближение — начало следующего месяца.
    X_dist_0..X_dist_110 — компоненты распределения на дату опроса D
    в исходном порядке, без преобразования или нормировки.
    """
    def __init__(self, inflationExpectations, inflationProvider, usdrubRateProvider,
                 keyRateProvider, inflationExpectationsProvider, embeddings, distributions,
                 targetVariable: str, isDelta: bool, isDummy: bool,
                 datesToExclude=None, datesToInclude=None, *,
                 cpiReleaseDates=None, ieReleaseDates=None, cpiLastMonth=None,
                 surveyLeadDays=7, requireReleaseDates=False):
        self.inflationExpectations = _by_date(inflationExpectations, "IE")
        self.inflationProvider = inflationProvider
        self.usdrubRateProvider = usdrubRateProvider
        self.keyRateProvider = keyRateProvider
        self.inflationExpectationsProvider = inflationExpectationsProvider
        self.embeddings = embeddings
        self.distributions = distributions
        self.targetVariable, self.isDelta, self.isDummy = targetVariable, isDelta, isDummy
        if targetVariable not in ("IE", "CPI") or (isDelta and targetVariable != "IE"):
            raise ValueError("Поддерживаются IE level/delta и CPI level.")
        self.datesToInclude = self._bounds(datesToInclude)
        self.datesToExclude = self._bounds(datesToExclude)
        self.surveyLeadDays = surveyLeadDays
        self.requireReleaseDates = requireReleaseDates
        self.releases = {"CPI": _releases(cpiReleaseDates, "CPI"),
                         "IE": _releases(ieReleaseDates, "IE")}
        self.cpiLastMonth = None if cpiLastMonth is None else _month(cpiLastMonth)
        self.last_diagnostics = {}

    @staticmethod
    def _bounds(pair):
        return None if pair is None else tuple(pd.Timestamp(v) for v in pair)

    def _available(self, kind, period):
        calendar = self.releases[kind]
        if calendar is None:
            if self.requireReleaseDates:
                raise ValueError(f"Нужен календарь публикаций {kind}")
            return (period + 1).start_time
        if period not in calendar:
            raise ValueError(f"Нет даты публикации {kind} за {period}")
        return calendar[period]

    def _latest(self, kind, t, origin, ie):
        # Не берём факт текущей волны. В случае задержки не склеиваем
        # несмежные месяцы: начало отсчёта сдвигается для всего блока.
        calendar = self.releases[kind]
        if calendar is None:
            return min(t - 1, _month(origin) - 1)
        eligible = [m for m, stamp in calendar.items() if m < t and stamp <= origin]
        if not eligible:
            return None
        result = max(eligible)
        # Не подменяем неизвестную дату публикации более старым месяцем.
        for m in pd.period_range(result + 1, t - 1, freq="M"):
            if kind != "IE" or np.isfinite(ie.get(m, np.nan)):
                self._available(kind, m)
        if kind == "IE" and not np.isfinite(ie.get(t-1, np.nan)):
            return None
        return result

    @staticmethod
    def _waves(data, days):
        if "wave_month" in data:
            periods = pd.PeriodIndex([_month(m) for m in data["wave_month"]], freq="M")
        else:
            periods = (data.index + pd.Timedelta(days=days)).to_period("M")
        if periods.hasnans or not periods.is_unique or not periods.is_monotonic_increasing:
            raise ValueError("Проверьте соответствие волн: задайте столбец wave_month явно.")
        return periods

    def getDataset(self, survey, variables: list[str], nMonth: int = 1):
        if isinstance(nMonth, (bool, np.bool_)) or not isinstance(nMonth, (int, np.integer)) or nMonth < 1:
            raise ValueError("nMonth — положительное целое")
        h = int(nMonth) - 1
        kind = self.targetVariable
        if kind == "CPI" and h == 0:
            raise ValueError("CPI: для одного полного месяца используйте nMonth=2.")
        variables = list(dict.fromkeys(variables))
        names = set(variables)
        if names.intersection({"D", "Y", "YT", "origin_month", "target_month",
                               "target_available_date", "lag_month", "horizon_months"}):
            raise ValueError("Служебные поля или таргет попали в регрессоры.")
        df = self.inflationExpectations
        ie_periods = self._waves(df, 0)
        ie = dict(zip(ie_periods, df["expected_inflation"].astype(float)))
        survey = _by_date(survey, "survey")
        waves = self._waves(survey, self.surveyLeadDays)
        by_wave = dict(zip(waves, survey.index))
        need_cpi = kind == "CPI" or bool(names.intersection({"X21","X22","X23","X24"}))
        need_ie = kind == "IE" or "X51" in names
        needed = (["CPI"] if need_cpi else []) + (["IE"] if need_ie else [])
        missing = [k for k in needed if self.releases[k] is None]
        if missing:
            msg = ("Нет календаря " + ", ".join(missing)
                   + ": доступность условно с 1-го числа следующего месяца; это не проверка real-time.")
            if self.requireReleaseDates:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        limit = self.cpiLastMonth
        if kind == "CPI" and limit is None:
            # Совместимая правая граница старой выборки. Внутри ряда календарь
            # CPI никак не зависит от пропусков опроса. Для иной границы задайте явно.
            limit = max(self.releases["CPI"]) if self.releases["CPI"] else max(ie_periods) - 1

        @lru_cache(None)
        def annual(end, length):
            # Старый провайдер читает length месяцев ПЕРЕД переданной датой.
            val = self.inflationProvider.getAverageCommonYearInflationLastNMonth(
                (end + 1).start_time, length)
            return np.nan if val is None else float(val)

        def metric(d):
            if "exp_median" not in survey or d is None:
                return np.nan
            val = survey.at[d, "exp_median"]
            return np.nan if pd.isna(val) else float(val)

        rows, skipped = [], Counter()
        emb_cols = [(v, int(v.removeprefix("X_emb_"))) for v in variables if v.startswith("X_emb_")]
        dist_cols = []
        for v in variables:
            if v.startswith("X_dist_"):
                index = v.removeprefix("X_dist_")
                if not index.isdecimal() or not 0 <= int(index) < 111:
                    raise ValueError(f"{v}: допустимы признаки X_dist_0..X_dist_110")
                dist_cols.append((v, int(index)))
        for d, t in zip(survey.index, waves):
            if ((self.datesToInclude and not self.datesToInclude[0] <= d <= self.datesToInclude[1])
                    or (self.datesToExclude and self.datesToExclude[0] <= d < self.datesToExclude[1])):
                skipped["date_filter"] += 1
                continue
            end = t + h
            if kind == "IE":
                if not np.isfinite(ie.get(end, np.nan)):
                    skipped["no_IE_target"] += 1
                    continue
                y = ie[end] / 100
                available = self._available("IE", end)
            else:
                if end > limit:
                    skipped["after_CPI_end"] += 1
                    continue
                rate = annual(end, h)
                if not np.isfinite(rate) or rate <= -1:
                    skipped["no_CPI_target"] += 1
                    continue
                y = np.expm1(np.log1p(rate) * (h / 12))
                available = max(self._available("CPI", t + k) for k in range(1, h + 1))
            if available <= d:
                raise ValueError(f"{d}: таргет {end} уже доступен. Проверьте индексы волн.")
            cpi_last = self._latest("CPI", t, d, ie) if need_cpi else None
            ie_last = self._latest("IE", t, d, ie) if need_ie else None
            lag = cpi_last if kind == "CPI" else ie_last
            if lag is None or (need_cpi and cpi_last is None) or (need_ie and ie_last is None):
                skipped["no_published_lag"] += 1
                continue
            row = dict(D=d, origin_month=t, target_month=end, target_available_date=available,
                       horizon_months=h, lag_month=lag, Y=y, YT=0., X3=metric(d),
                       X7=int(self.isDummy and end == pd.Period("2022-03", "M")))
            if self.isDelta:
                # Исходная IE-delta спецификация в п.п., не в долях.
                prev = t - 1
                older = prev - int(nMonth)
                if (lag != prev or not np.isfinite(ie.get(prev, np.nan))
                        or not np.isfinite(ie.get(older, np.nan))
                        or self._available("IE", older) > d):
                    skipped["no_delta_history"] += 1
                    continue
                row.update(Y=ie[end]-ie[prev], YT=ie[prev], X01=ie[prev],
                           X051=ie[prev]-ie[older], X3=metric(d)-metric(by_wave.get(t-int(nMonth))))
            else:
                valid = True
                for k in range(6):
                    col = f"X0{k+1}"
                    if col not in names:
                        continue
                    month = lag - k
                    val = annual(month, 1) if kind == "CPI" else ie.get(month, np.nan)/100
                    if not np.isfinite(val) or self._available(kind, month) > d:
                        valid = False
                        break
                    row[col] = val
                if not valid:
                    skipped["missing_requested_lag"] += 1
                    continue
            if "X3" in names and not np.isfinite(row["X3"]):
                raise ValueError(f"{d}: нет значения X3. Согласуйте выборку базы и Survey.")
            self._extras(row, names, d, cpi_last, ie_last, annual, emb_cols, ie)
            if dist_cols:
                self._add_vector(row, d, self.distributions, dist_cols, "distributions", size=111)
            unknown = names.difference(row)
            if unknown:
                raise KeyError(f"Неподдерживаемые признаки: {sorted(unknown)[:10]}")
            rows.append(row)
        self.last_diagnostics = dict(input_waves=len(survey), accepted=len(rows),
                                     excluded=dict(skipped), assumed_calendars=missing)
        if not rows:
            raise ValueError(f"Нет доступных строк для h={h}: {self.last_diagnostics}")

        result = pd.DataFrame(rows)
        result.to_excel(f'regression_df_{nMonth}.xlsx')
        return result

    def _extras(self, row, names, d, cpi_last, ie_last, annual, emb_cols, ie):
        for key, unit, count in (("X11","Days",1),("X12","Weeks",1),("X13","Weeks",2),
                                 ("X14","Month",1),("X15","Month",3),("X16","Month",6),
                                 ("X17","Month",12)):
            if key in names:
                rate = getattr(self.usdrubRateProvider, f"getRateDifferenceBy{unit}Offset")
                row[key] = rate(d, count)
        for key, length in zip(("X21","X22","X23","X24"), (1,3,6,12)):
            if key in names:
                if any(self._available("CPI", cpi_last-k) > d for k in range(length)):
                    raise ValueError(f"{d}: ещё не опубликован компонент {key}")
                row[key] = annual(cpi_last, length)
        if names.intersection({"X31","X32","X33"}):
            rates = self.keyRateProvider.getKeyRateIncrements(d, 3)
            for i, key in enumerate(("X31","X32","X33")):
                if key in names:
                    row[key] = rates[i] if i < len(rates) else np.nan
        if any(v.startswith(("X41","X42")) for v in names):
            for weeks in (1, 2):
                for j, good in enumerate(configuration.regularMarkerGoods):
                    # Сохраняем пробел в старых именах, например "X41 0".
                    key = f"X4{weeks}{j:2.0f}"
                    if key in names:
                        row[key] = self.inflationProvider.getProductsCommonWeeklyInflationLastNWeeks(
                            d, [good], weeks)[0]
        if "X51" in names:
            # При наличии явного календаря читаем именно доступную волну;
            # без него оставляем исходный as-of провайдер.
            if self.releases["IE"] is None:
                row["X51"] = self.inflationExpectationsProvider.getInflationExpectations(d)
            else:
                row["X51"] = ie.get(ie_last, np.nan) / 100
        if emb_cols:
            self._add_vector(row, d, self.embeddings, emb_cols, "embeddings")

    @staticmethod
    def _add_vector(row, d, source, columns, label, *, size=None):
        """Читаем только запрошенный тип признаков, строго на дату прогноза."""
        if source is None:
            raise ValueError(f"{d}: запрошены признаки {label}, но {label}=None")
        try:
            vector = source.loc[d] if isinstance(source, (pd.Series, pd.DataFrame)) else source[d]
        except KeyError as exc:
            raise KeyError(f"{d}: нет вектора {label} на дату опроса") from exc

        # DataFrame может содержать один столбец со списком на каждую дату.
        if isinstance(source, pd.DataFrame) and isinstance(vector, pd.Series) and len(vector) == 1:
            if isinstance(vector.iloc[0], (list, tuple, np.ndarray, pd.Series)):
                vector = vector.iloc[0]
        arr = np.asarray(vector, dtype=float)
        if arr.ndim != 1 or not np.isfinite(arr).all():
            raise ValueError(f"{d}: нужен один конечный вектор {label}, получено {arr.shape}")
        if size is not None and len(arr) != size:
            raise ValueError(f"{d}: в {label} ожидается {size} значений, получено {len(arr)}")
        for key, i in columns:
            if not 0 <= i < len(arr):
                raise ValueError(f"{d}: нет компоненты {key}, доступно {len(arr)}")
            row[key] = arr[i]
