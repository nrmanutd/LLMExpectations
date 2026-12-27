"""Direct forecasts. The input survey must be the one generated for nMonth."""
from collections import Counter
from functools import lru_cache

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
    """Прямой прогноз с датой опроса survey_date и датой выпуска D.

    IE: D = опрос, цель — волна t + (nMonth - 1).
    CPI: по умолчанию D = первое число после опроса, цель — накопленная
    инфляция за nMonth - 1 полных месяцев с месяца D включительно.
    Даты — локальные, без часового пояса. См. README.md.

    shuffleHardData=False: обычная выборка. True: общая случайная перестановка
    строк блока _extras. "reverse": первая дата меняется с последней и т.д.
    Оба режима используют весь отобранный период, включая будущее: только
    для placebo. При одинаковом наборе дат и seed перестановка воспроизводима.

    shuffleY=True: после отбора строк для данного горизонта переставляется
    только Y по всей выборке, до разбиения OOS. Не меняет лаги, YT или даты.
    Для базы и модели с LLM используйте одинаковые даты и shuffleSeed.

    shuffleY="circular": сдвиг Y вправо по кольцу после всех фильтров.
    yShift=None — случайный допустимый сдвиг по shuffleSeed; иначе задайте
    конкретное число строк из allowed_y_shifts(df). Для ИО в уровнях
    исключаем сдвиги, где хотя бы одна цель совпадёт по месяцу с её лагом.
    Оба вида перестановки — глобальные диагностические эксперименты.
    """
    def __init__(self, inflationExpectations, inflationProvider, usdrubRateProvider,
                 keyRateProvider, inflationExpectationsProvider, embeddings, distributions,
                 targetVariable: str, isDelta: bool, isDummy: bool,
                 datesToExclude=None, datesToInclude=None, *,
                 cpiReleaseDates=None, ieReleaseDates=None, cpiLastMonth=None,
                 surveyLeadDays=7, requireReleaseDates=False,
                 cpiMode="month_start", cpiFeatureScale="annualized",
                 cpiDuplicatePolicy="latest", cpiMonthAnchor="survey",
                 shuffleHardData: bool | str = False, shuffleSeed: int = 42,
                 shuffleY: bool | str = False, yShift: int | None = None):
        if not isinstance(shuffleHardData, (bool, np.bool_)) and not (
                isinstance(shuffleHardData, str) and shuffleHardData == "reverse"):
            raise ValueError('shuffleHardData: False, True или "reverse"')
        if (isinstance(shuffleSeed, (bool, np.bool_))
                or not isinstance(shuffleSeed, (int, np.integer)) or shuffleSeed < 0):
            raise ValueError("shuffleSeed должен быть целым >= 0")
        if isinstance(shuffleY, (bool, np.bool_)):
            shuffleY = bool(shuffleY)
        elif not isinstance(shuffleY, str) or shuffleY != "circular":
            raise ValueError('shuffleY: True, False или "circular"')
        if yShift is not None:
            if (shuffleY != "circular" or isinstance(yShift, (bool, np.bool_))
                    or not isinstance(yShift, (int, np.integer)) or yShift < 1):
                raise ValueError('yShift — целое число > 0 только для shuffleY="circular"')
            yShift = int(yShift)
        self.shuffleY = shuffleY
        self.yShift = yShift
        self.shuffleHardData = shuffleHardData
        self.shuffleSeed = int(shuffleSeed)
        if cpiDuplicatePolicy not in ("latest", "error"):
            raise ValueError("cpiDuplicatePolicy: latest или error")
        if cpiMonthAnchor not in ("survey", "wave"):
            raise ValueError("cpiMonthAnchor: survey или wave")
        self.cpiDuplicatePolicy = cpiDuplicatePolicy
        self.cpiMonthAnchor = cpiMonthAnchor
        self.last_origin_audit = pd.DataFrame()
        if cpiMode not in ("month_start", "sync", "survey"):
            raise ValueError("cpiMode: month_start, sync или survey")
        if cpiFeatureScale not in ("annualized", "period"):
            raise ValueError("cpiFeatureScale: annualized или period")
        if not isinstance(surveyLeadDays, (int, np.integer)) or surveyLeadDays < 0:
            raise ValueError("surveyLeadDays должен быть целым >= 0")
        self.cpiMode, self.cpiFeatureScale = cpiMode, cpiFeatureScale
        self.inflationExpectations = (None if inflationExpectations is None else
                                      _by_date(inflationExpectations, "IE"))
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

    def diagnose_origins(self, survey):
        """Привязка опросов до фильтров и обучения. Работает и при строгой политике."""
        survey = _by_date(survey, "survey")
        dates = survey.index
        if self.targetVariable == "IE" or self.cpiMode == "survey":
            periods = self._waves(survey, self.surveyLeadDays)
            issued = dates
        elif self.cpiMode == "sync":
            invalid = dates[~(dates.is_month_start | dates.is_month_end)]
            if len(invalid):
                raise ValueError(f"sync: {invalid[0]} не является границей месяца")
            # Прогноз формируется в начале месяца, не после событий этого дня.
            periods = pd.PeriodIndex(
                [_month(s)-int(s.is_month_start) for s in dates], freq="M")
            issued = (periods + 1).to_timestamp()
        else:
            periods = (dates.to_period("M") if self.cpiMonthAnchor == "survey"
                       else self._wave_labels(survey, self.surveyLeadDays))
            issued = (periods + 1).to_timestamp()
        if periods.hasnans or not periods.is_monotonic_increasing:
            raise ValueError("Месяцы волн должны быть упорядочены, без NaT.")
        if (dates > issued).any():
            bad = np.flatnonzero(dates > issued)[0]
            raise ValueError(f"Опрос {dates[bad]} позже прогноза {issued[bad]}. "
                             "Проверьте wave_month и время опроса.")
        audit = pd.DataFrame({"survey_date": dates, "D": issued, "origin_month": periods})
        audit["llm_age_days"] = (issued - dates).days
        audit["candidates"] = audit.groupby("D")["survey_date"].transform("size")
        audit["chosen_date"] = audit.groupby("D")["survey_date"].transform("max")
        audit["selected"] = audit.survey_date == audit.chosen_date
        return audit

    def _origins(self, survey):
        """Выбор не зависит от цели, горизонта, значений LLM или порядка строк."""
        audit = self.diagnose_origins(survey)
        self.last_origin_audit = audit
        collisions = audit[audit.candidates > 1]
        if not collisions.empty and self.cpiDuplicatePolicy == "error":
            detail = "; ".join(
                f"{d:%Y-%m-%d} <- {', '.join(str(s) for s in group.survey_date)}"
                for d, group in collisions.groupby("D"))
            raise ValueError("Несколько опросов на прогноз CPI: " + detail)
        keep = audit.loc[audit.selected, ["survey_date", "D", "origin_month"]]
        return list(keep.itertuples(index=False, name=None))

    @staticmethod
    def _latest_cpi(before, d, release):
        if release is None:
            return min(before, _month(d)) - 1
        candidates = [m for m, stamp in release.items() if m < before and stamp <= d]
        if not candidates:
            return None
        last = max(candidates)
        for m in pd.period_range(last + 1, before - 1, freq="M"):
            if m not in release:
                raise ValueError(f"Нет даты публикации CPI за {m}")
        return last

    @staticmethod
    def _wave_labels(data, days):
        if "wave_month" in data:
            periods = pd.PeriodIndex([_month(m) for m in data["wave_month"]], freq="M")
        else:
            periods = (data.index + pd.Timedelta(days=days)).to_period("M")
        return periods

    @staticmethod
    def _waves(data, days):
        periods = StandardDatasetCreator._wave_labels(data, days)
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
        if any(not col.startswith("X") for col in names):
            raise ValueError("В регрессорах допустимы только X-признаки")
        survey = _by_date(survey, "survey")
        origins = self._origins(survey)
        by_wave = {t: s for s, d, t in origins}
        need_cpi = kind == "CPI" or bool(names.intersection({"X21","X22","X23","X24"}))
        need_ie = kind == "IE" or "X51" in names
        ie, field_end = {}, {}
        if need_ie:
            df = self.inflationExpectations
            if df is None or "expected_inflation" not in df:
                raise ValueError("Для IE и X51 нужна таблица inflationExpectations")
            ie_periods = self._waves(df, 0)
            ie = dict(zip(ie_periods, df["expected_inflation"].astype(float)))
            field_end = dict(zip(ie_periods, df.index))
            if self.releases["IE"] is None and (kind == "IE" or self.cpiMode != "sync"):
                # В sync опросы CPI не связаны с фактическими волнами ИО.
                lead = pd.Timedelta(days=self.surveyLeadDays)
                # X51 следует календарю ИО, а не выбранной для CPI строке.
                # Если на одну волну приходится несколько срезов, не угадываем
                # дату окончания по её срезам: используем индекс фактической ИО.
                waves = self._wave_labels(survey, self.surveyLeadDays)
                repeated = waves.duplicated(keep=False)
                for s, wave, dup in zip(survey.index, waves, repeated):
                    if dup:
                        continue
                    field_end[wave] = s + lead
        needed = (["CPI"] if need_cpi else []) + (["IE"] if need_ie else [])
        missing = [k for k in needed if self.releases[k] is None]
        if missing and self.requireReleaseDates:
            raise ValueError("Нужен календарь публикаций: " + ", ".join(missing))

        def released(series, month):
            calendar = self.releases[series]
            if calendar is None:
                if series == "CPI":
                    return (month + 1).start_time
                calendar = field_end
            if month not in calendar:
                raise ValueError(f"Нет даты публикации {series} за {month}")
            return calendar[month]

        def latest_ie(before, d):
            # Для IE не заменяем отсутствующий лаг более старой волной.
            if kind == "IE":
                m = before - 1
                while np.isfinite(ie.get(m, np.nan)):
                    if released("IE", m) <= d:
                        return m
                    m -= 1
                return None
            # X51 для CPI: последняя известная волна, даже при пропусках.
            return next((m for m in reversed(ie) if m < before
                         and np.isfinite(ie[m]) and released("IE", m) <= d), None)

        limit = self.cpiLastMonth
        if limit is None and self.releases["CPI"]:
            limit = max(self.releases["CPI"])

        @lru_cache(None)
        def annual(end, length):
            # Старый провайдер читает length месяцев ПЕРЕД переданной датой.
            val = self.inflationProvider.getAverageCommonYearInflationLastNMonth(
                (end + 1).start_time, length)
            return np.nan if val is None else float(val)

        def feature(end, length):
            rate = annual(end, length)
            if self.cpiFeatureScale == "annualized":
                return rate
            return np.expm1(np.log1p(rate) * (length / 12)) if rate > -1 else np.nan

        def metric(d):
            if "exp_median" not in survey or d is None:
                return np.nan
            val = survey.at[d, "exp_median"]
            return np.nan if pd.isna(val) else float(val)

        rows, skipped = [], Counter()
        hard_columns = ()
        if len(survey) > len(origins):
            skipped["superseded_CPI_survey"] = len(survey) - len(origins)
        emb_cols = [(v, int(v.removeprefix("X_emb_"))) for v in variables if v.startswith("X_emb_")]
        dist_cols = []
        for v in variables:
            if v.startswith("X_dist_"):
                index = v.removeprefix("X_dist_")
                if not index.isdecimal() or not 0 <= int(index) < 111:
                    raise ValueError(f"{v}: допустимы признаки X_dist_0..X_dist_110")
                dist_cols.append((v, int(index)))
        for s, d, t in origins:
            if s > d:
                raise ValueError(f"Дата LLM {s} позже даты прогноза {d}")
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
                available = released("IE", end)
            else:
                if limit is not None and end > limit:
                    skipped["after_CPI_end"] += 1
                    continue
                rate = annual(end, h)
                if not np.isfinite(rate) or rate <= -1:
                    skipped["no_CPI_target"] += 1
                    continue
                y = np.expm1(np.log1p(rate) * (h / 12))
                available = max(released("CPI", t + k) for k in range(1, h + 1))
            if available <= d:
                raise ValueError(f"{d}: таргет {end} уже доступен. Проверьте индексы волн.")
            before = t + 1 if kind == "CPI" and self.cpiMode != "survey" else t
            cpi_last = self._latest_cpi(before, d, self.releases["CPI"]) if need_cpi else None
            ie_last = latest_ie(before, d) if need_ie else None
            lag = cpi_last if kind == "CPI" else ie_last
            if lag is None or (need_cpi and cpi_last is None) or (need_ie and ie_last is None):
                skipped["no_published_lag"] += 1
                continue
            row = dict(D=d, forecast_date=d, survey_date=s, llm_age_days=(d - s).days,
                       origin_month=t, target_start_month=end if kind == "IE" else t+1,
                       target_month=end, target_available_date=available,
                       horizon_months=h, lag_month=lag, cpi_lag_month=cpi_last,
                       ie_lag_month=ie_last, Y=y, YT=0., X3=metric(s),
                       X7=int(self.isDummy and end == pd.Period("2022-03", "M")))
            if self.isDelta:
                # Исходная IE-delta спецификация в п.п., не в долях.
                prev = t - 1
                older = prev - int(nMonth)
                if (lag != prev or not np.isfinite(ie.get(prev, np.nan))
                        or not np.isfinite(ie.get(older, np.nan))
                        or released("IE", older) > d):
                    skipped["no_delta_history"] += 1
                    continue
                row.update(Y=ie[end]-ie[prev], YT=ie[prev], X01=ie[prev],
                           X051=ie[prev]-ie[older], X3=metric(s)-metric(by_wave.get(t-int(nMonth))))
                row.update(source_X01_month=prev, source_X01_available=released("IE", prev),
                           source_X051_from=older, source_X051_to=prev,
                           source_X051_available=max(released("IE", older), released("IE", prev)),
                           source_X3_previous_date=by_wave.get(t-int(nMonth)))
            else:
                valid = True
                for k in range(6):
                    col = f"X0{k+1}"
                    if col not in names:
                        continue
                    month = lag - k
                    val = feature(month, 1) if kind == "CPI" else ie.get(month, np.nan)/100
                    if not np.isfinite(val) or released(kind, month) > d:
                        valid = False
                        break
                    row[col] = val
                    row["source_" + col + "_month"] = month
                    row["source_" + col + "_available"] = released(kind, month)
                if not valid:
                    skipped["missing_requested_lag"] += 1
                    continue
            if "X3" in names and self.isDelta and t-int(nMonth) not in by_wave:
                skipped["no_delta_survey_history"] += 1
                continue
            if "X3" in names and not np.isfinite(row["X3"]):
                raise ValueError(f"{d}: нет значения X3. Согласуйте выборку базы и Survey.")
            # Переставляем только то, что создаёт _extras, включая source_X*.
            # Лаги, X7, Survey и векторы LLM формируются отдельно.
            extras = {}
            self._extras(extras, names, d, cpi_last, ie_last, feature, released, ie)
            if not rows:
                hard_columns = tuple(extras)
            row.update(extras)
            if emb_cols:
                self._add_vector(row, s, self.embeddings, emb_cols, "embeddings")
            if dist_cols:
                self._add_vector(row, s, self.distributions, dist_cols, "distributions", size=111)
            unknown = names.difference(row)
            if unknown:
                raise KeyError(f"Неподдерживаемые признаки: {sorted(unknown)[:10]}")
            rows.append(row)
        self.last_diagnostics = dict(input_waves=len(survey), accepted=len(rows),
                                     excluded=dict(skipped), assumed_calendars=missing)
        if not rows:
            raise ValueError(f"Нет доступных строк для h={h}: {self.last_diagnostics}")

        df = pd.DataFrame(rows)
        if self.shuffleHardData:
            self._shuffle_hard_data(df, hard_columns)
        if self.shuffleY:
            # Свой поток для Y: даже при shuffleHardData=True перестановки
            # не привязаны друг к другу. При повторном вызове для базы
            # тот же seed воспроизводит тот же порядок на тех же датах.
            rng = np.random.default_rng([self.shuffleSeed, 1])
            if self.shuffleY == "circular":
                choices = self.allowed_y_shifts(df)
                if not choices:
                    raise ValueError("Нет допустимых ненулевых сдвигов Y для этой выборки.")
                shift = self.yShift if self.yShift is not None else int(rng.choice(choices))
                if shift not in choices:
                    raise ValueError(f"Сдвиг {shift} вне диапазона или совмещает Y с лагом. "
                                     "Выберите одно из значений allowed_y_shifts(df).")
                df["Y"] = np.roll(df["Y"].to_numpy(), shift)
                self.last_diagnostics.update(
                    shuffle_y_mode="circular", y_shift=shift, n_allowed_shifts=len(choices))
            else:
                df["Y"] = rng.permutation(df["Y"].to_numpy())
            self.last_diagnostics.update(shuffle_y=True, shuffle_y_seed=self.shuffleSeed)
        return df

    def allowed_y_shifts(self, df: pd.DataFrame) -> list[int]:
        """Сдвиги вправо на 1..N-1 строк, без прямого совпадения Y и лага ИО.

        Для y[i] = original_y[(i - shift) % N] запрещаем shift = (i - j) % N,
        если месяц цели строки j служит лагом в строке i. Даты и исходные
        значения X не сдвигаются. В режиме delta меняется только дельта Y.
        """
        n = len(df)
        if n < 2:
            return []
        allowed = np.ones(n, dtype=bool)
        allowed[0] = False
        if self.targetVariable == "IE" and not self.isDelta:
            targets = pd.Index(df["target_month"])
            for feature in ("X01", "X02", "X03", "X04", "X05", "X06", "X51"):
                if feature not in df:
                    continue
                j = targets.get_indexer(df[f"source_{feature}_month"])
                i = np.flatnonzero(j >= 0)
                allowed[(i - j[i]) % n] = False
        return np.flatnonzero(allowed).tolist()

    def _shuffle_hard_data(self, df, columns):
        """Меняет блок Hard Data на месте, не меняя порядок прогнозных дат."""
        features = [c for c in columns if c.startswith("X")]
        self.last_diagnostics["shuffled_features"] = features
        if not features:
            # Допускаем парный расчёт с базой, в которой есть только лаги.
            return
        n = len(df)
        if self.shuffleHardData == "reverse":
            order = np.arange(n - 1, -1, -1)
        else:
            # Новый локальный генератор на каждый вызов: база и полная
            # спецификация используют одну перестановку на одной сетке дат.
            order = np.random.default_rng(self.shuffleSeed).permutation(n)
        # .array исключает обратное выравнивание pandas по исходному индексу
        # и сохраняет типы Period[M] и datetime у служебных полей.
        for col in columns:
            df[col] = df[col].array.take(order)
        df["hard_data_source_date"] = df["D"].array.take(order)
        df["hard_data_from_future"] = df["hard_data_source_date"] > df["D"]
        self.last_diagnostics.update(
            shuffle_mode="reverse" if self.shuffleHardData == "reverse" else "random",
            shuffle_seed=None if self.shuffleHardData == "reverse" else self.shuffleSeed,
            hard_data_moved=int(np.count_nonzero(order != np.arange(n))),
            hard_data_from_future=int(df["hard_data_from_future"].sum()),
        )

    def _extras(self, row, names, d, cpi_last, ie_last, feature, released, ie):
        for key, unit, count in (("X11","Days",1),("X12","Weeks",1),("X13","Weeks",2),
                                 ("X14","Month",1),("X15","Month",3),("X16","Month",6),
                                 ("X17","Month",12)):
            if key in names:
                rate = getattr(self.usdrubRateProvider, f"getRateDifferenceBy{unit}Offset")
                row[key] = rate(d, count)
        for key, length in zip(("X21","X22","X23","X24"), (1,3,6,12)):
            if key in names:
                if any(released("CPI", cpi_last-k) > d for k in range(length)):
                    raise ValueError(f"{d}: ещё не опубликован компонент {key}")
                row[key] = feature(cpi_last, length)
                row["source_" + key + "_from"] = cpi_last - (length - 1)
                row["source_" + key + "_to"] = cpi_last
                row["source_" + key + "_available"] = max(released("CPI", cpi_last-k) for k in range(length))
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
            # Тот же календарь и единицы, что и у уровней IE.
            row["X51"] = ie[ie_last] / 100
            row["source_X51_month"] = ie_last
            row["source_X51_available"] = released("IE", ie_last)

    @staticmethod
    def _add_vector(row, d, source, columns, label, *, size=None):
        """Читаем только запрошенный тип признаков, строго на исходную дату LLM."""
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
