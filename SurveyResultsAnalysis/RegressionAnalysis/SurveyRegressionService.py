import numpy as np
import pandas as pd

from joblib import Parallel, delayed, parallel_config

from Logging.BaseLogger import BaseLogger
from SurveyResultsAnalysis.RegressionAnalysis.BaseSurveyRegressionService import BaseSurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseDatasetCreator import BaseDatasetCreator
from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner

class SurveyRegressionService(BaseSurveyRegressionService):
    def __init__(self, datasetCreator: BaseDatasetCreator, learner: BaseLearner, baseLearner: BaseLearner, logger: BaseLogger, filteringDates: set[np.datetime64]|None = None):
        self.logger = logger
        self.learner = learner
        self.baseLearner = baseLearner
        self.datasetCreator = datasetCreator

        self.filteringDates = set[np.datetime64]() if filteringDates is None else filteringDates

    def fitWithConfig(self, survey, v, isOOS:bool, isExpandingOOS:bool, nMonth: int=1, cutoff_date: np.datetime64|None = None, train_share:float=0.8, useBaseLearner: bool = False):
        if isOOS:
            if isExpandingOOS:
                y, r, m, dates = self.fit_oos(survey, v, useBaseLearner=useBaseLearner, nMonth=nMonth,
                                                                 cutoff_date=cutoff_date)
            else:
                y, r, m, dates = self.fit_oos_fixedsplit(survey, v, nMonth=nMonth, train_share=train_share)
        else:
            y, r, m, dates = self.fit(survey, v, nMonth=nMonth)

        return y, r, m, dates

    def fitBaseVariablesWithConfig(self, survey, v, isOOS: bool, isExpandingOOS: bool, nMonth: int = 1,
                                   cutoff_date: np.datetime64 | None = None, train_share: float = 0.8):
        return self.fitWithConfig(survey, v, isOOS, isExpandingOOS, nMonth, cutoff_date, train_share, useBaseLearner=True)

    def fit(self, survey, vars, nMonth=1):
        df = self.datasetCreator.getDataset(survey, vars[0], nMonth)

        x = df[vars[0]]
        y = df[vars[1]]
        yt = df['YT']

        dates = df['D'].to_numpy()
        dates_list = []
        for i in range(len(dates)):
            dates_list.append(dates[i])

        model = self.learner.train(x, y)
        prediction = self.learner.test(model, x)

        adjustedPrediction = prediction + yt
        adjustedY = y + yt

        ay = pd.Series(
            adjustedY.to_numpy().tolist(),
            index=dates_list,
            name='actual'
        )

        ap = pd.Series(
            adjustedPrediction.to_numpy().tolist(),
            index=dates_list,
            name='prediction'
        )

        return ay, ap, model, dates_list

    def _fit_oos_iteration(self, learner, x, y, i, nCurMonth):
        """
        Обучение и прогнозирование для одной точки OOS
        с учетом доступности целевой переменной.
        """

        if nCurMonth < 1:
            raise ValueError(
                f"Некорректный горизонт прогнозирования: {nCurMonth}"
            )

        if not 0 <= i < len(x) or i >= len(y):
            raise IndexError(
                f"Индекс i={i} выходит за пределы массива"
            )

        # Исключаем наблюдения, для которых целевая переменная
        # еще неизвестна на момент формирования прогноза
        train_end = i - nCurMonth + 1

        if train_end <= 0:
            raise ValueError(
                f"Недостаточно данных для обучения: "
                f"i={i}, nCurMonth={nCurMonth}"
            )

        x_train = x[:train_end]
        y_train = y[:train_end]

        x_test = x[i:i + 1]

        model = learner.train(x_train, y_train)
        pred = learner.test(model, x_test).item()

        return i, pred

    def fit_oos(self, survey, vars, useBaseLearner: bool,
                cutoff_date: np.datetime64 | None, nMonth=1):
        """
        Построение регрессии с расширяющимся окном
        для прогнозирования следующей точки.

        Параллельное выполнение OOS-прогнозов на доступных CPU.

        Returns
        -------
        y_true : pd.Series
        predictions : pd.Series
        model_sm : str
        dates : list
        """

        learner = self.baseLearner if useBaseLearner else self.learner
        df = self.datasetCreator.getDataset(survey, vars[0], nMonth)

        #print(vars)
        #print(df)

        x = df[vars[0]].to_numpy(dtype=float)
        y = df[vars[1]].to_numpy(dtype=float)
        yt = df['YT'].to_numpy(dtype=float)
        dates = df['D'].to_numpy()

        total_n = len(df)
        start_n = self.getStartIdx(dates, cutoff_date)

        if start_n is None:
            raise ValueError(
                f'Невозможно определить индекс начала для '
                f'cutoff date {cutoff_date} среди дат {dates}'
            )

        # Минимальный размер обучающей выборки
        min_train_size = 30

        # Учитываем горизонт прогнозирования
        start_n = max(start_n, min_train_size + nMonth - 1)

        if total_n <= start_n:
            raise ValueError(
                f"Недостаточно данных: total_n={total_n}, "
                f"start_n={start_n}"
            )

        # Параллельное обучение и прогнозирование
        n_tasks = total_n - start_n
        predictions = np.empty(n_tasks)

        with parallel_config(
                backend="loky",
                n_jobs=-1,
                inner_max_num_threads=1
        ):
            results = Parallel(return_as="generator_unordered")(
                delayed(self._fit_oos_iteration)(learner, x, y, i, nMonth)
                for i in range(start_n, total_n)
            )

            for k, (i, pred) in enumerate(results, 1):
                predictions[i - start_n] = pred
                self.logger.logDebug(f"OOS progress: {k / n_tasks:.1%}")

        # Сбор результатов в исходном порядке
        y_true_list = []
        pred_list = []
        dates_list = []

        for j, i in enumerate(range(start_n, total_n)):
            actual = y[i] + yt[i]
            pred = predictions[j] + yt[i]

            if dates[i] in self.filteringDates:
                pred = actual

            y_true_list.append(actual)
            pred_list.append(pred)
            dates_list.append(dates[i])

        y_true_result = pd.Series(
            y_true_list,
            index=dates_list,
            name='actual'
        )

        pred_result = pd.Series(
            pred_list,
            index=dates_list,
            name='prediction'
        )

        return y_true_result, pred_result, "", dates_list

    def fit_oos_fixedsplit(
            self,
            survey,
            vars,
            train_share: float = 0.8,
            nMonth: int = 1
    ):
        """
        OOS-прогноз с фиксированным хронологическим train/test split.

        Первые train_share наблюдений используются для обучения модели.
        Оставшиеся (1 - train_share) наблюдений используются как OOS test.

        В отличие от expanding-window подхода, модель обучается ровно один раз
        и затем прогнозирует весь тестовый период.

        Parameters
        ----------
        survey
            Данные опроса.

        vars
            Список переменных для модели.

        isDelta : bool
            Если True, используется датасет приростов.
            Если False, используется датасет уровней.

        train_share : float, default=0.8
            Доля первых наблюдений, используемых для обучения.
            Например, 0.8 = первые 80% train, последние 20% test.

        nMonth : int, default=1
            Горизонт прогноза.

        Returns
        -------
        y_true : pd.Series
            Фактические значения для OOS test-периода.

        predictions : pd.Series
            OOS-прогнозы для test-периода.

        model_sm : str
            Пустая строка для совместимости.

        dates : list
            Даты прогнозируемых точек.
        """

        if not 0 < train_share < 1:
            raise ValueError(
                f"train_share должен быть между 0 и 1, получено: {train_share}"
            )

        df = self.datasetCreator.getDataset(survey, vars[0], nMonth)


        x = df[vars[0]].to_numpy(dtype=float)
        y = df[vars[1]].to_numpy(dtype=float)
        yt = df['YT'].to_numpy(dtype=float)
        dates = df['D'].to_numpy()

        total_n = len(df)

        # Первые train_share наблюдений идут в train.
        # int() дает floor, т.е. при n=141 и train_share=0.8:
        # train_n = 112, test_n = 29.
        train_n = int(total_n * train_share)

        if train_n < 1:
            raise ValueError(
                f"Слишком маленькая обучающая выборка: "
                f"total_n={total_n}, train_share={train_share}"
            )

        if train_n >= total_n:
            raise ValueError(
                f"Нет наблюдений для test: "
                f"total_n={total_n}, train_n={train_n}"
            )

        # ---------------------------------------------------------
        # Fixed chronological split
        # ---------------------------------------------------------
        #print(f'Date = {dates[train_n]}')

        x_train = x[:train_n]
        y_train = y[:train_n]

        x_test = x[train_n:]
        y_test = y[train_n:]

        yt_test = yt[train_n:]
        dates_test = dates[train_n:]

        model = self.learner.train(x_train, y_train)
        predictions = self.learner.test(model, x_test)

        # ---------------------------------------------------------
        # Формируем результат точно в той же логике,
        # что и в исходной функции
        # ---------------------------------------------------------

        y_true_list = []
        pred_list = []
        dates_list = []

        for i in range(len(y_test)):

            actual_value = y_test[i] + yt_test[i]
            predicted_value = predictions[i] + yt_test[i]
            date = dates_test[i]

            if date not in self.filteringDates:
                y_true_list.append(actual_value)
                pred_list.append(predicted_value)
            else:
                print(
                    f'Fixing: {actual_value} '
                    f'instead of prediction {predicted_value} '
                    f'at date {date}'
                )

                y_true_list.append(actual_value)
                pred_list.append(actual_value)

            dates_list.append(date)

        y_true_result = pd.Series(
            y_true_list,
            index=dates_list,
            name='actual'
        )

        pred_result = pd.Series(
            pred_list,
            index=dates_list,
            name='prediction'
        )

        return y_true_result, pred_result, "", dates_list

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

    def getStartIdx(self, dates, cutoff_date: np.datetime64|None) -> int|None:
        if cutoff_date is None:
            return 30

        for i in range(len(dates)):
            if cutoff_date < dates[i]:
                return i

        return None




