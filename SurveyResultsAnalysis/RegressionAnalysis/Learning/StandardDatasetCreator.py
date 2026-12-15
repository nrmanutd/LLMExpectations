import time

import pandas as pd
import numpy as np

from Configuration import configuration
from SurveyLogic.PromptBuilders.StatisticsProviders.BaseCurrencyProvider import BaseCurrencyProvider
from SurveyLogic.PromptBuilders.StatisticsProviders.BaseInflationExpectationsProvider import \
    BaseInflationExpectationsProvider
from SurveyLogic.PromptBuilders.StatisticsProviders.BaseKeyRateProvider import BaseKeyRateProvider
from SurveyLogic.PromptBuilders.StatisticsProviders.InflationProviderLogic.BaseInflationProvider import \
    BaseInflationProvider
from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseDatasetCreator import BaseDatasetCreator


class StandardDatasetCreator(BaseDatasetCreator):
    def __init__(self, inflationExpectations, inflationProvider: BaseInflationProvider, usdrubRateProvider: BaseCurrencyProvider, keyRateProvider: BaseKeyRateProvider, inflationExpectationsProvider: BaseInflationExpectationsProvider, embeddings, targetVariable: str, isDelta: bool, isDummy: bool, datesToExclude = None, datesToInclude = None):
        self.embeddings = embeddings
        self.usdrubRateProvider = usdrubRateProvider
        self.inflationProvider = inflationProvider
        self.inflationExpectationsProvider = inflationExpectationsProvider

        self.datesToInclude = (np.datetime64('1900-01-01'),
                               np.datetime64('2100-01-01')) if datesToInclude is None else datesToInclude
        self.datesToExclude = (np.datetime64('2100-01-01'),
                               np.datetime64('2100-01-01')) if datesToExclude is None else datesToExclude
        self.isDummy = isDummy
        self.targetVariable = targetVariable
        self.inflationExpectations = inflationExpectations
        self.isDelta = isDelta

        self.keyRateProvider = keyRateProvider

    def getDataset(self, survey, variables: list[str], nMonth: int = 1):
        if self.isDelta:
            return self._createDeltasDataset(survey, variables, nMonth)
        else:
            return self._createDataset(survey, variables, nMonth)

    def _createDataset(self, survey, variables, nMonth):
        rows = []

        df = self.inflationExpectations

        for i in range(nMonth, len(df)):
            prev_date = df.index[i - nMonth]
            current_date = df.index[i]
            #df.to_excel('df.xlsx')
            #print(f'df: {len(df)}, i = {i}, nMonth = {nMonth}, survey = {len(survey)}, idx = {i - nMonth + 1}')
            #print(survey)

            llm_survey_date = survey.index[i - nMonth + 1]

            #CPI as target variable
            if self.targetVariable == 'CPI':
                if i + 1 < len(df):
                    next_current_date = df.index[i + 1]
                    current_inflation = self.inflationProvider.getAverageCommonYearInflationLastNMonth(next_current_date, nMonth - 1)
                    current_value = (current_inflation + 1) ** ((nMonth - 1) / 12) - 1
                    prevValues = np.full(6, np.nan)
                    pIdx = i - nMonth + 1

                    for k in range(6):
                        if pIdx >= 0:
                            sDate = survey.index[pIdx]
                            prevValues[k] = self.inflationProvider.getAverageCommonYearInflationLastNMonth(sDate, 1)
                        pIdx -= 1

                    dummyValue = self._getDummy(next_current_date)
                else:
                    continue
            elif self.targetVariable == 'IE':
                #IE as target variable
                current_value = df['expected_inflation'].iloc[i]/100
                pIdx = i - nMonth
                prevValues = np.full(6, np.nan)
                for k in range(6):
                    if pIdx >= 0:
                        prevValues[k] = df['expected_inflation'].iloc[pIdx] / 100
                    pIdx -= 1

                dummyValue = self._getDummy(current_date)
            else:
                raise ValueError(f'Unknown target variable name: {self.targetVariable}')

            Y = current_value
            X3 = survey['exp_median'].iloc[i - nMonth + 1]
            X7 = dummyValue

            additionalVariables = self._getVariables(set(variables), llm_survey_date)

            if Y is None or np.all(np.isnan(prevValues)) or X3 is None or X7 is None:
                print(f'Skipping...{current_date} because of none: {Y}, {prevValues}, {X3}, {X7}')
                continue

            if self.datesToExclude[0] <= llm_survey_date < self.datesToExclude[1]:
                #print(f'Excluding...{current_date}')
                continue

            if llm_survey_date < self.datesToInclude[0] or llm_survey_date > self.datesToInclude[1]:
                #print(f'Excluding...{current_date}')
                continue

            if self._calcDifference(current_date, prev_date) > nMonth:
                #print(f'Skipping date {current_date} because of prev date = {prev_date} is older for {nMonth} month')
                continue

            row = {
                'Y': Y,
                'X3': X3,
                'X7': X7,
                'D': llm_survey_date,
                'YT': 0
            }
            for k in range(len(prevValues)):
                row[f'X0{k + 1}'] = prevValues[k]

            for v in additionalVariables:
                row[v[0]] = v[1]

            rows.append(row)

        regression_df = pd.DataFrame(rows)

        regression_df.to_excel('regression_df.xlsx')
        return regression_df

    def _createDeltasDataset(self, survey, variables, nMonth):
        rows = []
        df = self.inflationExpectations

        for i in range(2*nMonth, len(df)):
            prev_date = df.index[i - nMonth]
            current_date = df.index[i]
            llm_survey_date = survey.index[i - nMonth + 1]

            prev_prev_value = df['expected_inflation'].iloc[i - 2*nMonth]
            prev_value = df['expected_inflation'].iloc[i - nMonth]
            current_value = df['expected_inflation'].iloc[i]

            Y = current_value - prev_value
            X1 = prev_value
            X3 = survey['exp_median'].iloc[i - nMonth + 1] - survey['exp_median'].iloc[i - 2*nMonth + 1]
            X5 = prev_value - prev_prev_value
            X7 = self._getDummy(current_date)
            YT = prev_value

            additionalVariables = self._getVariables(set(variables), llm_survey_date)

            if self.datesToExclude[0] <= llm_survey_date < self.datesToExclude[1]:
                #print(f'Excluding...{current_date}')
                continue

            if llm_survey_date < self.datesToInclude[0] or llm_survey_date > self.datesToInclude[1]:
                #print(f'Excluding...{current_date}')
                continue

            if self._calcDifference(current_date, prev_date) > nMonth:
                #print(f'Skipping date {current_date} because of prev date = {prev_date} is older for {nMonth} month')
                continue

            row = {
                'Y': Y,
                'X01': X1,
                'X3': X3,
                'X051': X5,
                'X7': X7,
                'D': llm_survey_date,
                'YT': YT
            }

            for v in additionalVariables:
                row[v[0]] = v[1]

            rows.append(row)

        regression_df = pd.DataFrame(rows)
        return regression_df

    def _getVariables(self, variables: set[str], surveyDate):
        av = []

        if 'X11' in variables:
            av.append(('X11', self.usdrubRateProvider.getRateDifferenceByDaysOffset(surveyDate, 1)))

        if 'X12' in variables:
            av.append(('X12', self.usdrubRateProvider.getRateDifferenceByWeeksOffset(surveyDate, 1)))

        if 'X13' in variables:
            av.append(('X13', self.usdrubRateProvider.getRateDifferenceByWeeksOffset(surveyDate, 2)))

        if 'X14' in variables:
            av.append(('X14', self.usdrubRateProvider.getRateDifferenceByMonthOffset(surveyDate, 1)))

        if 'X15' in variables:
            av.append(('X15', self.usdrubRateProvider.getRateDifferenceByMonthOffset(surveyDate, 3)))

        if 'X16' in variables:
            av.append(('X16', self.usdrubRateProvider.getRateDifferenceByMonthOffset(surveyDate, 6)))

        if 'X17' in variables:
            av.append(('X17', self.usdrubRateProvider.getRateDifferenceByMonthOffset(surveyDate, 12)))

        if 'X21' in variables:
            av.append(('X21', self.inflationProvider.getAverageCommonYearInflationLastNMonth(surveyDate, 1)))

        if 'X22' in variables:
            av.append(('X22', self.inflationProvider.getAverageCommonYearInflationLastNMonth(surveyDate, 3)))

        if 'X23' in variables:
            av.append(('X23', self.inflationProvider.getAverageCommonYearInflationLastNMonth(surveyDate, 6)))

        if 'X24' in variables:
            av.append(('X24', self.inflationProvider.getAverageCommonYearInflationLastNMonth(surveyDate, 12)))

        keyRates = self.keyRateProvider.getKeyRateIncrements(surveyDate, 3)
        if 'X31' in variables and len(keyRates) >= 1:
            av.append(('X31', keyRates[0]))

        if 'X32' in variables and len(keyRates) >= 2:
            av.append(('X32', keyRates[1]))

        if 'X33' in variables and len(keyRates) >= 3:
            av.append(('X33', keyRates[2]))

        regularGoods = configuration.regularMarkerGoods
        v1w = [f'X41{i:2.0f}' for i in range(len(regularGoods))]
        v2w = [f'X42{i:2.0f}' for i in range(len(regularGoods))]

        for v in v1w:
            if v in variables:
                for i in range(len(regularGoods)):
                    good = regularGoods[i]
                    av.append((v, self.inflationProvider.getProductsCommonWeeklyInflationLastNWeeks(surveyDate, [good], 1)[0]))

        for v in v2w:
            if v in variables:
                for i in range(len(regularGoods)):
                    good = regularGoods[i]
                    av.append((v, self.inflationProvider.getProductsCommonWeeklyInflationLastNWeeks(surveyDate, [good], 2)[0]))

        if 'X51' in variables:
            av.append(('X51', self.inflationExpectationsProvider.getInflationExpectations(surveyDate)))

        if len(self.embeddings) == 0:
            return av

        embeddingVariables = len(self.embeddings.iloc[0])
        variablesNames = [f'X_emb_{x}' for x in range(embeddingVariables)]
        row = self.embeddings[surveyDate]
        for iv in range(len(variablesNames)):
            v = variablesNames[iv]
            if v in variables:
                val = row[iv]
                av.append((v, val))

        return av

    def _calcDifference(self, date1, date2):
        monthDiff = (date1.year - date2.year) * 12 + date1.month - date2.month
        return monthDiff

    def _getInflation(self, date):
        df = self.pastYearInflation
        actualValue = None
        actualValueDate = None

        for i in range(len(df)):
            current_date = df.index[i]
            current_value = df['Значение'].iloc[i]

            if current_date > date:
                if actualValueDate is None:
                    return None

                month_diff = self._calcDifference(date, actualValueDate)
                if month_diff > 1:
                    return None
                return actualValue

            actualValue = current_value
            actualValueDate = current_date

        if actualValueDate is None:
            return None

        month_diff = self._calcDifference(date, actualValueDate)
        if month_diff > 1:
            return None
        return actualValue

    def _getInflationDelta(self, date):
        df = self.pastYearInflation
        actualValue = None
        actualValueDate = None

        for i in range(1, len(df)):
            current_date = df.index[i]
            prev_value = df['Значение'].iloc[i - 1]
            current_value = df['Значение'].iloc[i]

            if current_date > date:
                if actualValueDate is None:
                    return None

                month_diff = self._calcDifference(date, actualValueDate)
                if month_diff > 1:
                    return None
                return actualValue

            actualValue = current_value - prev_value
            actualValueDate = current_date

        if actualValueDate is None:
            return None

        month_diff = self._calcDifference(date, actualValueDate)
        if month_diff > 1:
            return None
        return actualValue

    def _get_usdrub(self, target_date, positions_back=10):
        """
        Всегда берет дату из прошлого (или саму дату, если есть).
        """
        # Фильтруем только даты <= target_date
        df = self.usdrubRate
        past_dates = df.index[df.index <= target_date]

        if len(past_dates) == 0:
            return None  # нет данных в прошлом

        # Берем самую позднюю дату из прошлого
        found_date = past_dates[-1]
        current_idx = df.index.get_loc(found_date)

        past_idx = current_idx - positions_back

        if past_idx < 0:
            return None

        current_value = df.iloc[current_idx, 1]
        past_value = df.iloc[past_idx, 1]

        return current_value/past_value - 1

    def _get_values_by_position(self, df, current_date, positions_back=10):
        """
        Получает значения по позиции (не по дате).
        """
        # Находим позицию текущей даты
        try:
            current_idx = df.index.get_loc(current_date)
        except KeyError:
            # Если даты нет, ищем ближайшую
            current_idx = df.index.get_indexer([current_date], method='nearest')[0]
            current_date = df.index[current_idx]

        # Получаем значение 10 позиций назад
        past_idx = current_idx - positions_back

        if past_idx < 0:
            raise ValueError(f"Недостаточно данных: нужно {positions_back} позиций назад")

        current_value = df.iloc[current_idx]
        past_value = df.iloc[past_idx]
        past_date = df.index[past_idx]

        return {
            'current_date': current_date,
            'current_value': current_value,
            'past_date': past_date,
            'past_value': past_value,
            'positions_back': positions_back
        }

    def _getDummy(self, ieSurveyDate):
        if not self.isDummy:
            return 0

        dummyDate = pd.Timestamp('2022-03-11 00:00:00')

        if ieSurveyDate == dummyDate:
            return 1

        return 0