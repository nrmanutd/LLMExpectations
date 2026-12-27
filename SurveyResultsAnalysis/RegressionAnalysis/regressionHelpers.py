from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
from pathlib import Path
import re

import pandas as pd
from joblib import Parallel, delayed

from SurveyResultsAnalysis.RegressionAnalysis.Learning.ARLearner import ARLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.ARRidgeLearner import ARRidgeLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.ARXLearner import ARXLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.ElasticNetLearner import ElasticNetLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.RWXGBoostLearner import RWXGBoostLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.RandomWalkLearner import RandomWalkLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.RidgeLearner import RidgeLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.SimpleBenchmarks import HistoricalMeanLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.AllVariablesProvider import \
    AllVariablesProvider
from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.CompositeVariablesProvider import \
    CompositeVariablesProvider
from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.RegressionVariablesProvider import \
    RegressionVariablesProvider
from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.SurveyVariableProvider import \
    SurveyVariableProvider
from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.VariablesProviderFactory import \
    VariablesProviderFactory, getTotalNumberOfTokens
from SurveyResultsAnalysis.RegressionAnalysis.Learning.XGBoostLearner import XGBoostLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.XGBoostLearner_Optuna import XGBoostHyperparametersLearner
from SurveyResultsAnalysis.helpers import load_pdtable, aggregate_survey, \
    load_pdtable_only_12m_expectations_from_localLLM, load_pdtable_random_only_12m_expectations_from_localLLM


def _load_one(rootFolder: Path, singleSurvey, cutoffDate: str, randomMode: str):
    folder = singleSurvey[0]
    name = singleSurvey[1]

    f = rootFolder / folder

    print(f'Loading {name}')

    if 'QWEN' in name or 'LLama' in name or 'Gemma' in name:
        s = load_pdtable(f, cutoffDate)
    elif 'RandomGen' in name:
        match = re.search(r"RandomGen\s+(\d+)_", name)
        dim = int(match.group(1))
        s = load_pdtable_random_only_12m_expectations_from_localLLM(f, cutoffDate, embedding_dim=dim, method=randomMode)
    else:
        s = load_pdtable_only_12m_expectations_from_localLLM(f, cutoffDate)

    s = aggregate_survey(s)
    #s.to_excel(f'survey_{name}.xlsx')
    return folder, s

def loadSurveyResults(rootFolder: Path, surveyResults, cutoffDate: str, randomMode: str, max_workers: int|None = None):
    """
    Загружает survey-результаты параллельно через joblib/loky.

    Параметры
    ---------
    rootFolder : Path
    surveyResults : iterable
        Список survey-элементов (передаётся в _load_one как singleSurvey).
    cutoffDate : str
    max_workers : int | None
        None или -1 -> все ядра (n_jobs=-1 в joblib).
    """
    n_jobs = -1 if max_workers is None else max_workers

    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_load_one)(rootFolder, singleSurvey, cutoffDate, randomMode)
        for singleSurvey in surveyResults
    )

    models = {name: s for name, s in results}
    return models

def getSurveyVisualization(predictions, dates):
    result_df = pd.DataFrame({
        'exp_mean': predictions.values
    }, index=dates)

    # Переименовываем индекс в 'date' для ясности (опционально)
    result_df.index.name = 'date'
    return result_df

def getARIdx(datatype: str, forecasting_datatype: str, modelKey: str):
    idxs = []

    if 'survey' in forecasting_datatype:
        idxs.append(0)

    if 'only_new_data' in datatype:
        p = int(datatype.replace('only_new_data (', '').replace(')', ''))
    else:
        p = 2

    totalNumberOfTokens = getTotalNumberOfTokens(modelKey)

    startIdx = 0 if len(idxs) == 0 else 1
    embeddingsShift = totalNumberOfTokens if 'embeddings' in forecasting_datatype else 0

    idxs = idxs + list(range(embeddingsShift + startIdx, embeddingsShift + startIdx + p))
    return idxs

def getallHardAndLags(p: int, isDelta: bool, featuresMatrix):
    return CompositeVariablesProvider([RegressionVariablesProvider(isDelta, p), AllVariablesProvider(featuresMatrix)])

def getLearner(isDelta: bool, isDummy: bool, featuresMatrix, learnerType: str, datatype: str, forecasting_datatype: str, modelKey: str):
    forecastingProvider = VariablesProviderFactory.createForecastingVariablesProvider(forecasting_datatype, modelKey)

    if 'XGBoost' in learnerType:
        if 'only_new_data' in datatype:
            p = int(datatype.replace('only_new_data (', '').replace(')', ''))
            variablesProvider = RegressionVariablesProvider(isDelta, p)
        elif 'empty' == datatype:
            variablesProvider = SurveyVariableProvider([])
        elif 'hard_data' == datatype:
            variablesProvider = getallHardAndLags(6, isDelta, featuresMatrix)
        else:
            raise ValueError(f'Incorrect datatype: {datatype}')

        if learnerType == 'XGBoost':
            learner = XGBoostLearner(isDummy)
        elif learnerType == 'XGBoostHS':
            learner = XGBoostHyperparametersLearner(isDummy)
        elif learnerType == 'XGBoostRW':
            learner = RWXGBoostLearner(feature_names=['X01'])#заглушка
        else:
            raise ValueError(f'Unknown learner type: {learnerType}')

        baseLearner = learner
    elif 'AR(' in learnerType:
        p = int(learnerType.replace('AR(', '').replace(')', ''))
        if p > 6:
            raise ValueError(f'p for AR(p) should be <= 6, instead: {p}')

        variablesProvider = RegressionVariablesProvider(isDelta, p)
        learner = ARLearner(isDummy, p)
        baseLearner = learner
    elif 'ARX(' in learnerType:
        p = int(learnerType.replace('ARX(', '').replace(')', ''))
        if p > 6:
            raise ValueError(f'p for ARX(p) should be <= 6, instead: {p}')

        variablesProvider = getallHardAndLags(p, isDelta, featuresMatrix)
        learner = ARXLearner(isDummy, p)
        baseLearner = learner
    elif 'ARRidge(' in learnerType:
        p = int(learnerType.replace('ARRidge(', '').replace(')', ''))
        if p > 6:
            raise ValueError(f'p for ARRidge(p) should be <= 6, instead: {p}')

        if 'only_new_data' in datatype:
            p_data = int(datatype.replace('only_new_data (', '').replace(')', ''))
            if p_data != p:
                raise ValueError(f'Incorrect lags: by model is {p} and by data is {p_data}')

            variablesProvider = RegressionVariablesProvider(isDelta, p)
        else:
            variablesProvider = getallHardAndLags(p, isDelta, featuresMatrix)

        arIdx = getARIdx(datatype, forecasting_datatype, modelKey)
        print(f'AR idx = {arIdx}')
        learner = ARRidgeLearner(isDummy, p, ar_indices=arIdx, ridge_indices=None)
        baseLearner = ARRidgeLearner(isDummy, p, ar_indices=range(p), ridge_indices=None)

    elif learnerType == 'Elastic Net':
        variablesProvider = getallHardAndLags(2, isDelta, featuresMatrix)
        learner = ElasticNetLearner(isDummy)
        baseLearner = learner
    elif learnerType == 'Ridge':
        if 'only_new_data' in datatype:
            p = int(datatype.replace('only_new_data (', '').replace(')', ''))
            variablesProvider = RegressionVariablesProvider(isDelta, p)
        else:
            variablesProvider = getallHardAndLags(2, isDelta, featuresMatrix)

        learner = RidgeLearner(isDummy)
        baseLearner = learner
    elif learnerType == 'RW':
        variablesProvider = RegressionVariablesProvider(isDelta, 2)
        learner = RandomWalkLearner(isDummy=isDummy)
        baseLearner = learner
    elif learnerType == 'HM':
        variablesProvider = RegressionVariablesProvider(isDelta, 2)
        learner = HistoricalMeanLearner(isDummy)
        baseLearner = learner
    else:
        raise ValueError(f'Incorrect learner type {learnerType}')

    return variablesProvider, forecastingProvider, learner, baseLearner

def transformInputSurveys(averagingMode: bool, surveyResults, modellingResults, bucketSize: int):
    if not averagingMode:
        return surveyResults, modellingResults

    modellingResultsReturn = []
    surveyResultsReturn = {}
    currentSurveys = []

    for i in range(len(modellingResults)):
        key = modellingResults[i][1]
        curSurvey = surveyResults[key]
        currentSurveys.append(curSurvey)

        if i%bucketSize == bucketSize - 1:
            newKey = 'Avg_'+key
            modellingResultsReturn.append(('', newKey))
            surveyResultsReturn[newKey] = currentSurveys
            currentSurveys = []

    return surveyResultsReturn, modellingResultsReturn

