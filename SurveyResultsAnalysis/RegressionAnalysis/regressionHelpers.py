import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from SurveyResultsAnalysis.RegressionAnalysis.Learning.ARLearner import ARLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.ARXLearner import ARXLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.AllVariablesProvider import AllVariablesProvider
from SurveyResultsAnalysis.RegressionAnalysis.Learning.CompositeVariablesProvider import CompositeVariablesProvider
from SurveyResultsAnalysis.RegressionAnalysis.Learning.ElasticNetLearner import ElasticNetLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.RegressionVariablesProvider import RegressionVariablesProvider
from SurveyResultsAnalysis.RegressionAnalysis.Learning.RidgeLearner import RidgeLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.XGBoostLearner import XGBoostLearner
from SurveyResultsAnalysis.RegressionAnalysis.Learning.XGBoostLearner_Optuna import XGBoostHyperparametersLearner
from SurveyResultsAnalysis.helpers import load_pdtable, aggregate_survey, \
    load_pdtable_only_12m_expectations_from_localLLM


def _load_one(rootFolder: Path, folder: str, name: str, cutoffDate: str):
    f = rootFolder / folder

    if 'QWEN' in name or 'LLama' in name or 'Gemma' in name:
        s = load_pdtable(f, cutoffDate)
    else:
        s = load_pdtable_only_12m_expectations_from_localLLM(f, cutoffDate)

    s = aggregate_survey(s)
    s.to_excel('survey.xlsx')
    return name, s

def loadSurveyResults(rootFolder: Path, surveyResults, cutoffDate: str, max_workers: int = 12):
    models = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [
            ex.submit(_load_one, rootFolder, folder, name, cutoffDate)
            for folder, name in surveyResults
        ]
        for fut in as_completed(futures):
            name, s = fut.result()   # дождались — пишем в общий dict
            models[name] = s
    return models

def getSurveyVisualization(predictions, dates):
    result_df = pd.DataFrame({
        'exp_mean': predictions.values
    }, index=dates)

    # Переименовываем индекс в 'date' для ясности (опционально)
    result_df.index.name = 'date'
    return result_df


def getLearner(isDelta: bool, isDummy: bool, featuresMatrix, learnerType: str, datatype: str):
    if 'XGBoost' in learnerType:
        if 'only_new_data' in datatype:
            p = int(datatype.replace('only_new_data (', '').replace(')', ''))
            variablesProvider = RegressionVariablesProvider(isDelta, p)
        else:
            variablesProvider = AllVariablesProvider(isDelta, featuresMatrix)

        if learnerType == 'XGBoost':
            learner = XGBoostLearner(isDummy)
        elif learnerType == 'XGBoostHS':
            learner = XGBoostHyperparametersLearner(isDummy)
        else:
            raise ValueError(f'Unknown learner type: {learnerType}')
    elif 'AR(' in learnerType:
        p = int(learnerType.replace('AR(', '').replace(')', ''))
        if p > 6:
            raise ValueError(f'p for AR(p) should be <= 6, instead: {p}')

        variablesProvider = RegressionVariablesProvider(isDelta, p)
        learner = ARLearner(isDummy, p)
    elif 'ARX(' in learnerType:
        p = int(learnerType.replace('ARX(', '').replace(')', ''))
        if p > 6:
            raise ValueError(f'p for ARX(p) should be <= 6, instead: {p}')

        variablesProvider = CompositeVariablesProvider([RegressionVariablesProvider(isDelta, p), AllVariablesProvider(isDelta, featuresMatrix)])
        learner = ARXLearner(isDummy, p)
    elif learnerType == 'Elastic Net':
        variablesProvider = AllVariablesProvider(isDelta, featuresMatrix)
        learner = ElasticNetLearner(isDummy)
    elif learnerType == 'Ridge':
        if 'only_new_data' in datatype:
            p = int(datatype.replace('only_new_data (', '').replace(')', ''))
            variablesProvider = RegressionVariablesProvider(isDelta, p)
        else:
            variablesProvider = AllVariablesProvider(isDelta, featuresMatrix)

        learner = RidgeLearner(isDummy)
    else:
        raise ValueError(f'Incorrect learner type {learnerType}')

    return variablesProvider, learner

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

