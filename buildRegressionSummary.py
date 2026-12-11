import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from Configuration import configuration
from Logging.SimpleLogger import SimpleLogger
from SurveyLogic.PromptBuilders.PromptBuilderFactory import PromptBuilderFactory
from SurveyResultsAnalysis.RegressionAnalysis.Learning.StandardDatasetCreator import StandardDatasetCreator
from SurveyResultsAnalysis.RegressionAnalysis.MultipleSurveyRegressionService import MultipleSurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.SurveyRegressionService import SurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.regressionHelpers import loadSurveyResults, getLearner, \
    transformInputSurveys
from SurveyResultsAnalysis.RegressionAnalysis.statisticsHelpers import process_one_j
from SurveyResultsAnalysis.completedSurveysBank import completedSurveys
from SurveyResultsAnalysis.helpers import load_from_official_statistics, saveMatricesToExcel, getFeaturesDescriptions, \
    copy_sheet_into_target

rootFolder = Path('data/SurveyResults/')
outputFolder = Path('ForecastingResults')
logger = SimpleLogger()

modellingResults = completedSurveys

averagingMode = False
bucketSize = 3

#idx = [6, 31, 30, 21, 26, 28, 32, 33, 34]
#idx = [6, 31, 30, 36, 32, 33, 34, 35]
idx = [-x + len(modellingResults) - 1 for x in range(6)]

#data_type = 'hard_data'
featuresDescriptionPath = Path('data/LLMSurveys_Configurations_harddata.xlsx')

#data_type = 'custom_data'
data_type = 'only_new_data (2)'
#featuresDescriptionPath = Path('data/LLMSurveys_Configurations.xlsx')
#idx = range(len(modellingResults))

forecasting_data_types = ['embeddings', 'survey_embeddings']#|survey|embeddings|survey_embeddings

modellingResults = [modellingResults[x] for x in idx]

nonDates =('None dates', {'QWEN 3.6': None, 'QWEN 3.8': None, 'Gemma 3': None, 'LLama 70b': None, 'DatedGPT 1.5b': None, 'PITGPT 4b': None, 'Chrono 1.5b': None})
eqCutoffs = ('Equal cutoffs 2025-06-01', {'QWEN 3.6': np.datetime64('2025-06-01'), 'QWEN 3.8': np.datetime64('2025-06-01'), 'Gemma 3': np.datetime64('2025-06-01'), 'LLama 70b': np.datetime64('2025-06-01')})
diffCutoffs = ('Different cutoffs', {'QWEN 3.6': np.datetime64('2025-06-01'), 'QWEN 3.8': np.datetime64('2025-06-01'), 'Gemma 3': np.datetime64('2024-09-01'), 'LLama 70b': np.datetime64('2024-01-01')})
#cutoff_dates = [nonDates, eqCutoffs, diffCutoffs]
#cutoff_dates = [eqCutoffs, diffCutoffs]
cutoff_dates = [nonDates]

nStepsAhead = [1, 2, 3, 4, 5, 6, 7, 13]

useDelta = [False]
useOOS = [True]
useExpandingOOS = [True]
useDummy = [True]
variables = ['IE', 'CPI']

#learnersNames = ['ARX(1)', 'ARX(2)', 'ARX(3)']
#learnersNames = ['AR(2)', 'ARX(2)', 'Ridge', 'XGBoost']
#learnersNames = ['Ridge', 'Elastic Net', 'XGBoost']
#learnersNames = ['AR(2)', 'XGBoost', 'Ridge']
#learnersNames = ['AR(2)', 'XGBoost', 'XGBoostHS']
#learnersNames = ['ARRidge(2)', 'XGBoost']#, 'XGBoostHS']
learnersNames = ['XGBoostHS']

#learnersNames = ['XGBoost', 'XGBoostHS']
#learnersNames = ['ARX(2)', 'XGBoost', 'XGBoostHS']

includeDatesFilter = []
#excludeDatesFilter = [('До 01.01.2022', '2022-01-01', '2027-02-01'), ('Без начала СВО 23.02.22-01.06.22', '2022-02-23', '2022-06-01'), ('Весь период', '2030-01-01', '2030-01-02'), ('После 01.01.2022', '2000-01-01', '2022-01-01')]
excludeDatesFilter = [('Весь период', '2030-01-01', '2030-01-02')]
startCutoffDate = '2014.01.01'

surveyResults = loadSurveyResults(rootFolder, modellingResults, startCutoffDate)
surveyResults, modellingResults = transformInputSurveys(averagingMode, surveyResults, modellingResults, bucketSize)

directEstimations = load_from_official_statistics(configuration.inflationExpectations, 1, startCutoffDate)

inflationProvider = PromptBuilderFactory.createInflationProvider()
usdrubRateProvider = PromptBuilderFactory.createCurrencyProvider()
keyRateProvider = PromptBuilderFactory.createKeyRateProvider()
inflationExpectationsProvider = PromptBuilderFactory.createInflationExpectationsProvider()

green_max_flags = [True, False, False, False, True, True, True, False, True]
tStart = time.time()

row_names = [x[1] for x in modellingResults]
col_names = [f'{f'{x - 1} мес + ' if x > 1 else ''}1 нед' for x in nStepsAhead]

featuresMatrix = getFeaturesDescriptions(featuresDescriptionPath, row_names)
for i_learner in range(len(learnersNames)):
    for i_cutoff_date in range(len(cutoff_dates)):
        for i_excludeDatesFilter in range(len(excludeDatesFilter)):
            print(f'[{time.time() - tStart:.2f}s] Датасет: {excludeDatesFilter[i_excludeDatesFilter]}')
            for var in variables:
                for i_useDelta in range(len(useDelta)):
                    for i_useOOS in range(len(useOOS)):
                        for i_useExpandingOOS in range(len(useExpandingOOS)):
                            for i_useDummy in range(len(useDummy)):
                                for i_forecasting_data in range(len(forecasting_data_types)):
                                    isDelta = useDelta[i_useDelta]
                                    isOOS = useOOS[i_useOOS]
                                    isExpandingOOS = useExpandingOOS[i_useExpandingOOS]
                                    excludeDate = excludeDatesFilter[i_excludeDatesFilter]
                                    isDummy = useDummy[i_useDummy]
                                    learnerName = learnersNames[i_learner]
                                    cutoffs = cutoff_dates[i_cutoff_date]
                                    forecasting_data = forecasting_data_types[i_forecasting_data]

                                    datesToExclude = (np.datetime64(excludeDate[1]), np.datetime64(excludeDate[2]))

                                    headers = [f'Relative RMSE Gain {learnerName} + LLM vs {learnerName}', f'LLM + {learnerName} RMSE',
                                               f'Clark-West test {learnerName} + LLM vs {learnerName}', f'Diebold-Mariano test {learnerName} + LLM vs {learnerName}', 'Share of points LLM is better',
                                               'Median LOO', 'MIN LOO', 'Share of best point in total gain', 'Adj. R² gain']

                                    relativeRMSEGain = np.full((len(modellingResults), len(nStepsAhead)), np.nan)
                                    llmRMSE = np.full((len(modellingResults), len(nStepsAhead)), np.nan)
                                    pValueCWTest = np.full((len(modellingResults), len(nStepsAhead)), np.nan)
                                    dieboldMarianoTest = np.full((len(modellingResults), len(nStepsAhead)), np.nan)
                                    shareOfLLMBetter = np.full((len(modellingResults), len(nStepsAhead)), np.nan)
                                    loom = np.full((len(modellingResults), len(nStepsAhead)), np.nan)
                                    minloo = np.full((len(modellingResults), len(nStepsAhead)), np.nan)
                                    shareOfBestPoint = np.full((len(modellingResults), len(nStepsAhead)), np.nan)
                                    adjRSquared = np.full((len(modellingResults), len(nStepsAhead)), np.nan)

                                    matrices = [relativeRMSEGain, llmRMSE, pValueCWTest, dieboldMarianoTest, shareOfLLMBetter, loom, minloo, shareOfBestPoint, adjRSquared]

                                    for i in range(len(modellingResults)):
                                        logger.logDebug(f'Model #{i + 1} of {len(modellingResults)}: {modellingResults[i][1]}')
                                        modelKey = modellingResults[i][1]
                                        variablesProvider, forecastingVariablesProvider, learner, baseLearner = getLearner(isDelta,
                                                                                                              isDummy,
                                                                                                              featuresMatrix,
                                                                                                              learnerName,
                                                                                                              data_type,
                                                                                                              forecasting_data, modelKey)
                                        logger.logDebug(modelKey)

                                        survey = surveyResults[modelKey]
                                        embeddings = survey['embedding_mean']

                                        dataSetCreator = StandardDatasetCreator(directEstimations, inflationProvider,
                                                                                usdrubRateProvider,
                                                                                keyRateProvider,
                                                                                inflationExpectationsProvider, embeddings, var,
                                                                                isDelta, isDummy,
                                                                                datesToExclude)

                                        surveyRegressionService = SurveyRegressionService(dataSetCreator, learner, baseLearner, logger)
                                        if averagingMode:
                                            surveyRegressionService = MultipleSurveyRegressionService(
                                                surveyRegressionService)

                                        forecastingVariables = forecastingVariablesProvider.getBaseVariables(modelKey)
                                        baseVariables = variablesProvider.getBaseVariables(modelKey)

                                        targetModelVariables = (forecastingVariables + baseVariables, 'Y')
                                        baseModelVariables = (baseVariables, 'Y')

                                        if isDummy:
                                            targetModelVariables[0].append('X7')
                                            baseModelVariables[0].append('X7')

                                        cutoff_date = next(v for k, v in cutoffs[1].items() if k in modelKey)
                                        logger.logDebug(cutoff_date)
                                        results = Parallel(n_jobs=1, backend="loky", verbose=10)(#n_jobs=-1
                                            delayed(process_one_j)(
                                                j, survey, surveyRegressionService, targetModelVariables, baseModelVariables,
                                                isOOS, isExpandingOOS, cutoff_date, nStepsAhead, tStart
                                            )
                                            for j in range(len(nStepsAhead))
                                        )

                                        for j, res in enumerate(results):
                                            if res is None:
                                                continue
                                            relativeRMSEGain[i, j] = res['relativeRMSEGain']
                                            llmRMSE[i, j] = res['llmRMSE']
                                            minloo[i, j] = res['minloo']
                                            loom[i, j] = res['loom']
                                            shareOfLLMBetter[i, j] = res['shareOfLLMBetter']
                                            shareOfBestPoint[i, j] = res['shareOfBestPoint']
                                            pValueCWTest[i, j] = res['pValueCWTest']
                                            dieboldMarianoTest[i, j] = res['pValueDBTest']
                                            if not isOOS:
                                                adjRSquared[i, j] = res['adjRSquared']

                                    filePrefix = f'{outputFolder}/{'avg' if averagingMode else ''}_{data_type}_{var}_{excludeDate[0]}_{'delta' if isDelta else 'level'}_{'oos' if isOOS else 'in sample'}_{'expanding' if isExpandingOOS else 'fixed split'}_fd={forecasting_data}_cutoff_date={cutoffs[0]}_{'dummy' if isDummy else 'no_dummy'}_{learnerName}_sn_({len(modellingResults)})'
                                    saveMatricesToExcel(matrices, headers, filePrefix, row_names, col_names, green_max_flags, featuresMatrix)

                                    targetFilePrefix = f'{'avg' if averagingMode else ''}_{data_type}_{'delta' if isDelta else 'level'}_{'oos' if isOOS else 'in sample'}_{'expanding' if isExpandingOOS else 'fixed split'}_{'dummy' if isDummy else 'no_dummy'}_sn'
                                    copy_sheet_into_target(f'{filePrefix}.xlsx', f'{outputFolder}/all_{targetFilePrefix}.xlsx')