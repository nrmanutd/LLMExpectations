from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from Configuration import configuration
from Logging.SimpleLogger import SimpleLogger
from SurveyLogic.PromptBuilders.PromptBuilderFactory import PromptBuilderFactory
from SurveyResultsAnalysis.RegressionAnalysis.CPIBridgeRegressionService import CPIBridgeRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.CPIRegressionServices import CPIOrthogonalRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.ForecastRobustness import ForecastRobustness
from SurveyResultsAnalysis.RegressionAnalysis.Learning.StandardDatasetCreator import StandardDatasetCreator
from SurveyResultsAnalysis.RegressionAnalysis.MultipleSurveyRegressionService import MultipleSurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.RWXGBoostIERegressionService import RWXGBoostIERegressionService
from SurveyResultsAnalysis.RegressionAnalysis.RidgeEmbeddingRegressionService import RidgeEmbeddingRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.SurveyRegressionService import SurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.regressionHelpers import loadSurveyResults, getLearner, \
    transformInputSurveys
from SurveyResultsAnalysis.completedSurveysBank import completedSurveys, readSurveysWithAheadPeriodQuestion, \
    readSurveysWithCBRNews, generateRandomEmbeddings, readSurveysWithCBRNewsConst
from SurveyResultsAnalysis.helpers import load_from_official_statistics, saveMatricesToExcel, getFeaturesDescriptions, \
    copy_sheet_into_target

from SurveyResultsAnalysis.RegressionAnalysis.statisticsHelpersLogged import (
    process_one_j
)

rootFolder = Path('data/SurveyResults/')
outputFolder = Path('ForecastingResults')
logger = SimpleLogger()
custompostfix = 'all periods'

llmModifiers = ['']#['_LLM_2013']
modifiers = ['']#, '_const_date', '_lag_12m']#modifier = ''#'_const_date'#|''|'_lag_12m'
data_types = ['only_new_data (2)']#data_type = 'hard_data' #'only_new_data (6)'|only_new_data (2)|'custom_data'|hard_data|empty

for llmModifier in llmModifiers:
    for modifier in modifiers:
        for data_type in data_types:
            totalModifier = f'{modifier}{llmModifier}'
            #modellingResults = completedSurveys
            #modellingResults = readSurveysWithAheadPeriodQuestion()

            #modellingResults, surveyType = readSurveysWithCBRNews(totalModifier)
            modellingResults, surveyType = generateRandomEmbeddings(200)

            logger.logDebug(f'Modifier = {modifier}, llmModifier = {llmModifier}, data type = {data_type}')

            forecasting_data_types = ['embeddings']#|survey|embeddings|survey_embeddings|distributions|
            variables = ['IE']
            calculateJustLLm = False
            learnersNames = ['AR Elastic Net']
            randomMode = 'factor_ar_64'#iid|factor_ar_64|ar1_05|ar1
            shuffleY = False

            shuffleHD = False
            embeddingsOnly = False
            baseMode = 'rw'

            if len(variables) > 1 or len(learnersNames) > 1:
                raise ValueError('Incorrect length for running ForecastRobustness')

            run = ForecastRobustness.start_run(
                outputFolder,
                f"{variables[0]}_{learnersNames[0]}"
            )

            averagingMode = False
            bucketSize = 3
            featuresDescriptionPath = Path('data/LLMSurveys_Configurations_harddata.xlsx')#featuresDescriptionPath = Path('data/LLMSurveys_Configurations.xlsx')

            nonDates =('None dates', {'QWEN 3.6': None, 'QWEN 3.8': None, 'Gemma 3': None, 'LLama 70b': None, 'DatedGPT 1.5b': None, 'PITGPT 4b': None, 'PITGPT 1.5b': None, 'PITGPT base 4b': None, 'Chrono 1.5b': None, 'Random': None})
            eqCutoffs = ('Equal cutoffs 2025-06-01', {'QWEN 3.6': np.datetime64('2025-06-01'), 'QWEN 3.8': np.datetime64('2025-06-01'), 'Gemma 3': np.datetime64('2025-06-01'), 'LLama 70b': np.datetime64('2025-06-01')})
            diffCutoffs = ('Different cutoffs', {'QWEN 3.6': np.datetime64('2025-06-01'), 'QWEN 3.8': np.datetime64('2025-06-01'), 'Gemma 3': np.datetime64('2024-09-01'), 'LLama 70b': np.datetime64('2024-01-01')})
            #cutoff_dates = [nonDates, eqCutoffs, diffCutoffs]
            #cutoff_dates = [eqCutoffs, diffCutoffs]
            cutoff_dates = [nonDates]

            stepsAheadMap = {'1 week': 1, '1 month': 2, '2 months': 3, '3 months': 4, '4 months': 5, '5 months': 6, '6 months': 7, '1 year': 13, '1.5 years': 19, '2 years': 25, '3 years': 37}
            nStepsAhead = [1, 2, 3, 4, 5, 6, 7, 13, 19, 25, 37]
            #nStepsAhead = [2, 4, 7, 13, 19, 25]

            useDelta = [False]
            useOOS = [True]
            useExpandingOOS = [True]
            useDummy = [True]

            #learnersNames = ['ARX(1)', 'ARX(2)', 'ARX(3)']
            #learnersNames = ['AR(2)', 'ARX(2)', 'Ridge', 'XGBoost']
            #learnersNames = ['Ridge', 'Elastic Net', 'XGBoost']
            #learnersNames = ['AR(2)', 'XGBoost', 'Ridge']
            #learnersNames = ['AR(2)', 'XGBoost', 'XGBoostHS']
            #learnersNames = ['ARRidge(2)', 'XGBoost']#, 'XGBoostHS']

            includeDatesFilter = []
            #excludeDatesFilter = [('До 01.01.2022', '2022-01-01', '2027-02-01'), ('Без начала СВО 23.02.22-01.06.22', '2022-02-23', '2022-06-01'), ('Весь период', '2030-01-01', '2030-01-02'), ('После 01.01.2022', '2000-01-01', '2022-01-01')]
            excludeDatesFilter = [('Весь период', '2030-01-01', '2030-01-02')]
            startCutoffDate = '2014.01.01'

            surveyResults = loadSurveyResults(rootFolder, modellingResults, startCutoffDate, randomMode)
            surveyResults, modellingResults = transformInputSurveys(averagingMode, surveyResults, modellingResults, bucketSize)

            directEstimations = load_from_official_statistics(configuration.inflationExpectations, 1, startCutoffDate)

            inflationProvider = PromptBuilderFactory.createInflationProvider()
            usdrubRateProvider = PromptBuilderFactory.createCurrencyProvider()
            keyRateProvider = PromptBuilderFactory.createKeyRateProvider()
            inflationExpectationsProvider = PromptBuilderFactory.createInflationExpectationsProvider()

            green_max_flags = [True, False, False, False, True, True, True, False, True]

            unique_models = list(dict.fromkeys(t[1] for t in modellingResults))
            models_to_idx = {y: i for i, y in enumerate(unique_models)}

            row_names = [x for x in unique_models]
            col_names = [f'{f'{x - 1} мес + ' if x > 1 else ''}1 нед' for x in nStepsAhead]

            featuresMatrix = getFeaturesDescriptions(featuresDescriptionPath, row_names)
            for i_learner in range(len(learnersNames)):
                for i_cutoff_date in range(len(cutoff_dates)):
                    for i_excludeDatesFilter in range(len(excludeDatesFilter)):
                        logger.logDebug(f'Датасет: {excludeDatesFilter[i_excludeDatesFilter]}')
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

                                                dimY = len(unique_models)
                                                dimX = len(nStepsAhead)

                                                relativeRMSEGain = np.full((dimY, dimX), np.nan)
                                                llmRMSE = np.full((dimY, dimX), np.nan)
                                                pValueCWTest = np.full((dimY, dimX), np.nan)
                                                dieboldMarianoTest = np.full((dimY, dimX), np.nan)
                                                shareOfLLMBetter = np.full((dimY, dimX), np.nan)
                                                loom = np.full((dimY, dimX), np.nan)
                                                minloo = np.full((dimY, dimX), np.nan)
                                                shareOfBestPoint = np.full((dimY, dimX), np.nan)
                                                adjRSquared = np.full((dimY, dimX), np.nan)

                                                matrices = [relativeRMSEGain, llmRMSE, pValueCWTest, dieboldMarianoTest, shareOfLLMBetter, loom, minloo, shareOfBestPoint, adjRSquared]

                                                for i in range(len(modellingResults)):
                                                    logger.logDebug(f'Model #{i + 1} of {len(modellingResults)}: {modellingResults[i][1]}, {modellingResults[i][0]}')
                                                    modelFolder = modellingResults[i][0]
                                                    modelKey = modellingResults[i][1]
                                                    targetModelVariables, baseModelVariables, learner, baseLearner = getLearner(isDelta,
                                                                                                                          isDummy,
                                                                                                                          featuresMatrix,
                                                                                                                          learnerName,
                                                                                                                          data_type,
                                                                                                                          forecasting_data, modelKey)

                                                    logger.logDebug(modelKey)

                                                    survey = surveyResults[modelFolder]
                                                    embeddings = survey['embedding_mean']
                                                    distributions = survey['numeric_distribution_mean']

                                                    dataSetCreator = StandardDatasetCreator(directEstimations, inflationProvider,
                                                                                            usdrubRateProvider,
                                                                                            keyRateProvider,
                                                                                            inflationExpectationsProvider, embeddings, distributions, var,
                                                                                            isDelta, isDummy,
                                                                                            datesToExclude, cpiMode="month_start", cpiLastMonth="2026-09", shuffleHardData=shuffleHD, shuffleY=shuffleY)

                                                    surveyRegressionService = SurveyRegressionService(dataSetCreator, learner, baseLearner, logger)
                                                    #surveyRegressionService = RWXGBoostIERegressionService(
                                                    #    dataSetCreator,
                                                    #    logger,
                                                    #    base_mode=baseMode,
                                                    #    weight=1.0,
                                                    #    n_jobs=-1,
                                                    #    embeddings_only=embeddingsOnly
                                                    #)
                                                    if averagingMode:
                                                        surveyRegressionService = MultipleSurveyRegressionService(
                                                            surveyRegressionService)

                                                    #if var == 'CPI':
                                                        #surveyRegressionService = CPIOrthogonalRegressionService(dataSetCreator, learner, baseLearner, logger, filteringDates=datesToExclude, baseModelVariables=baseModelVariables, min_train_size=30, n_jobs=-1)
                                                        #surveyRegressionService = RidgeEmbeddingRegressionService(dataSetCreator, learner, baseLearner, logger, filteringDates=datesToExclude, baseModelVariables=baseModelVariables, ridge_alpha=10.0, min_train_size=30, n_jobs=-1, dataset_dir='datasets_on_learning')

                                                    cutoff_date = next(v for k, v in cutoffs[1].items() if k in modelKey)
                                                    logger.logDebug(cutoff_date)

                                                    if len(modellingResults[i]) == 3:
                                                        currentPeriodAhead = modellingResults[i][2]
                                                        currentStepsAhead = [stepsAheadMap[currentPeriodAhead]]
                                                        #currentStepsAhead = nStepsAhead.copy()
                                                    else:
                                                        currentStepsAhead = nStepsAhead.copy()

                                                    if var == 'CPI' and 1 in currentStepsAhead:
                                                        currentStepsAhead.remove(1)

                                                    results = Parallel(n_jobs=1, backend="loky", verbose=10)(
                                                        delayed(process_one_j)(
                                                            j, survey, surveyRegressionService,
                                                            targetModelVariables, baseModelVariables,
                                                            isOOS, isExpandingOOS, cutoff_date,
                                                            currentStepsAhead, calculateJustLLm, logger, modelKey,
                                                            run=run,
                                                            meta=dict(
                                                                target=var,
                                                                source=str(modelFolder),
                                                                method=learnerName,
                                                                features=forecasting_data,
                                                            )
                                                        )
                                                        for j in range(len(currentStepsAhead))
                                                    )

                                                    for j, res in enumerate(results):
                                                        if res is None:
                                                            continue

                                                        curIIdx = models_to_idx[modelKey]
                                                        curStepsJ = currentStepsAhead[j]
                                                        curJIdx = nStepsAhead.index(curStepsJ)

                                                        relativeRMSEGain[curIIdx, curJIdx] = res['relativeRMSEGain']
                                                        llmRMSE[curIIdx, curJIdx] = res['llmRMSE']
                                                        minloo[curIIdx, curJIdx] = res['minloo']
                                                        loom[curIIdx, curJIdx] = res['loom']
                                                        shareOfLLMBetter[curIIdx, curJIdx] = res['shareOfLLMBetter']
                                                        shareOfBestPoint[curIIdx, curJIdx] = res['shareOfBestPoint']
                                                        pValueCWTest[curIIdx, curJIdx] = res['pValueCWTest']
                                                        dieboldMarianoTest[curIIdx, curJIdx] = res['pValueDBTest']
                                                        if not isOOS:
                                                            adjRSquared[curIIdx, curJIdx] = res['adjRSquared']

                                                filePrefix = f'{outputFolder}/{'avg' if averagingMode else ''}_{data_type}_{var}_{excludeDate[0]}_{'delta' if isDelta else 'level'}_{'oos' if isOOS else 'in sample'}_{'expanding' if isExpandingOOS else 'fixed split'}_fd={forecasting_data}_cutoff_date={cutoffs[0]}_{'dummy' if isDummy else 'no_dummy'}_{baseMode}_{embeddingsOnly}_{learnerName}_shd_{shuffleHD}_{surveyType}_{'shflY' if shuffleY else 'trueY'}{modifier}_{custompostfix}_({dimY})'
                                                saveMatricesToExcel(matrices, headers, filePrefix, row_names, col_names, green_max_flags, featuresMatrix)

                                                targetFilePrefix = f'{'avg' if averagingMode else ''}_{data_type}_{'delta' if isDelta else 'level'}_{'oos' if isOOS else 'in sample'}_{'expanding' if isExpandingOOS else 'fixed split'}_{'dummy' if isDummy else 'no_dummy'}_{surveyType}_{'shflY' if shuffleY else 'trueY'}{modifier}_{custompostfix}'
                                                copy_sheet_into_target(f'{filePrefix}.xlsx', f'{outputFolder}/all_{targetFilePrefix}.xlsx')