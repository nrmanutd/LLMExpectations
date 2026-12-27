import asyncio
from datetime import datetime
from pathlib import Path

from Configuration import configuration
from Logging.SimpleLogger import SimpleLogger
from SurveyExecutionTools.surveyExecutionHelpers import saveExperimentConfiguration
from SurveyLogic.PromptBuilders.ConstantDatePromptBuilder import ConstantDatePromptBuilder
from SurveyLogic.PromptBuilders.LagDatePromptBuilder import LagDatePromptBuilder
from SurveyLogic.PromptBuilders.PromptBuilderFactory import PromptBuilderFactory
from SurveyLogic.SurveyResultsSerialization.SurveySerializer import SurveySerializer
from SurveyLogic.Surveyers.SurveyerFactory import SurveyerFactory
from SurveyLogic.surveyHelpers import createAsyncSurveyRunner, extractDatesFromFile, copyPromptTemplatesToFolder, \
    createSingleProfileBasedAsyncRunner
from experimentsConfiguration import ExperimentsConfiguration

promptLanguage = 'en'
offsetDays = -6
profilesFolder = Path('./data/Target profiles')
logger = SimpleLogger()
#profilesCount = 100

#surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays, start_date=datetime.strptime('2014.01.01', '%Y.%m.%d'))
surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays, start_date=datetime.strptime('2023.01.01', '%Y.%m.%d'), end_date=datetime.strptime('2024.01.01', '%Y.%m.%d'))
#surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays)

#surveyDates = getDatesRowWithMonthlyStep('2020.12.01', '2021.01.01')
#surveyDates = getDatesRowWithWeeklyStep('2022.03.12', '2022.05.07')

#models = ['pit', 'chrono', 'datedgpt', 'pit15', 'pit4']
models = ['pit']
#models = ['random_2048', 'random_1536', 'random_4096']

lagMonth = 12
constantdate = surveyDates[0]#None

#modifiers = ['', '_const_date', f'_lag_{lagMonth}m']
modifiers = [f'_lag_{lagMonth}m']

cfgNewsAndData = ExperimentsConfiguration(
    useMarkerGoods=True,
    useEconomy=True,
    useInflation=True,
    useRegionalInflation=True,
    useKeyRateIncrements=True,
    useNews=True,
    )

cfgNews = ExperimentsConfiguration(useNews=True)
cfgData = ExperimentsConfiguration(
    useMarkerGoods=True,
    useEconomy=True,
    useInflation=True,
    useRegionalInflation=True,
    useKeyRateIncrements=True,
    )

randomCfg = ExperimentsConfiguration()

cfgs = [
    #(cfgNewsAndData, 'news_harddata'),
    (cfgData, 'harddata_only'),
    (cfgNews, 'news_only'),
    #(randomCfg, 'random')
]

llmModifiers = ['']#['_LLM_2013']#''

periods = ['1 week', '1 month', '2 months', '3 months', '4 months', '5 months', '6 months', '1 year']
#periods = [ '1 week', '1 month', '2 months', '3 months', '4 months', '5 months', '6 months', '1 year', '1.5 years', '2 years', '3 years']
#periods = ['4 months', '5 months', '6 months', '1 year', '1.5 years', '2 years', '3 years']
#periods = ['1.5 years', '2 years', '3 years']
#periods = ['2 months']

factory = PromptBuilderFactory(promptLanguage)
surveyerFactory = SurveyerFactory(logger)
for llmModifier in llmModifiers:
    for j in range(len(models)):
        currentModel = models[j]
        surveyer = surveyerFactory.createLocalLLMSurveyer(currentModel, llmModifier)

        for surveyDate in surveyDates:

            for modifier in modifiers:
                for i in range(len(cfgs)):
                    for k in range(len(periods)):
                        currentPeriod = periods[k]
                        currentPrompt = cfgs[i][1]

                        if 'lag' in modifier and currentPrompt == 'harddata_only':
                            logger.logDebug(f'Skipping lag and harddata_only for model {currentModel}')
                            continue

                        experimentUniqueName=f'local_{currentModel}_llm_cbr_dates{modifier}{llmModifier}_emb_{currentPrompt}_{offsetDays}d_{currentPeriod}'
                        cfg = cfgs[i][0]
                        cfg.InflationExpectationsPeriod = currentPeriod

                        resultsFolder = Path('data/SurveyResults/')/experimentUniqueName
                        copyPromptTemplatesToFolder(Path('SurveyLogic/PromptBuilders/Prompts/'), resultsFolder / 'Prompts')

                        saveExperimentConfiguration(cfg, resultsFolder)
                        systemPromptBuilder, promptBuilder = factory.createCustomPromptBuilder(cfg)
                        surveySerializer = SurveySerializer(resultsFolder)

                        if 'lag' in modifier:
                            promptBuilder = LagDatePromptBuilder(promptBuilder, lagMonth)
                        elif modifier == '_const_date':
                            promptBuilder = ConstantDatePromptBuilder(promptBuilder, constantdate)
                        elif modifier == '':
                            promptBuilder = promptBuilder
                        else:
                            raise ValueError(f'Unknown modifier: {modifier}')

                        #runner = createAsyncSurveyRunner(profilesFolder, systemPromptBuilder, promptBuilder, surveySerializer, surveyer, profilesCount, logger)
                        runner = createSingleProfileBasedAsyncRunner(profilesFolder, systemPromptBuilder, promptBuilder, surveySerializer, surveyer, logger)
                        surveyResults = asyncio.run(runner.RunSurvey(surveyDate))
                        surveySerializer.saveSurvey(surveyResults, surveyDate)