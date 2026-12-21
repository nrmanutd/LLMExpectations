import asyncio
from datetime import datetime
from pathlib import Path

from Configuration import configuration
from Logging.SimpleLogger import SimpleLogger
from SurveyExecutionTools.surveyExecutionHelpers import saveExperimentConfiguration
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

surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays, start_date=datetime.strptime('2014.01.01', '%Y.%m.%d'))
#surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays, start_date=datetime.strptime('2021.07.01', '%Y.%m.%d'), end_date=datetime.strptime('2021.10.01', '%Y.%m.%d'))
#surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays)

#surveyDates = getDatesRowWithMonthlyStep('2020.12.01', '2021.01.01')
#surveyDates = getDatesRowWithWeeklyStep('2022.03.12', '2022.05.07')

models = ['pit', 'chrono', 'datedgpt']
#models = ['datedgpt', 'chrono']
#models = ['pit']
#models = ['random_2048', 'random_1536', 'random_4096']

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
    #(cfgData, 'harddata_only'),
    (cfgNews, 'news_only'),
    #(randomCfg, 'random')
]

periods = ['1 week', '1 month', '2 months', '3 months', '4 months', '5 months', '6 months', '1 year']
#periods = [ '1 week', '1 month', '2 months', '3 months', '4 months', '5 months', '6 months', '1 year', '1.5 years', '2 years', '3 years']
#periods = ['4 months', '5 months', '6 months', '1 year', '1.5 years', '2 years', '3 years']
#periods = ['1.5 years', '2 years', '3 years']
#periods = ['2 months']

for j in range(len(models)):
    for i in range(len(cfgs)):
        for k in range(len(periods)):
            currentPeriod = periods[k]
            currentModel = models[j]
            experimentUniqueName=f'local_{currentModel}_llm_cbr_emb_{cfgs[i][1]}_{offsetDays}d_{currentPeriod}'
            cfg = cfgs[i][0]
            cfg.InflationExpectationsPeriod = currentPeriod

            resultsFolder = Path('data/SurveyResults/')/experimentUniqueName
            copyPromptTemplatesToFolder(Path('SurveyLogic/PromptBuilders/Prompts/'), resultsFolder / 'Prompts')

            saveExperimentConfiguration(cfg, resultsFolder)
            factory = PromptBuilderFactory(promptLanguage)
            systemPromptBuilder, promptBuilder = factory.createCustomPromptBuilder(cfg)

            surveyerFactory = SurveyerFactory(logger)
            surveyer = surveyerFactory.createLocalLLMSurveyer(currentModel)

            surveySerializer = SurveySerializer(resultsFolder)

            for surveyDate in surveyDates:
                #runner = createAsyncSurveyRunner(profilesFolder, systemPromptBuilder, promptBuilder, surveySerializer, surveyer, profilesCount, logger)
                runner = createSingleProfileBasedAsyncRunner(profilesFolder, systemPromptBuilder, promptBuilder, surveySerializer, surveyer, logger)
                surveyResults = asyncio.run(runner.RunSurvey(surveyDate))
                surveySerializer.saveSurvey(surveyResults, surveyDate)
