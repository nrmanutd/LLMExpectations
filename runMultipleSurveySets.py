import asyncio
from datetime import datetime
from pathlib import Path

from Configuration import configuration
from Logging.SimpleLogger import SimpleLogger
from SurveyExecutionTools.surveyExecutionHelpers import saveExperimentConfiguration
from SurveyLogic.PromptBuilders.PromptBuilderFactory import PromptBuilderFactory
from SurveyLogic.SurveyResultsSerialization.SurveySerializer import SurveySerializer
from SurveyLogic.Surveyers.SurveyerFactory import SurveyerFactory
from SurveyLogic.surveyHelpers import createAsyncSurveyRunner, extractDatesFromFile, copyPromptTemplatesToFolder
from experimentsConfiguration import ExperimentsConfiguration

promptLanguage = 'en'
offsetDays = -6
profilesFolder = Path('./data/Target profiles')
profilesCount = 100

surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays, start_date=datetime.strptime('2025.01.01', '%Y.%m.%d'))
#surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays, start_date=datetime.strptime('2014.01.01', '%Y.%m.%d'), end_date=datetime.strptime('2014.04.01', '%Y.%m.%d'))
#surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays)

#surveyDates = getDatesRowWithMonthlyStep('2020.12.01', '2021.01.01')
#surveyDates = getDatesRowWithWeeklyStep('2022.03.12', '2022.05.07')

#models = ['datedgpt', 'chrono', 'pit']
models = ['pit']

#experimentNamesTemplate = ['news_harddata', 'news_only', 'harddata_only']
experimentNamesTemplate = ['harddata_only']
cfgNewsAndData = ExperimentsConfiguration(
    useMarkerGoods=True,
    useEconomy=True,
    useRegionalInflation=True,
    useInflation=True,
    useKeyRateIncrements=True,
    useNews=True,
    )

cfgNews = ExperimentsConfiguration(useNews=True)
cfgData = ExperimentsConfiguration(
    useMarkerGoods=True,
    useEconomy=True,
    useRegionalInflation=True,
    useInflation=True,
    useKeyRateIncrements=True,
    )

#cfgs = [cfgNewsAndData, cfgNews, cfgData]
cfgs = [cfgData]

for j in range(len(models)):
    for i in range(len(cfgs)):
        currentModel = models[j]
        experimentUniqueName=f'local_{currentModel}_llm_emb_{experimentNamesTemplate[i]}_{offsetDays}d'
        cfg = cfgs[i]

        resultsFolder = Path('data/SurveyResults/')/experimentUniqueName
        copyPromptTemplatesToFolder(Path('SurveyLogic/PromptBuilders/Prompts/'), resultsFolder / 'Prompts')

        saveExperimentConfiguration(cfg, resultsFolder)
        factory = PromptBuilderFactory(promptLanguage)
        systemPromptBuilder, promptBuilder = factory.createCustomPromptBuilder(cfg)
        logger = SimpleLogger()

        surveyerFactory = SurveyerFactory(logger)

        #surveyer = surveyerFactory.createDatedGPTSurveyer()
        #surveyer = surveyerFactory.createChronoGPTSurveyer()
        #surveyer = surveyerFactory.createPITSurveyer()
        #surveyer = surveyerFactory.createStubSurveyer()
        surveyer = surveyerFactory.createLocalLLMSurveyer(currentModel)

        surveySerializer = SurveySerializer(resultsFolder)

        for surveyDate in surveyDates:
            runner = createAsyncSurveyRunner(profilesFolder, systemPromptBuilder, promptBuilder, surveySerializer, surveyer, profilesCount,
                                             logger)
            surveyResults = asyncio.run(runner.RunSurvey(surveyDate))
            surveySerializer.saveSurvey(surveyResults, surveyDate)
