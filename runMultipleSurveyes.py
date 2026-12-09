import asyncio
from datetime import datetime
from pathlib import Path

from Configuration import configuration
from Configuration.configuration import mlcluster_key, bothub_key
from Logging.SimpleLogger import SimpleLogger
from SurveyExecutionTools.surveyExecutionHelpers import saveExperimentConfiguration
from SurveyLogic.PromptBuilders.PromptBuilderFactory import PromptBuilderFactory
from SurveyLogic.SurveyResultsSerialization.SurveySerializer import SurveySerializer
from SurveyLogic.Surveyers.AsyncSurveyer import AsyncSurveyer
from SurveyLogic.Surveyers.StubSurveyer import StubSurveyer
from SurveyLogic.Surveyers.SurveyerFactory import SurveyerFactory
from SurveyLogic.surveyHelpers import createAsyncSurveyRunner, extractDatesFromFile, copyPromptTemplatesToFolder, \
    getDatesRowWithMonthlyStep, getDatesRowWithWeeklyStep
from experimentsConfiguration import ExperimentsConfiguration

promptLanguage = 'en'
offsetDays = -6
experimentUniqueName=f'local_datedGPT_llm_news_harddata_{offsetDays}d'
profilesFolder = Path('./data/Target profiles')
profilesCount = 100
resultsFolder = Path('data/SurveyResults/')/experimentUniqueName
copyPromptTemplatesToFolder(Path('SurveyLogic/PromptBuilders/Prompts/'), resultsFolder/'Prompts')

surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays, start_date=datetime.strptime('2014.01.01', '%Y.%m.%d'))
#surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays)

#surveyDates = getDatesRowWithMonthlyStep('2020.12.01', '2021.01.01')
#surveyDates = getDatesRowWithWeeklyStep('2022.03.12', '2022.05.07')

cfg = ExperimentsConfiguration(
    useIndividualRLMSData=False,
    useFamilyInformation=False,
    useFamilyExpenses=False,
    useStateExpenses=False,
    useMarkerGoods=True,
    useEconomy=True,
    useRegionalInflation=True,
    useInflation=True,
    useKeyRateIncrements=True,
    usePreviousInflationExpectations=False,
    usePolitics=False,
    useNews=True,
    useANews=False
    )

saveExperimentConfiguration(cfg, resultsFolder)

factory = PromptBuilderFactory(promptLanguage)
systemPromptBuilder, promptBuilder = factory.createCustomPromptBuilder(cfg)
logger = SimpleLogger()

surveyerFactory = SurveyerFactory(logger)

#surveyer = surveyerFactory.createAsyncMLClusterSurveyer('google/gemma-3-27b-it')
#surveyer = surveyerFactory.createAsyncMLClusterSurveyer('Qwen/Qwen3.8-27B')

#surveyer = surveyerFactory.createAsyncBothubSurveyer('qwen3.8-27b')
#surveyer = surveyerFactory.createAsyncBothubSurveyer('gemma-3-27b-it')
#surveyer = surveyerFactory.cre ateAsyncBothubSurveyer('llama-3.3-70b-instruct')
#deepseek-chat-v3-0324

#surveyer = surveyerFactory.createAsyncAITunnelSurveyer('qwen3.6-27b')
surveyer = surveyerFactory.createDatedGPTSurveyer()
#surveyer = surveyerFactory.createChronoGPTSurveyer()
#surveyer = surveyerFactory.createPITSurveyer()
#surveyer = surveyerFactory.createStubSurveyer()

surveySerializer = SurveySerializer(resultsFolder)

for surveyDate in surveyDates:
    runner = createAsyncSurveyRunner(profilesFolder, systemPromptBuilder, promptBuilder, surveySerializer, surveyer, profilesCount,
                                     logger)
    surveyResults = asyncio.run(runner.RunSurvey(surveyDate))
    surveySerializer.saveSurvey(surveyResults, surveyDate)
