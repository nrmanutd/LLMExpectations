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
from SurveyLogic.surveyHelpers import createAsyncSurveyRunner, extractDatesFromFile, copyPromptTemplatesToFolder, \
    getDatesRowWithMonthlyStep, getDatesRowWithWeeklyStep
from experimentsConfiguration import ExperimentsConfiguration

offsetDays = -6
experimentUniqueName=f'mlcluster_llama_async_hard_data_only_{offsetDays}d_test'
profilesFolder = Path('./data/Target profiles')
profilesCount = 100
resultsFolder = Path('data/SurveyResults/')/experimentUniqueName
copyPromptTemplatesToFolder(Path('SurveyLogic/PromptBuilders/Prompts/'), resultsFolder/'Prompts')

surveyDates = extractDatesFromFile(configuration.inflationSurveysDates, offsetDays=offsetDays, start_date=datetime.strptime('2026.08.01', '%Y.%m.%d'))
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
    useNews=False,
    useANews=False
    )

saveExperimentConfiguration(cfg, resultsFolder)

factory = PromptBuilderFactory()
systemPromptBuilder, promptBuilder = factory.createCustomPromptBuilder(cfg)
logger = SimpleLogger()

#surveyer = AsyncSurveyer(modelToUse='google/gemma-3-27b-it', key=mlcluster_key, logger=logger, baseUrl=configuration.mlclusterUrl)
#surveyer = AsyncSurveyer(modelToUse='Qwen/Qwen3.8-27B', key=mlcluster_key, logger=logger, baseUrl=configuration.mlclusterUrl, maxAttempts=10)
#surveyer = AsyncSurveyer(modelToUse='qwen3.8-27b', key=bothub_key, logger=logger, baseUrl=configuration.bothubUrl)
#surveyer = AsyncSurveyer(modelToUse='gemma-3-27b-it', key=bothub_key, logger=logger, baseUrl=configuration.bothubUrl)
surveyer = AsyncSurveyer(modelToUse='llama-3.3-70b-instruct', key=bothub_key, logger=logger, baseUrl=configuration.bothubUrl, maxAttempts=100)
#deepseek-chat-v3-0324
#surveyer = AsyncSurveyer(modelToUse='qwen3.6-27b', key=aitunnel_key, logger=logger, baseUrl=configuration.aitunnelUrl, maxAttempts=100)
#surveyer = StubSurveyer()

surveySerializer = SurveySerializer(resultsFolder)

for surveyDate in surveyDates:
    runner = createAsyncSurveyRunner(profilesFolder, systemPromptBuilder, promptBuilder, surveySerializer, surveyer, profilesCount,
                                     logger)
    surveyResults = asyncio.run(runner.RunSurvey(surveyDate))
    surveySerializer.saveSurvey(surveyResults, surveyDate)
