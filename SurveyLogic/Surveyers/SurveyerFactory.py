from abc import ABC

from Configuration import configuration
from Configuration.configuration import bothub_key, mlcluster_key, aitunnel_key
from Logging.BaseLogger import BaseLogger
from SurveyLogic.Surveyers.AsyncSurveyer import AsyncSurveyer
from SurveyLogic.Surveyers.BaseSurveyer import BaseSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.ChronoGPTSurveyer import ChronoGPTSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.ChronoLogic.ChronoGPTSurveyer import ChronoGPTSurveyer2
from SurveyLogic.Surveyers.LocalModelSurveyers.DatedGPTContextSurveyer import DatedGPTContextSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.DatedGPTSurveyer import DatedGPTSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.PIT15BSurveyer import PIT15BSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.PITSurveyer import PITSurveyer
from SurveyLogic.Surveyers.RandomSurveyer import RandomSurveyer
from SurveyLogic.Surveyers.StubSurveyer import StubSurveyer


class SurveyerFactory(ABC):
    def __init__(self, logger: BaseLogger):
        self.logger = logger

    def createAsyncBothubSurveyer(self, model: str, maxAttempts=100) -> AsyncSurveyer:
        return AsyncSurveyer(modelToUse=model, key=bothub_key, logger=self.logger, baseUrl=configuration.bothubUrl, maxAttempts=maxAttempts)

    def createAsyncMLClusterSurveyer(self, model: str, maxAttempts=10) -> AsyncSurveyer:
        return AsyncSurveyer(modelToUse=model, key=mlcluster_key, logger=self.logger, baseUrl=configuration.mlclusterUrl, maxAttempts=maxAttempts)

    def createAsyncAITunnelSurveyer(self, model: str, maxAttempts=100) -> AsyncSurveyer:
        return AsyncSurveyer(modelToUse=model, key=aitunnel_key, logger=self.logger, baseUrl=configuration.aitunnelUrl, maxAttempts=maxAttempts)

    def createDatedGPTSurveyer(self, years: list[int]):
        #return DatedGPTSurveyer(configuration.datedGptPath, self.logger, scoring_backend='trie', debug=False, save_embedding=True, save_numeric_distribution=True, fixedYears=years)

        return DatedGPTContextSurveyer(configuration.datedGptPath, self.logger, scoring_backend='trie', debug=False, save_embedding=True, save_numeric_distribution=True, fixedYears=years)

    def createChronoGPTSurveyer(self, years: list[int]):
        return ChronoGPTSurveyer(configuration.chronoPath, self.logger, temperature=0.3, trace_full=True, max_new_tokens=24, scoring_backend='trie', debug=False, save_embedding=True, save_numeric_distribution=True, fixedYears=years)

    def createPITSurveyer(self, years: list[int]):
        return PITSurveyer(configuration.pitPath, self.logger, scoring_backend='trie', precision='fp16_offload', residual_fp32=True, rms_norm_fp32=False, debug_nan=False, debug_rms_norm=False, save_embedding=True, save_numeric_distribution=True, fixedYears=years)

    def createPIT15Surveyer(self, years: list[int]):
        return PIT15BSurveyer(configuration.pit15Path, self.logger, scoring_backend='auto', size='1.5b', precision='fp16_offload', mode="distribution", numeric_min=-10, numeric_max=100, statistic="mean", save_embedding=True, save_numeric_distribution=True, fixedYears=years)

    def createPIT4Surveyer(self, years: list[int]):
        return PIT15BSurveyer(configuration.pit4Path, self.logger, scoring_backend='auto', size='4b', precision='fp16_offload', mode="distribution", numeric_min=-10, numeric_max=100, statistic="mean", save_embedding=True, save_numeric_distribution=True, fixedYears=years)

    def createLocalLLMSurveyer(self, model: str, llmModifier: str = ''):
        fixedYears = [int(llmModifier.replace('_LLM_', ''))] if llmModifier != '' else []

        if model == 'datedgpt':
            return self.createDatedGPTSurveyer(fixedYears)
        elif model == 'chrono':
            return self.createChronoGPTSurveyer(fixedYears)
        elif model == 'pit':
            return self.createPITSurveyer(fixedYears)
        elif model == 'pit15':
            return self.createPIT15Surveyer(fixedYears)
        elif model == 'pit4':
            return self.createPIT4Surveyer(fixedYears)
        else:
            raise ValueError(f'Incorrect model name: {model}')

    def createRandomSurveyer(self, model: str):
        embeddingDim = int(model.replace('random_', ''))
        return RandomSurveyer(embeddingDim)

    def createStubSurveyer(self) -> BaseSurveyer:
        return StubSurveyer()