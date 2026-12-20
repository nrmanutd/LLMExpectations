from abc import ABC

from Configuration import configuration
from Configuration.configuration import bothub_key, mlcluster_key, aitunnel_key
from Logging.BaseLogger import BaseLogger
from SurveyLogic.Surveyers.AsyncSurveyer import AsyncSurveyer
from SurveyLogic.Surveyers.BaseSurveyer import BaseSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.ChronoGPTSurveyer import ChronoGPTSurveyer
from SurveyLogic.Surveyers.LocalModelSurveyers.ChronoLogic.ChronoGPTSurveyer import ChronoGPTSurveyer2
from SurveyLogic.Surveyers.LocalModelSurveyers.DatedGPTSurveyer import DatedGPTSurveyer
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

    def createDatedGPTSurveyer(self):
        return DatedGPTSurveyer(configuration.datedGptPath, self.logger, scoring_backend='trie', debug=False, save_embedding=True, save_numeric_distribution=True)

    def createChronoGPTSurveyer(self):
        return ChronoGPTSurveyer(configuration.chronoPath, self.logger, temperature=0.3, trace_full=True, max_new_tokens=24, scoring_backend='trie', debug=False, save_embedding=True, save_numeric_distribution=True)

    def createPITSurveyer(self):
        return PITSurveyer(configuration.pitPath, self.logger, scoring_backend='trie', precision='fp16_offload', residual_fp32=True, rms_norm_fp32=False, debug_nan=False, debug_rms_norm=False, save_embedding=True, save_numeric_distribution=True)

    def createLocalLLMSurveyer(self, model: str):
        if model == 'datedgpt':
            return self.createDatedGPTSurveyer()
        elif model == 'chrono':
            return self.createChronoGPTSurveyer()
        elif model == 'pit':
            return self.createPITSurveyer()
        else:
            raise ValueError(f'Incorrect model name: {model}')

    def createRandomSurveyer(self, model: str):
        embeddingDim = int(model.replace('random_', ''))
        return RandomSurveyer(embeddingDim)

    def createStubSurveyer(self) -> BaseSurveyer:
        return StubSurveyer()