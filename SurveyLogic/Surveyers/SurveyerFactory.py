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

    def createDatedGPTSurveyer(self, modelDir: str):
        return DatedGPTSurveyer(modelDir, self.logger)

    def createChronoGPTSurveyer(self, modelDir: str):
        return ChronoGPTSurveyer(modelDir, self.logger, temperature=0.3, trace_full=True, max_new_tokens=24)
        #return ChronoGPTSurveyer2(modelDir, self.logger, max_new_tokens=8, temperature=0.7)

    def createPITSurveyer(self, modelDir: str):
        return PITSurveyer(modelDir, self.logger)

    def createStubSurveyer(self) -> BaseSurveyer:
        return StubSurveyer()