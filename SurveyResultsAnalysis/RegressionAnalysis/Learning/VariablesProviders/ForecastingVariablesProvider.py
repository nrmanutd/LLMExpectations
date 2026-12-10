from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.BaseVariablesProvider import BaseVariablesProvider


class ForecastingVariablesProvider(BaseVariablesProvider):
    def getBaseVariables(self, configuration: str) -> list[str]:
        pass