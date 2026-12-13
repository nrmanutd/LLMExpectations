from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.BaseVariablesProvider import BaseVariablesProvider


class CompositeVariablesProvider(BaseVariablesProvider):
    def __init__(self, providers: list[BaseVariablesProvider]):
        self.providers = providers

    def getBaseVariables(self, configuration: str) -> list[str]:
        result = []

        for p in self.providers:
            result.extend(p.getBaseVariables(configuration))

        return list(dict.fromkeys(result))