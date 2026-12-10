from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.BaseVariablesProvider import \
    BaseVariablesProvider


class SurveyVariableProvider(BaseVariablesProvider):
    def __init__(self, variables: list[str]):
        self.variables = variables

    def getBaseVariables(self, configuration: str) -> list[str]:
        return self.variables.copy()