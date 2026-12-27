import re
from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.SurveyVariableProvider import \
    SurveyVariableProvider


def getTotalNumberOfTokens(modelKey) -> int:
    if 'DatedGPT' in modelKey:
        return 2048

    if 'Chrono' in modelKey:
        return 1536

    if 'PITGPT 4b' or 'PITGPT base 4b' in modelKey:
        return 4096

    if 'PITGPT 1.5b' in modelKey:
        return 1536

    if 'RandomGen' in modelKey:
        match = re.search(r"RandomGen\s+(\d+)_", modelKey)
        dim = int(match.group(1))
        return dim

    if 'random' in modelKey:
        dim = modelKey.replace('Random ', '').replace(' (random, 7d)', '')
        return int(dim)

    raise ValueError(f'Incorrect modelKey {modelKey} for context')

class VariablesProviderFactory:
    @staticmethod
    def createForecastingVariablesProvider(dataType: str, modelKey: str):
        if dataType == 'survey':
            return SurveyVariableProvider(['X3'])

        if 'embeddings' in dataType:
            if 'DatedGPT' not in modelKey and 'Chrono' not in modelKey and 'PIT' not in modelKey and 'random' not in modelKey:
                raise ValueError(f'Embeddings are not supported for modelKey {modelKey}')

            result = []
            if 'survey' in dataType:
                result.append('X3')

            contextLength = getTotalNumberOfTokens(modelKey)
            for i in range(contextLength):
                result.append(f'X_emb_{i}')

            return SurveyVariableProvider(result)

        if 'distributions' in dataType:
            if 'DatedGPT' not in modelKey and 'Chrono' not in modelKey and 'PIT' not in modelKey:
                raise ValueError(f'Embeddings are not supported for modelKey {modelKey}')

            result = []
            if 'survey' in dataType:
                result.append('X3')

            for i in range(111):
                result.append(f'X_dist_{i}')

            return SurveyVariableProvider(result)

        raise ValueError(f'Incorrect datatype {dataType} for modelKey {modelKey}')