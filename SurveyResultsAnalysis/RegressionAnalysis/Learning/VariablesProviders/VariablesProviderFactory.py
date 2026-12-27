import re
from SurveyResultsAnalysis.RegressionAnalysis.Learning.VariablesProviders.SurveyVariableProvider import \
    SurveyVariableProvider


def getTotalNumberOfTokens(modelKey) -> int:
    if modelKey.startswith('DatedGPT'):
        return 2048

    if modelKey.startswith('Chrono'):
        return 1536

    if modelKey.startswith('PITGPT 4b') or modelKey.startswith('PITGPT base 4b'):
        return 4096

    if modelKey.startswith('PITGPT 1.5b'):
        return 1536

    if modelKey.startswith('RandomGen'):
        match = re.search(r"RandomGen\s+(\d+)_", modelKey)
        dim = int(match.group(1))
        return dim

    if modelKey.startswith('random'):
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
            print(f'Model: {modelKey}, contextLength: {contextLength}')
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