"""Прогноз последним Y из текущего обучающего окна (expanding OOS)."""

from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner


class RandomWalkLearner(BaseLearner):

    def __init__(self, isDummy: bool = False):
        self.isDummy = isDummy

    def train(self, x_train, y_train):
        return None

    def test(self, model, x_test):
        return x_test[:, 0].astype(float, copy=True)
