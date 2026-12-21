"""Прогноз последним Y из текущего обучающего окна (expanding OOS)."""

import numpy as np

from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner


class RandomWalkLearner(BaseLearner):
    """Для уровней ИО и накопленного CPI (isDelta=False, YT=0).

    train получает только известные цели, упорядоченные по времени.
    При пропусках последняя цель в train может быть старше последней
    публикации. В fixed split прогноз постоянен для всего тестового блока.
    """

    def __init__(self, isDummy=False):
        self.isDummy = isDummy

    def train(self, x_train, y_train):
        y = np.asarray(y_train, dtype=np.float64)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != 1 or not y.size or not np.isfinite(y).all():
            raise ValueError("Нужен конечный непустой y_train формы (n,) или (n, 1).")
        return float(y[-1])

    def test(self, model, x_test):
        return np.full(len(x_test), model, dtype=np.float64)
