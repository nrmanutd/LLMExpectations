import numpy as np
from xgboost import XGBRegressor

from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner


class XGBoostLearner(BaseLearner):
    def __init__(self, isDummy: bool):
        self.isDummy = isDummy

    def test(self, model, x_test):
        x_test = x_test.astype(np.float32)

        y_pred = model.predict(x_test)
        return y_pred

    def train(self, x_train, y_train):
        x_train = x_train.astype(np.float32)

        model = XGBRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=2,
            min_child_weight=1,
            subsample=0.9,
            colsample_bytree=1.0,
            reg_lambda=5.0,
            reg_alpha=0.0,
            tree_method="hist",
            n_jobs=1,
            random_state=42,
        )

        #model = XGBRegressor(
        #    n_estimators=100,
        #    learning_rate=0.03,
        #    max_depth=2,
        #    min_child_weight=5,
        #    subsample=1.0,
        #    colsample_bytree=1.0,
        #    reg_lambda=10.0,
        #    reg_alpha=0.1,
        ##    tree_method="hist",
        #    n_jobs=1,
        #    random_state=42,
        #)

        # 3. Обучаем с early stopping на валидации
        model.fit(
            x_train, y_train,
            eval_set=[(x_train, y_train)],  # лучше — отдельный валидационный набор
            verbose=False,
        )

        return model