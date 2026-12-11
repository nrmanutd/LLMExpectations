import time

import numpy as np
import optuna
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import logging

from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner


class XGBoostHyperparametersLearner(BaseLearner):
    # Настройки эксперимента. Публичные сигнатуры остаются прежними.
    N_TRIALS = 30
    N_XGB_JOBS = 1
    CV_GAP = 0  # Для y_{t+h} из признаков в t может потребоваться h-1.
    MIN_CV_TRAIN = 10
    RANDOM_STATE = 42

    def __init__(self, isDummy: bool):
        self.isDummy = isDummy
        self.last_best_params_ = None
        self.last_cv_rmse_ = None
        optuna.logging.set_verbosity(optuna.logging.CRITICAL)
        logging.getLogger("optuna").disabled = True

    def test(self, model, x_test):
        x_test = np.asarray(x_test, dtype=np.float32).copy()
        if x_test.ndim == 1:
            x_test = x_test.reshape(1, -1)
        if self.isDummy:
            x_test[:, -1] = 0.0
        return model.predict(x_test)

    def _make_estimator(self, params):
        xgb = XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            max_bin=64,
            n_jobs=self.N_XGB_JOBS,
            random_state=self.RANDOM_STATE,
            verbosity=0,
            **params,
        )
        # В каждом CV-фолде StandardScaler обучается только на y_train фолда.
        # Это делает регуляризацию XGBoost сравнимой для IE и CPI разных масштабов.
        return TransformedTargetRegressor(
            regressor=xgb, transformer=StandardScaler()
        )

    def _cv_splits(self, n_samples):
        max_test_size = min(6, max(3, n_samples // 6))
        for n_splits in (3, 2):
            for test_size in range(max_test_size, 2, -1):
                first_train_size = n_samples - n_splits * test_size - self.CV_GAP
                if first_train_size >= self.MIN_CV_TRAIN:
                    return list(
                        TimeSeriesSplit(
                            n_splits=n_splits,
                            test_size=test_size,
                            gap=self.CV_GAP,
                        ).split(np.arange(n_samples))
                    )
        raise ValueError(
            f"Too few observations for time-series CV: "
            f"n_samples={n_samples}, gap={self.CV_GAP}. "
            f"Reduce CV_GAP only if that remains leakage-safe."
        )

    def train(self, x_train, y_train):
        #print(f'Training xgboost optuna')
        optuna.logging.set_verbosity(optuna.logging.CRITICAL)
        x_train = np.asarray(x_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if x_train.ndim != 2 or x_train.shape[0] != y_train.size:
            raise ValueError("x_train must have shape (n, p) and y_train shape (n,).")
        if not np.all(np.isfinite(y_train)):
            raise ValueError("y_train must not contain NaN or infinity.")

        folds = self._cv_splits(len(y_train))
        n_features = x_train.shape[1]

        def objective(trial):
            params = dict(
                n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
                learning_rate=trial.suggest_float(
                    "learning_rate", 0.015, 0.25, log=True
                ),
                max_depth=trial.suggest_int("max_depth", 1, 4),
                min_child_weight=trial.suggest_float(
                    "min_child_weight", 1.0, 8.0, log=True
                ),
                subsample=trial.suggest_float("subsample", 0.7, 1.0),
                reg_lambda=trial.suggest_float(
                    "reg_lambda", 0.01, 20.0, log=True
                ),
                reg_alpha=trial.suggest_float(
                    "reg_alpha", 1e-5, 3.0, log=True
                ),
            )
            if n_features > 3:
                params["colsample_bytree"] = trial.suggest_float(
                    "colsample_bytree", 0.7, 1.0
                )
            else:
                params["colsample_bytree"] = 1.0

            total_squared_error = 0.0
            total_valid_obs = 0
            for idx_fit, idx_valid in folds:
                x_valid = x_train[idx_valid].copy()
                if self.isDummy:
                    x_valid[:, -1] = 0.0

                estimator = self._make_estimator(params)
                estimator.fit(x_train[idx_fit], y_train[idx_fit])
                predictions = estimator.predict(x_valid)
                total_squared_error += float(
                    np.sum((y_train[idx_valid] - predictions) ** 2)
                )
                total_valid_obs += len(idx_valid)

            return total_squared_error / total_valid_obs

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(
                seed=self.RANDOM_STATE, n_startup_trials=8
            ),
        )
        tstart = time.time()
        #print(f'[{tstart:.2f}s] Starting optuna...')
        study.optimize(objective, n_trials=self.N_TRIALS, n_jobs=1)
        #print(f'[{time.time() - tstart:.2f}s] Finished optuna after starting at {tstart:.2f}...')

        best_params = dict(study.best_params)
        if n_features <= 3:
            best_params["colsample_bytree"] = 1.0

        self.last_best_params_ = best_params.copy()
        self.last_cv_rmse_ = float(np.sqrt(study.best_value))

        # ВАЖНО: финальная модель обучается заново на ВСЕХ доступных на t данных.
        #print(f'[{time.time() - tstart:.2f}s] Training new model on best parameters...')
        model = self._make_estimator(best_params)
        model.fit(x_train, y_train)
        #print(f'[{time.time() - tstart:.2f}s] Finished training new model on best parameters.')
        return model
