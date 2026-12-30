"""IE in levels, expanding OOS. Put this file in SurveyResultsAnalysis/RegressionAnalysis/Learning.
Fixed: ARElasticNetLearner + existing SurveyRegressionService.
Optuna: use make_ar_service below. Requires a service with _run_jobs and target_available_date.
"""
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

from SurveyResultsAnalysis.RegressionAnalysis.Learning.BaseLearner import BaseLearner
from SurveyResultsAnalysis.RegressionAnalysis.SurveyRegressionService import SurveyRegressionService


@dataclass
class Model:
    coef: np.ndarray             # исходные единицы и порядок столбцов
    intercept: float
    alpha: float
    l1_ratio: float
    fraction: float
    active: int                 # ненулевые координаты эмбеддинга
    iterations: int


class ARElasticNetLearner(BaseLearner):
    """OLS по лагам и X7; штраф только по стандартизированным остаткам X_emb_*."""

    def __init__(self, isDummy, feature_names, *, fraction=0.5, l1_ratio=0.5,
                 max_iter=20000, tol=1e-6):
        self.names = tuple(feature_names)
        self.isDummy = bool(isDummy)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Нужны уникальные имена признаков.")
        if self.isDummy != ("X7" in self.names) or (self.isDummy and self.names[-1] != "X7"):
            raise ValueError("При isDummy=True нужен X7 последним, иначе X7 не нужен.")
        self.emb = [j for j, name in enumerate(self.names) if name.startswith("X_emb_")]
        self.base = [
            j for j, name in enumerate(self.names) if not name.startswith("X_emb_")]
        self.lags = {self.names[j] for j in self.base} - {"X7"}
        if self.lags not in ({"X01"}, {"X01", "X02"}):
            raise ValueError("Только X01, опционально X02, X7 и X_emb_*. Выключите HD и survey в регрессии.")
        if not (0 < fraction <= 1 and 0 < l1_ratio <= 1):
            raise ValueError("fraction и l1_ratio должны лежать в (0, 1].")
        self.fraction, self.l1_ratio = fraction, l1_ratio
        self.max_iter, self.tol = max_iter, tol

    def _matrix(self, x):
        a = np.asarray(x, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != len(self.names) or not np.isfinite(a).all():
            raise ValueError("Проверьте форму X, NaN и inf.")
        return a

    def _prepare(self, x, y):
        x = self._matrix(x)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if not len(y) or len(x) != len(y) or not np.isfinite(y).all():
            raise ValueError("Неверный y_train.")
        b = np.column_stack((np.ones(len(x)), x[:, self.base]))
        inv = np.linalg.pinv(b)
        beta = inv @ y
        resid = y - b @ beta
        if not self.emb:
            return beta, None
        e = x[:, self.emb]
        proj = inv @ e
        z = e - b @ proj
        sd = z.std(axis=0)
        keep = sd > 1e-10 * np.maximum(1.0, np.max(np.abs(e), axis=0))
        if not keep.any() or np.linalg.norm(resid) <= 1e-12 * np.linalg.norm(y):
            return beta, None
        z = np.asfortranarray(z[:, keep] / sd[keep])
        score = np.max(np.abs(z.T @ resid)) / len(y)
        return beta, (proj[:, keep], np.array(self.emb)[keep], z, sd[keep], resid, score)

    def _fit(self, prepared, fraction, l1_ratio):
        beta, data = prepared
        coef = np.zeros(len(self.names))
        alpha, steps = 0., 0
        if data is not None:
            proj, idx, z, sd, resid, score = data
            alpha = fraction * score / l1_ratio
            if fraction < 1 and alpha > 0:
                reg = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=False,
                                 tol=self.tol, max_iter=self.max_iter, selection="cyclic")
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    reg.fit(z, resid)
                gamma = reg.coef_ / sd
                coef[idx] = gamma
                beta = beta - proj @ gamma
                steps = reg.n_iter_
        coef[self.base] = beta[1:]
        return Model(coef, float(beta[0]), float(alpha), l1_ratio, fraction,
                     int(np.count_nonzero(coef[self.emb])), steps)

    def train(self, x_train, y_train):
        return self._fit(self._prepare(x_train, y_train), self.fraction, self.l1_ratio)

    def test(self, model, x_test):
        x = self._matrix(x_test)
        if self.isDummy:
            return model.intercept + x[:, :-1] @ model.coef[:-1]
        return model.intercept + x @ model.coef


class OptunaARService(SurveyRegressionService):
    """Подбор на ранее выданных датах, чьи цели уже известны. Только expanding OOS."""

    def __init__(self, *args, n_trials=12, min_validation=12, retune_every=6,
                 seed=42, **kwargs):
        super().__init__(*args, **kwargs)
        if min(n_trials, min_validation, retune_every) < 1:
            raise ValueError("Параметры поиска должны быть положительными.")
        self.n_trials = n_trials
        self.min_validation = min_validation
        self.retune_every = retune_every
        self.seed = seed
        self.last_en_audit = None

    def _data(self, survey, vars, nMonth):
        if tuple(vars[0]) not in (self.learner.names, self.baseLearner.names):
            raise ValueError("Изменился порядок колонок. Создайте сервис заново.")
        return super()._data(survey, vars, nMonth)

    def fit_oos_fixedsplit(self, *args, **kwargs):
        raise NotImplementedError("Нужен expanding OOS.")

    def fit(self, *args, **kwargs):
        raise NotImplementedError("Нужен expanding OOS.")

    def _run_jobs(self, df, x, y, dummy, jobs, learner):
        if learner is self.baseLearner:
            return super()._run_jobs(df, x, y, dummy, jobs, learner)
        import optuna
        if df.attrs.get("shuffle_hd") or not learner.emb:
            raise ValueError("Требуются эмбеддинги без перемешивания HD.")
        d = df.D.to_numpy()
        ready = df.target_available_date.to_numpy()
        if not np.all(np.diff(d) > np.timedelta64(0, "ns")):
            raise ValueError("Нужен хронологический порядок.")
        # params описывают долю порога, не абсолютный alpha.
        params = (1.0, 0.5)
        last_n = None
        prior, ids, preds, audit = [], [], [], []
        with threadpool_limits(limits=1, user_api="blas"):
            for i, train in jobs:
                if ids and i <= ids[-1]:
                    raise ValueError("OOS jobs должны идти по времени.")
                if not np.all((ready[train] <= d[i]) & (d[train] < d[i])):
                    raise ValueError("Есть ещё неизвестные цели в train.")
                valid = [(j, tr) for j, tr in prior if ready[j] <= d[i]]
                n = len(valid)
                tune = n >= self.min_validation and (last_n is None or n-last_n >= self.retune_every)
                if tune:
                    params = self._search(learner, valid, x, y, optuna)
                    last_n = n
                model = learner._fit(learner._prepare(x[train], y[train]), *params)
                pred = learner.test(model, x[i:i+1]).item()
                if not np.isfinite(pred):
                    raise ValueError("Прогноз не конечен.")
                ids.append(i)
                preds.append(pred)
                audit.append(dict(D=d[i], n_train=len(train), n_validation=n,
                                  last_known_validation=max((ready[j] for j, _ in valid), default=pd.NaT),
                                  tuned=tune, fraction=params[0], l1_ratio=params[1],
                                  alpha=model.alpha, active=model.active, iterations=model.iterations,
                                  forecast=pred))
                prior.append((i, train))
        self.last_en_audit = pd.DataFrame(audit)
        return self._result(df, np.asarray(ids), y, preds)

    def _search(self, learner, valid, x, y, optuna):
        # Не храним все большие матрицы за пределами одного подбора.
        folds = [(j, learner._prepare(x[tr], y[tr])) for j, tr in valid]
        def mse(fraction, ratio):
            errors = []
            for j, prepared in folds:
                model = learner._fit(prepared, fraction, ratio)
                errors.append(y[j] - learner.test(model, x[j:j+1]).item())
            return float(np.mean(np.square(errors)))

        def objective(trial):
            return mse(trial.suggest_float("fraction", 0.05, 0.95, log=True),
                       trial.suggest_categorical("l1_ratio", [0.1, 0.5, 0.9, 1.0]))

        baseline = mse(1., 0.5)
        sampler = optuna.samplers.TPESampler(seed=self.seed, n_startup_trials=5)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, n_jobs=1)
        if study.best_value >= baseline:
            return (1., 0.5)
        return (study.best_params["fraction"], study.best_params["l1_ratio"])


def make_ar_service(datasetCreator, targetModelVariables, baseModelVariables, logger=None,
                    *, tune=False, fraction=0.5, l1_ratio=0.5, **kwargs):
    """Сначала сформируйте списки признаков, включая X7, затем вызовите эту функцию."""
    if datasetCreator.targetVariable != "IE" or datasetCreator.isDelta:
        raise ValueError("Этот эксперимент рассчитан на IE в уровнях.")
    full, base = tuple(targetModelVariables[0]), tuple(baseModelVariables[0])
    if targetModelVariables[1] != baseModelVariables[1]:
        raise ValueError("Разные цели.")
    dummy = "X7" in base
    en = ARElasticNetLearner(dummy, full, fraction=fraction, l1_ratio=l1_ratio)
    ols = ARElasticNetLearner(dummy, base)
    if not en.emb or ols.emb or en.lags != ols.lags:
        raise ValueError("База и расширенная модель должны различаться только X_emb_*.")
    cls = OptunaARService if tune else SurveyRegressionService
    kwargs.setdefault("n_jobs", 1)
    return cls(datasetCreator, en, ols, logger, **kwargs)

