"""Надстройка над календарной версией SurveyRegressionService."""
import pandas as pd

from SurveyResultsAnalysis.RegressionAnalysis.SurveyRegressionService import SurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.Learning.RWXGBoostLearner import RWXGBoostLearner


class RWXGBoostIERegressionService(SurveyRegressionService):
    """Используйте fit_pair_oos либо обычный process_one_j с expanding OOS.

    base_mode="xgb": база — RW + XGBoost без LLM.
    base_mode="rw": база — чистый RW. В обоих режимах сохраняются даты базы.
    """

    def __init__(self, datasetCreator, logger=None, *, base_mode="xgb",
                 weight=1.0, embeddings_only=False, **kwargs):
        if datasetCreator.targetVariable != "IE" or datasetCreator.isDelta:
            raise ValueError("Нужны targetVariable='IE' и isDelta=False.")
        if base_mode not in ("xgb", "rw"):
            raise ValueError("base_mode: 'xgb' или 'rw'.")
        if embeddings_only and base_mode != "rw":
            raise ValueError("Поправку только по эмбеддингам сравнивайте с base_mode='rw'.")
        # Две роли. Конкретный learner создаётся, когда известен порядок столбцов.
        super().__init__(datasetCreator, "full", "base", logger, **kwargs)
        self.base_mode = base_mode
        self.weight = weight
        self.embeddings_only = embeddings_only
        self.last_forecasts = {}

    def _data(self, survey, vars, nMonth):
        names = tuple(vars[0])
        target = vars[1] if isinstance(vars[1], str) else list(vars[1])
        if "X01" not in names or target not in ("Y", ["Y"]):
            raise ValueError("Для IE в уровнях нужны цель Y и X01 среди признаков.")
        df, x, y, dummy = super()._data(survey, vars, nMonth)
        ready = pd.to_datetime(df["source_X01_available"])
        valid = (ready.notna() & (ready <= df.D)
                 & (df.source_X01_month == df.ie_lag_month)
                 & (df.ie_lag_month < df.origin_month))
        if not valid.all() or (df.YT != 0).any():
            raise ValueError("Проверьте доступность X01 и YT=0.")
        df.attrs["rw_columns"] = names
        return df, x, y, dummy

    def _run_jobs(self, df, x, y, dummy, jobs, learner):
        base = learner == "base"
        names = df.attrs["rw_columns"]
        if base and any(c.startswith(("X_emb_", "X_dist_")) or c == "X3" for c in names):
            raise ValueError("В базовой спецификации обнаружены признаки LLM.")
        fitted_by = RWXGBoostLearner(
            isDummy=dummy is not None, feature_names=names,
            weight=0.0 if base and self.base_mode == "rw" else self.weight,
            embeddings_only=self.embeddings_only and not base)
        result = super()._run_jobs(df, x, y, dummy, jobs, fitted_by)
        actual, forecast, _, _ = result
        panel = df.iloc[[i for i, _ in jobs]][
            ["D", "origin_month", "target_month", "target_available_date",
             "source_X01_month", "source_X01_available", "X01"]].copy()
        panel = panel.rename(columns={"X01": "rw"}).set_index("D")
        panel["actual"] = actual.to_numpy()
        panel["forecast"] = forecast.to_numpy()
        panel["train_n"] = [len(tr) for _, tr in jobs]
        self.last_forecasts[learner] = panel
        return result

    def compare(self, survey, targetModelVariables, baseModelVariables,
                nMonth=1, cutoff_date=None):
        """Три ряда на одних датах, в долях. RMSE в п.п. = 100 * RMSE."""
        full, base = map(lambda spec: list(spec[0]), (targetModelVariables, baseModelVariables))
        if [c for c in full if not c.startswith(("X_emb_", "X_dist_")) and c != "X3"] != base:
            raise ValueError("Общие колонки должны совпадать по именам и порядку.")
        self.last_forecasts.clear()
        self.fit_pair_oos(survey, targetModelVariables, baseModelVariables,
                          nMonth=nMonth, cutoff_date=cutoff_date)
        first, second = self.last_forecasts["full"], self.last_forecasts["base"]
        if not first.drop(columns="forecast").equals(second.drop(columns="forecast")):
            raise ValueError("Разные календарь, размер обучения, факт или RW.")
        result = first.rename(columns={"forecast": "full"})
        result["base"] = second["forecast"]
        return result

    def fit(self, *args, **kwargs):
        raise ValueError("Используйте expanding OOS.")

    def fit_oos_fixedsplit(self, *args, **kwargs):
        raise ValueError("Используйте expanding OOS.")
