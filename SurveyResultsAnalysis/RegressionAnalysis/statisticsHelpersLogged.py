"""Поместите рядом с ForecastRobustness.py (версия с start_run и JSONL).

В buildRegressionSummary.py:
    from SurveyResultsAnalysis.RegressionAnalysis.ForecastRobustness import ForecastRobustness
    from SurveyResultsAnalysis.RegressionAnalysis.statisticsHelpersLogged import process_one_j

    # Один раз до всех циклов и Parallel:
    run = ForecastRobustness.start_run(outputFolder, "IE_AR2_EN_CBR-Hard")
    # Внутри Parallel:
    delayed(process_one_j)(
        j, survey, surveyRegressionService, targetModelVariables, baseModelVariables,
        isOOS, isExpandingOOS, cutoff_date, currentStepsAhead,
        calculateJustLLM, logger, modelKey,
        run=run, meta=dict(target=var, source=str(modelFolder),
                           method=learnerName, features=forecasting_data)
    )

Для текущего эксперимента с AR: calculateJustLLM=False.
Сравнение и логирование в одном файле в режиме expanding OOS.
True: только факт, прогноз, его ошибка и RMSE, без сравнения модели с самой собой.
"""
import numpy as np

from .ForecastRobustness import ForecastRobustness, process_one_j_logged, _append


def process_one_j(j, survey, surveyRegressionService, targetModelVariables,
                  baseModelVariables, isOOS, isExpandingOOS, cutoff_date,
                  nStepsAhead, calculateJustLLM=False, logger=None, modelKey=None,
                  *, run=None, meta=None, model_key=None, scale=100., unit="п.п."):
    """Старые 12 аргументов сохранены. run и meta передаются по имени.
    Поддерживается также вызов (..., nStepsAhead, logger, run=..., model_key=...).
    llmRMSE возвращается в исходных единицах, в журнале используется scale.
    """
    if not isinstance(calculateJustLLM, (bool, np.bool_)):
        if (calculateJustLLM is None or hasattr(calculateJustLLM, "logDebug")) and logger is None and model_key is not None:
            logger, calculateJustLLM = calculateJustLLM, False
        else:
            raise TypeError("calculateJustLLM должен быть bool. Передайте logger по имени.")
    if modelKey is not None and model_key is not None and model_key != modelKey:
        raise ValueError("Переданы разные modelKey и model_key.")
    name = modelKey if modelKey is not None else model_key
    h = int(nStepsAhead[j])
    svc = surveyRegressionService
    expanding = isOOS and isExpandingOOS
    details = dict(meta or {}, calculateJustLLM=bool(calculateJustLLM))
    if expanding:
        if run is None or name is None:
            raise ValueError("Передайте run=... из start_run и modelKey для общего журнала.")
        if not calculateJustLLM:
            # Вычисляет LOO, LOYO, DM и CW один раз и пишет одну строку.
            return process_one_j_logged(
                j, survey, svc, targetModelVariables, baseModelVariables,
                isOOS, isExpandingOOS, cutoff_date, nStepsAhead, logger,
                run=run, model_key=name, meta=details, scale=scale, unit=unit,
                save_png=False)

    # Остальные режимы: как в исходном коде, отчёт нужен только для expanding OOS.
    ty, tr, tm, _ = svc.fitWithConfig(
        survey, targetModelVariables, isOOS, isExpandingOOS,
        cutoff_date=cutoff_date, nMonth=h)
    if not ty.index.equals(tr.index) or not ty.index.is_unique:
        raise ValueError("Разные или неоднозначные даты факта и прогноза.")
    e = ty - tr
    if not np.isfinite(e.to_numpy()).all():
        raise ValueError("В прогнозе или факте есть NaN/inf.")
    result = dict(llmRMSE=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,
                  relativeRMSEGain=np.nan, minloo=np.nan, loom=np.nan,
                  shareOfLLMBetter=np.nan, shareOfBestPoint=np.nan,
                  pValueCWTest=np.nan, pValueDBTest=np.nan, adjRSquared=None)
    if calculateJustLLM:
        if expanding:
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("scale должен быть положительным и конечным.")
            months = ForecastRobustness.target_months_from_audit(svc).reindex(ty.index)
            if months.isna().any():
                raise ValueError("Не для всех прогнозов найден целевой месяц.")
            learner = getattr(svc, "learner", None)
            details.update(model_key=str(name), cutoff=cutoff_date,
                           learner=type(learner).__name__,
                           params={k: getattr(learner, k) for k in
                                   ("fraction", "l1_ratio", "hd_fraction", "hd_l1_ratio")
                                   if hasattr(learner, k)})
            path, _ = _append(run, dict(
                status="llm_only", title=f"{name} | nMonth={h}", horizon=h,
                meta=details, summary=dict(n_obs=len(e), scale=scale, unit=unit,
                                            full_rmse_llm=result["llmRMSE"]*scale),
                errors=dict(oos_label=ty.index.astype(str).tolist(), month=months.astype(str).tolist(),
                            actual=(ty*scale).tolist(), forecast_llm=(tr*scale).tolist(),
                            e_llm=(e*scale).tolist())))
            if logger is not None:
                logger.logDebug(f"{name} | nMonth={h} | LLM only: {path}")
        return result if len(e) >= 10 else None

    by, br, bm, _ = svc.fitBaseVariablesWithConfig(
        survey, baseModelVariables, isOOS, isExpandingOOS,
        cutoff_date=cutoff_date, nMonth=h)
    if not ty.equals(by) or not ty.index.equals(br.index):
        raise ValueError("Факты или даты базы отличаются от полной модели.")
    if len(e) < 10:
        return None
    fr = ForecastRobustness(e, by-br, horizon=h)
    _, loo = fr.leave_one_out_gain()
    gain = loo["full_gain"]
    result.update(relativeRMSEGain=1-np.sqrt(max(0., 1-gain)),
                  minloo=loo["loo_min"], loom=loo["loo_median"],
                  shareOfLLMBetter=loo["share_positive"],
                  shareOfBestPoint=(gain-loo["loo_min"])/gain if gain != 0 else np.nan,
                  pValueCWTest=fr.clark_west_test()["p_value_one_sided"],
                  pValueDBTest=fr.diebold_mariano_test()["p_value_one_sided"],
                  adjRSquared=(tm.rsquared_adj-bm.rsquared_adj) if not isOOS else None)
    return result

