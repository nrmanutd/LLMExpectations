import math
import time
import numpy as np

from Logging.BaseLogger import BaseLogger
from SurveyResultsAnalysis.RegressionAnalysis.BaseSurveyRegressionService import BaseSurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.ForecastRobustness import ForecastRobustness


def process_one_j(j, survey, surveyRegressionService: BaseSurveyRegressionService, targetModelVariables, baseModelVariables,
                  isOOS, isExpandingOOS, cutoff_date, nStepsAhead, calculateJustLLM, logger: BaseLogger, modelKey):
    curNMonth = nStepsAhead[j]
    logger.logDebug(f'nStepsAhead = {curNMonth}...')

    print(baseModelVariables[0])
    print([x for x in targetModelVariables[0] if not x.startswith(('X_emb_', 'X_dist_'))])
    print(baseModelVariables[1], targetModelVariables[1])
    ty, tr, tm, tdates = surveyRegressionService.fitWithConfig(
        survey, targetModelVariables, isOOS, isExpandingOOS,
        cutoff_date=cutoff_date, nMonth=curNMonth)

    e_llm = ty - tr
    if calculateJustLLM:
        bm = tm
        by = ty.copy()
        br = tr.copy()
    else:
        by, br, bm, bdates = surveyRegressionService.fitBaseVariablesWithConfig(
        survey, baseModelVariables, isOOS, isExpandingOOS,
        cutoff_date=cutoff_date, nMonth=curNMonth)

    e_base = by - br

    logger.logDebug(f'Finished training for nStepsAhead = {curNMonth}...')

    llm_rmse = np.sqrt(np.mean(e_llm**2))

    if len(e_llm) < 10:
        return None  # сигнал «пропустить»

    fr = ForecastRobustness(e_llm, e_base, horizon=curNMonth)
    loo_results, loo = fr.leave_one_out_gain()
    cw = fr.clark_west_test()
    db = fr.diebold_mariano_test()

    if isOOS and isExpandingOOS:
        report = fr.save_time_report(
            output_dir="ForecastingResults/robustness",
            service=surveyRegressionService,
            scale=100,
            unit="п.п.",
            title=f"{modelKey} | nMonth={curNMonth}"
        )

        logger.logDebug(f"Excel: {report['xlsx']}")
        logger.logDebug(f"Plot: {report['png']}")

    sse = loo['full_gain_percent']
    relativeRMSEGainValue = 1 - math.sqrt(1 - sse/100)

    out = dict(
        relativeRMSEGain=relativeRMSEGainValue,
        llmRMSE=llm_rmse,
        minloo=loo['loo_min_percent'] / 100,
        loom=loo['loo_median'],
        shareOfLLMBetter=loo['share_positive'],
        shareOfBestPoint=(loo["full_gain"] - loo["loo_min"]) / loo["full_gain"],
        pValueCWTest=cw["p_value_one_sided"],
        pValueDBTest=db['p_value_one_sided'],
        adjRSquared=(tm.rsquared_adj - bm.rsquared_adj) if not isOOS else None,
    )
    return out