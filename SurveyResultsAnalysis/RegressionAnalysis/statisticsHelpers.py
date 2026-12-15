import math
import time
import numpy as np

from Logging.BaseLogger import BaseLogger
from SurveyResultsAnalysis.RegressionAnalysis.BaseSurveyRegressionService import BaseSurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.ForecastRobustness import ForecastRobustness


def process_one_j(j, survey, surveyRegressionService: BaseSurveyRegressionService, targetModelVariables, baseModelVariables,
                  isOOS, isExpandingOOS, cutoff_date, nStepsAhead, logger: BaseLogger):
    curNMonth = nStepsAhead[j]
    logger.logDebug(f'nStepsAhead = {curNMonth}...')

    ty, tr, tm, tdates = surveyRegressionService.fitWithConfig(
        survey, targetModelVariables, isOOS, isExpandingOOS,
        cutoff_date=cutoff_date, nMonth=curNMonth)

    by, br, bm, bdates = surveyRegressionService.fitBaseVariablesWithConfig(
        survey, baseModelVariables, isOOS, isExpandingOOS,
        cutoff_date=cutoff_date, nMonth=curNMonth)

    logger.logDebug(f'Finished training for nStepsAhead = {curNMonth}...')

    e_llm = ty - tr
    e_base = by - br
    llm_rmse = np.sqrt(np.mean(e_llm**2))

    if len(e_llm) < 10:
        return None  # сигнал «пропустить»

    fr = ForecastRobustness(e_llm, e_base)
    loo_results, loo = fr.leave_one_out_gain()
    cw = fr.clark_west_test()
    db = fr.diebold_mariano_test()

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

def parsePeriodAhead(modelKey: str):
    if '1 year' in modelKey:
        return '1 year'

    if '1 week' in modelKey:
        return '1 week'

    for i in range(1, 7):
        if f'{i} month' in modelKey:
            return '1 month' if i == 1 else f'{i} months'

    return 'no period'