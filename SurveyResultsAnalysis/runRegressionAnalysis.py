from pathlib import Path

import numpy as np

from Configuration import visualizationConfiguration
from SurveyLogic.PromptBuilders.StatisticsProviders.KeyRateProvider import KeyRateProvider
from SurveyResultsAnalysis.RegressionAnalysis.ForecastRobustness import ForecastRobustness
from SurveyResultsAnalysis.RegressionAnalysis.RegressionVisualizer import RegressionVisualizer
from SurveyResultsAnalysis.RegressionAnalysis.SurveyRegressionService import SurveyRegressionService
from SurveyResultsAnalysis.RegressionAnalysis.regressionHelpers import loadSurveyResults, getSurveyVisualization
from SurveyResultsAnalysis.TimeSeriesVisualizer import TimeSeriesVisualizer
from SurveyResultsAnalysis.helpers import load_from_official_statistics, load_official_inflation, \
    load_official_analytics_expectation, load_usdrub

rootFolder = Path('../data/SurveyResults/')

modellingResults = [
        ('mlcluster_qwen38_async_all_prevexp_-6d', 'QWEN 3.8 (все данные + IE - markers, -7d от Инфом)'),
        #('mlcluster_qwen36_async_all_time', 'QWEN 3.6 (все данные, в день Инфом)'),
        #('mlcluster_qwen36_async_all_time_week_before', 'QWEN 3.6 (все данные, -7d от Инфом)'),
        #('mlcluster_qwen36_async_all_two_weekbefore', 'QWEN 3.6 (все данные, -2w от Инфом)'),
        #('mlcluster_qwen36_async_nousdrub_time_week_before', 'QWEN 3.6 (без usdrub, -7d от Инфом)'),
        #('mlcluster_qwen36_async_nousdrub_time', 'QWEN 3.6 (без usdrub, в день Инфом)'),
        ('mlcluster_qwen36_async_norlms_weekbefore', 'QWEN 3.6 (без RLMS, -7d от Инфом)'),
        ('mlcluster_qwen36_async_only_rlms_-1week', 'QWEN 3.6 (только RLMS, -7d от Инфом)'),
        ('mlcluster_qwen38_async_no_rlms_prevexp_-6d', 'QWEN 3.8 (без RLMS + IE - markers, -7d от Инфом)'),
        ('mlcluster_qwen38_async_no_goods_no_previous_ie_prevexp_-6d', 'QWEN 3.8 (RLMS pass - markers - IE - , -7d от Инфом)'),
        ('mlcluster_qwen38_async_no_rlms_-6d', 'QWEN 3.8 (без RLMS без IE без маркеров + общ инфо, -7d от Инфом'),
        ('mlcluster_qwen38_async_norlms_noIE_keyrate_-6d', 'QWEN 3.8 (без RLMS без IE + ключ, -7d от Инфом)'),
        ('mlcluster_qwen36_async_rlms_pass_noIE_keyrate_-6d', 'QWEN 3.8 (RLMS pass -IE + ключ, -7d от Инфом)'),
        ('mlcluster_qwen36_async_rlms_pass_noIE_keyrate_news_-6d', 'QWEN 3.8 (news + RLMS pass -IE + ключ, -7d от Инфом)'),
        ('mlcluster_qwen36_async_no_rlms_pass_noIE_keyrate_news_-6d', 'QWEN 3.8 (news - RLMS - IE + ключ, 7d от Инфом)'),
        ('mlcluster_qwen36_async_rlms_expenses_noIE_keyrate_news_-6d', 'QWEN 3.8 (news + RLMS e - IE + ключ, 7d от Инфом)'),
        ('mlcluster_qwen36_async_norlms_pass_noIE_nokeyrate_-6d', 'QWEN 3.8 (news + RLMS e - IE - ключ, 7d от Инфом)'),
        ('mlcluster_qwen38_async_norlms_pass_noIE_nokeyrate_nonews_-6d', 'QWEN 3.8 (RLMS e -news -IE -ключ, 7d от Инфом)'),
        ('mlcluster_qwen38_async_norlms_noIE_nokeyrate_-6d', 'QWEN 3.8 (-RLMS +news -IE -ключ, 7d от Инфом)'),
        ('mlcluster_qwen38_async_rlmse_news_nomarkers_-6d', 'QWEN 3.8 (+RLMS e +news -markers, 7d)'),
        ('mlcluster_qwen38_async_news_rlmse_reginf_-6d', 'QWEN 3.8 (+RLMS e +news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_news_rlmsfull_reginf_-6d', 'QWEN 3.8 (+RLMS full  +news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_no_news_rlmsfull_reginf_-6d', 'QWEN 3.8 (+RLMS full  -news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_no_news_rlms_e_reginf_-6d', 'QWEN 3.8 (+RLMS e  -news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_anews_rlms_full_reginf_-6d', 'QWEN 3.8 (+RLMS full  +anews +reg inf, 7d)'),
        ('mlcluster_qwen38_async_anews_rlms_e_reginf_-6d', 'QWEN 3.8 (+RLMS e  +anews +reg inf, 7d)'),
        ('mlcluster_qwen38_async_news_only_-6d', 'QWEN 3.8 (news only, 7d)'),
        ('mlcluster_qwen38_async_news_reginf_only_-6d', 'QWEN 3.8 (+news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_reginf_only_-6d', 'QWEN 3.8 (reg inf, 7d)'),
        ('mlcluster_qwen38_async_news_rlms_exp_-6d', 'QWEN 3.8 (+news +rlms e, 7d)'),
        ('mlcluster_qwen38_async_only_rlms_exp_-6d', 'QWEN 3.8 (rlms e, 7d)'),
        ('mlcluster_gemma3_27b_async_news_only_-6d', 'Gemma 3 27b (news only, 7d)'),
        ('mlcluster_gemma3_27b_async_news_rlms_e_-6d', 'Gemma 3 27b (+news +rlms e, 7d)'),
        ('mlcluster_llama33_70b_async_news_only_-6d', 'LLama 70b (news only, 7d)'),
        ('mlcluster_llama33_70b_async_news_rlms_e_-6d', 'LLama 70b (+news +rlms e, 7d)'),
        ('mlcluster_llama33_70b_async_hard_data_-6d', 'LLama 70b (hard data, 7d)'),
        ('mlcluster_gemma3_27b_async_hard_data_-6d', 'Gemma 3 27b (hard data, 7d)'),
        ('mlcluster_gwen38_27b_async_news_hard_data_-6d', 'QWEN 3.8 (news + hard data, 7d)'),
        ('mlcluster_gemma3_27b_async_news_hard_data_-6d', 'Gemma 3 27b (news + hard data, 7d)'),
        ('mlcluster_llama33_70b_async_news_hard_data_-6d', 'LLama 70b (news + hard data, 7d)'),
        ('local_datedgpt_llm_news_harddata_-6d_test', 'DatedGPT 1.5b (news + hard data, 7d)'),
        ('local_datedgpt_llm_harddata_-6d_test', 'DatedGPT 1.5b (hard data only, 7d)'),
        ('local_datedGPT_llm_news_harddata_-6d', 'DatedGPT 1.5b (news + hard data, 7d)'),
        ('local_chrono_llm_news_harddata_-6d', 'Chrono 1.5b (news + hard data, 7d)'),
        ('local_pit_llm_news_harddata_-6d', 'PITGPT 4b (news + hard data, 7d)'),
        ('local_datedgpt_llm_emb_news_harddata_-6d', 'DatedGPT 1.5b (news + hard data emb, 7d)'),
        ('local_chrono_llm_emb_news_harddata_-6d', 'Chrono 1.5b (news + hard data emb, 7d)'),
        ('local_pit_llm_emb_news_harddata_-6d', 'PIT 4b (news + hard data emb, 7d)')
]

#idx = [6, 31, 30, 21, 26, 28]
idx = [40, 41, 42]
postfix = 'pit_chrono_dgpt_news_data'
modellingResults = [modellingResults[x] for x in idx]
cutoffDate = '2014.01.01'
surveyResults = loadSurveyResults(rootFolder, modellingResults, cutoffDate)
directEstimations = load_from_official_statistics(visualizationConfiguration.directInflationEstimationsPath, 1, cutoffDate)
officialInflation = load_official_inflation(visualizationConfiguration.officialInflationPath)
usdrubRate = load_usdrub(visualizationConfiguration.usdrubPath)
visualizer = RegressionVisualizer()

visualizationResults = {}

for k, v in surveyResults.items():
    if k == 'QWEN 3.8 (без RLMS без IE + ключ, -7d от Инфом)':
            k = 'QWEN 3.8 (hard data only, 7d)'
    visualizationResults[k] = v

keyDates = {'15.12.2014': 'Черный понедельник', '31.01.2020': 'COVID-19 в РФ', '24.02.2022': 'Геополитические изменения', '18.06.2026': 'Выбытие промышленных мощностей', '01.05.2018': 'Топливный кризис в РФ'}

analytics = load_official_analytics_expectation(visualizationConfiguration.analyticsForecastPath, visualizationConfiguration.analyticsDatesMapPath)
viz = TimeSeriesVisualizer(
        true_series=directEstimations,
        model_series=visualizationResults,
        additional_series={'Инфляция Росстат (г/г)': officialInflation, 'Опрос аналитиков (на дек.)':analytics},
        vertical_lines=keyDates
    )

# Строим график с кастомными цветами
colors = {
        'true': '#1F77B4',
        'Model A': '#FF6B6B',
        'Model B': '#4ECDC4',
        'Model C': '#FFE66D'
}

viz.plot_timeseries(
        variable='expected',
        colors=colors,
        xlabel='Дата',
        ylabel='Инфляция/инфляционные ожидания, %',
        show_date_labels=True,
        date_labels_for='true',
        title='ИО на год вперед: моделирование vs реальный опрос',
        figsize=(16, 8),
        label_offset_y=-0.1,
        label_offset_x=0,
        save_path=Path(f'timeseries_regression_{postfix}.png')
    )