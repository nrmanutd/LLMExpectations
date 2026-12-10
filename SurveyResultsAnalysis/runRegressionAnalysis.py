from pathlib import Path

from Configuration import visualizationConfiguration
from SurveyResultsAnalysis.RegressionAnalysis.RegressionVisualizer import RegressionVisualizer
from SurveyResultsAnalysis.RegressionAnalysis.regressionHelpers import loadSurveyResults
from SurveyResultsAnalysis.TimeSeriesVisualizer import TimeSeriesVisualizer
from SurveyResultsAnalysis.completedSurveysBank import completedSurveys
from SurveyResultsAnalysis.helpers import load_from_official_statistics, load_official_inflation, \
        load_official_analytics_expectation, load_usdrub

rootFolder = Path('../data/SurveyResults/')

modellingResults = completedSurveys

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