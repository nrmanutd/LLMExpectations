import json
import re
import shutil
import tempfile
import zipfile
from datetime import date as dateType
from datetime import datetime
from datetime import timedelta
from pathlib import Path
from typing import Optional
from typing import Union

import pandas as pd

from SurveyLogic.SurveyResults.InflationSurveyRespond import InflationSurveyRespond
from experimentsConfiguration import ExperimentsConfiguration


def load_from_official_statistics_1m(fileName):
    directEstimations = pd.read_excel(fileName, index_col=0)
    directEstimations = directEstimations.T
    directEstimations.index = pd.to_datetime(directEstimations.index)

    return directEstimations

def load_respond_from_json(file_path: str) -> InflationSurveyRespond:
    """Загружает объект InflationSurveyRespond из JSON-файла"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Создаем объект, распаковывая словарь
    return InflationSurveyRespond(**data)

def getCategory(answeredCategory: str, type: str):

    if answeredCategory == 'вырастут очень сильно' or answeredCategory == 'high_growth' or answeredCategory == 'вырастут сильно' or answeredCategory=='выросли сильно' or answeredCategory == 'вырастут очень сильн':
        return 'вырастут очень сильно' if type == 'expected' else 'выросли очень сильно'

    if answeredCategory == 'вырастут умеренно' or answeredCategory == 'medium_growth' or answeredCategory == 'вырастят умеренно':
        return 'вырастут умеренно' if type == 'expected' else 'выросли умеренно'

    if answeredCategory == 'снизился незначительно' or answeredCategory == 'снизилась незначительно':
        return 'снизились незначительно'

    if answeredCategory == 'вырастут незначительно' or answeredCategory == 'little_growth' or answeredCategory == 'вырастят незначительно' or answeredCategory == 'выростут незначительно' or answeredCategory == 'вырастут чуть-чуть' or answeredCategory == 'выросли чуть-чуть':
        return 'вырастут незначительно' if type == 'expected' else 'выросли незначительно'

    if answeredCategory == 'не изменятся' or answeredCategory == 'no_change' or answeredCategory == 'неизменятся' or answeredCategory == ' Не изменились':
        return 'не изменятся' if type == 'expected' else 'не изменились'

    if answeredCategory == 'снизились' or answeredCategory == 'снизятся' or answeredCategory == 'снизелись':
        return 'снизятся' if type == 'expected' else 'снизились'

    if answeredCategory == 'no_answer':
        return 'затрудняюсь ответить'

    if answeredCategory == 'выросли умеренно' or answeredCategory == 'выросли очень сильно' or answeredCategory == 'выросли незначительно' or answeredCategory == 'не изменились' or answeredCategory == 'затрудняюсь ответить' or answeredCategory == 'снизятся':
        return answeredCategory

    if answeredCategory == 'снизились' or answeredCategory == 'снизилось' or answeredCategory == 'снизлись' or answeredCategory == 'снизилсь' or answeredCategory == 'снизился' or answeredCategory == 'снизилась':
        return 'снизились'

    if answeredCategory == 'снизился незначительно':
        return 'снизились незначительно'

    if answeredCategory is None:
        return None

    return 'затрудняюсь ответить'

    raise ValueError(f'Unknown answer category: {answeredCategory}')

def _resolve_work_folder(folder: Path):
    """
    Возвращает (work_folder, tmp_dir).
    Если существует {folder}.zip — распаковывает во временную папку и
    возвращает путь к единственной подпапке внутри неё (папка, лежавшая в архиве).
    Иначе возвращает исходный folder и None.
    """
    zip_path = Path(f"{folder}.zip")

    if not zip_path.is_file():
        return folder, None

    tmp_dir = tempfile.mkdtemp()
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(tmp_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    # В архиве лежит папка (с тем же именем, что и архив/исходная папка).
    # Ищем её внутри временной папки.
    tmp_root = Path(tmp_dir)
    entries = list(tmp_root.iterdir())
    subdirs = [e for e in entries if e.is_dir()]

    if len(subdirs) == 1 and len(entries) == 1:
        # Ровно одна подпапка и больше ничего — это и есть рабочая директория
        work_folder = subdirs[0]
    else:
        # На случай нестандартной структуры архива: если есть подпапка
        # с именем исходной папки — берём её, иначе корень tmp
        named = tmp_root / Path(folder).name
        work_folder = named if named.is_dir() else tmp_root

    print(f"Распакован архив {zip_path} -> рабочая директория {work_folder}")
    return work_folder, tmp_dir


def load_pdtable(folder: Path, cutoffDate: str):
    work_folder, tmp_dir = _resolve_work_folder(folder)

    try:
        files = os.listdir(work_folder)
        files = [f for f in files if os.path.isfile(os.path.join(work_folder, f))]
        files = [f for f in files if f.endswith('.json')]

        rows = []
        for file in files:
            respond = load_respond_from_json(f'{work_folder}/{file}')

            expectedCategory = getCategory(respond.expected_inflation_1m_category, 'expected')
            observableCategory = getCategory(respond.observable_inflation_last_1m_category, 'observable')

            if expectedCategory is None or observableCategory is None:
                continue

            if respond.expected_inflation_12m_pct is None or respond.observable_inflation_last_12m_pct is None:
                continue

            rows.append({
                'date': datetime.strptime(respond.target_date, "%d.%m.%Y"),
                'expected_12m': float(respond.expected_inflation_12m_pct),
                'observable_12m': float(respond.observable_inflation_last_12m_pct),
                'expected_1m': expectedCategory,
                'observable_1m': observableCategory
            })

        cutoff = datetime.strptime(cutoffDate, "%Y.%m.%d")
        df = pd.DataFrame(rows)

        if df.empty:
            return df

        return df.loc[df["date"] > cutoff].reset_index(drop=True)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

def load_pdtable_random_only_12m_expectations_from_localLLM(
    folder: Path,
    cutoffDate: str,
    embedding_dim: int = 384,
    seed: int | None = None,
    method: str = "iid",
):
    """Генерация на лету, без чтения исходных эмбеддингов.

    iid           — независимый N(0,1), как в предыдущем эксперименте по закону.
    ar1           — независимые координаты с инерцией 0.9 за месяц.
    ar1_05        — то же с инерцией 0.5.
    factor_ar     — 16 общих факторов с инерцией 0.9.
    factor_ar_64  — 64 общих фактора с инерцией 0.9.

    Один seed = один повтор на всю историю. Для повторов давайте 0, 1, 2, ...
    expected_12m и distibution — прежние заглушки; используйте только embeddings.
    """
    modes = {
        #             (rho, число общих факторов; 0 = независимые координаты)
        "iid":          (0.0, 0),
        "ar1":          (0.9, 0),
        "ar1_05":       (0.5, 0),
        "factor_ar":    (0.9, 16),
        "factor_ar_64": (0.9, 64),
    }
    if method not in modes:
        raise ValueError(f"Неизвестный method={method!r}. Варианты: {list(modes)}")
    rho, rank = modes[method]
    if embedding_dim < 1 or embedding_dim < rank:
        raise ValueError(f"Для {method} нужно embedding_dim >= {max(1, rank)}")

    cutoff = datetime.strptime(cutoffDate, "%Y.%m.%d")
    newfolder = Path(re.sub(r"_\d+(?=_-6d)", "", str(folder)))
    work_folder, tmp_dir = _resolve_work_folder(newfolder)
    try:
        # Имена DD.MM.YYYY нельзя сортировать как строки. Сначала извлекаем даты.
        dates = []
        for file in os.listdir(work_folder):
            if not file.endswith(".json") or not os.path.isfile(os.path.join(work_folder, file)):
                continue
            match = re.match(r"^(\d{2}\.\d{2}\.\d{4})", file)
            if match:
                dates.append(datetime.strptime(match.group(1), "%d.%m.%Y"))
        dates.sort()

        # Раздельные потоки для эмбеддингов, нагрузок и двух служебных полей.
        s_noise, s_weights, s_aux = np.random.SeedSequence(seed).spawn(3)
        rng = np.random.default_rng(s_noise)
        aux = np.random.default_rng(s_aux)

        # Нагрузки одни на весь прогон. Норма строки 1 => дисперсия координаты 1.
        weights = None
        if rank:
            weights = np.random.default_rng(s_weights).standard_normal((embedding_dim, rank))
            weights /= np.linalg.norm(weights, axis=1, keepdims=True)

        rows = []
        prev_date = None
        state = np.zeros(rank or embedding_dim)
        for file_date in dates:
            # Один случайный вектор на дату. При наличии дублей сохраняем строки.
            if file_date != prev_date:
                a = 0.0 if prev_date is None else rho ** ((file_date - prev_date).days / 30.4375)
                state = a * state + np.sqrt(1.0 - a*a) * rng.standard_normal(state.size)
                vector = state if weights is None else np.einsum("ij,j->i", weights, state)
                embedding = vector.astype(np.float32)
                prev_date = file_date

            expectedInflation = float(aux.uniform(0.0, 20.0))
            distribution = aux.standard_normal(111).tolist()
            if file_date > cutoff:
                rows.append({
                    "date": file_date,
                    "expected_12m": expectedInflation,
                    "distibution": distribution,
                    "embeddings": embedding.tolist(),
                })

        return pd.DataFrame(rows, columns=["date", "expected_12m", "distibution", "embeddings"])
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

def load_pdtable_only_12m_expectations_from_localLLM(folder: Path, cutoffDate: str):
    work_folder, tmp_dir = _resolve_work_folder(folder)

    try:
        files = os.listdir(work_folder)
        files = [f for f in files if os.path.isfile(os.path.join(work_folder, f))]
        files = [f for f in files if f.endswith('.json')]

        rows = []
        for file in files:
            respond = load_respond_from_json(f'{work_folder}/{file}')

            expectedInflation = float(respond.expected_inflation_12m_pct_cat.replace('%', ''))
            if respond.numeric_distribution is None:
                print(f'{work_folder}/{file}: {respond.numeric_distribution}')

            rows.append({
                'date': datetime.strptime(respond.target_date, "%d.%m.%Y"),
                'expected_12m': expectedInflation,
                'distibution': [float(x) for x in respond.numeric_distribution.split(";")],
                'embeddings': [float(x) for x in respond.embedding.split(";")]
            })

        cutoff = datetime.strptime(cutoffDate, "%Y.%m.%d")
        df = pd.DataFrame(rows)

        if df.empty:
            return df

        return df.loc[df["date"] > cutoff].reset_index(drop=True)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

def load_pdtable_with_repeats(folder: str):
    dates = pd.date_range(start='2016-01-01', end='2026-01-01', freq='QS', inclusive='both').tolist()
    files = os.listdir(folder)
    files = [f for f in files if os.path.isfile(os.path.join(folder, f))]

    rows = []
    for file in files:
        respond = load_respond_from_json(f'{folder}/{file}')

        expectedCategory = getCategory(respond.expected_inflation_1m_category, 'expected')
        observableCategory = getCategory(respond.observable_inflation_last_1m_category, 'observable')

        if expectedCategory is None or observableCategory is None:
            continue

        if respond.expected_inflation_12m_pct is None or respond.observable_inflation_last_12m_pct is None:
            continue

        for d in dates:
            rows.append({
                'date': d,
                'expected_12m': float(respond.expected_inflation_12m_pct),
                'observable_12m': float(respond.observable_inflation_last_12m_pct),
                'expected_1m': expectedCategory,
                'observable_1m': observableCategory
            })

    return pd.DataFrame(rows)

def transform_date(date_str: str) -> datetime:
    # Парсим строку в формате MM.YYYY
    month, year = map(int, date_str.split('.'))
    # Создаем дату 01 числа следующего месяца
    if month == 12:
        # Если декабрь, то переходим на январь следующего года
        new_date = datetime(year + 1, 1, 1)
    else:
        new_date = datetime(year, month + 1, 1)
    return new_date

def transform_value(value: str) -> float:
    # Парсим строку в формате MM.YYYY
    a, b = map(int, value.split(','))

    return a + b / 10000

def load_official_inflation(path: Path):
    df = pd.read_excel(path, header=0, dtype={'Дата': str})

    # Применяем преобразование к столбцу 'Дата'
    df['Дата'] = df['Дата'].apply(transform_date)

    # Устанавливаем индекс по датам
    df = df.set_index('Дата')
    df = df.rename(columns={'Инфляция, % г/г': 'Значение'})

    # Сортируем по индексу (по датам) для удобства
    df = df.sort_index()

    return df

def load_usdrub(path: Path):
    df = pd.read_excel(path, header=0, decimal=',')

    # Устанавливаем индекс по датам
    df = df.set_index('data')

    # Сортируем по индексу (по датам) для удобства
    df = df.sort_index()

    return df

def parse_dates_from_file(file_path: Path) -> dict:
    """
    Парсит файл с датами и возвращает словарь.

    Формат файла: "Месяц Год — ДД.ММ.ГГГГ"
    Ключ: 01.месяц.год (первое число указанного месяца)
    Значение: распознанная дата + 1 день (datetime)

    Args:
        file_path: путь к файлу

    Returns:
        dict: {ключ_дата: значение_datetime}

    Example:
        "Май 2021 — 01.06.2021" -> {datetime(2021, 5, 1): datetime(2021, 6, 2)}
    """
    # Словарь для перевода названий месяцев на русском в номер месяца
    months_ru = {
        'январь': 1, 'января': 1,
        'февраль': 2, 'февраля': 2,
        'март': 3, 'марта': 3,
        'апрель': 4, 'апреля': 4,
        'май': 5, 'мая': 5,
        'июнь': 6, 'июня': 6,
        'июль': 7, 'июля': 7,
        'август': 8, 'августа': 8,
        'сентябрь': 9, 'сентября': 9,
        'октябрь': 10, 'октября': 10,
        'ноябрь': 11, 'ноября': 11,
        'декабрь': 12, 'декабря': 12
    }

    result = {}

    # Читаем файл
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()

    for line in lines:
        line = line.strip()
        if not line:  # Пропускаем пустые строки
            continue

        # Разделяем на префикс (месяц год) и дату
        parts = line.split('—')
        if len(parts) != 2:
            print(f"⚠️ Неверный формат строки: {line}")
            continue

        prefix = parts[0].strip()  # "Май 2021"
        date_part = parts[1].strip()  # "01.06.2021"

        # Извлекаем месяц и год из префикса
        prefix_parts = prefix.split()
        if len(prefix_parts) != 2:
            print(f"⚠️ Неверный формат префикса: {prefix}")
            continue

        month_name = prefix_parts[0].lower()  # "май"
        year = int(prefix_parts[1])  # 2021

        # Получаем номер месяца
        if month_name not in months_ru:
            print(f"⚠️ Неизвестный месяц: <{month_name}>")
            continue

        month = months_ru[month_name]

        # Создаем ключ: 01.месяц.год
        key_date = pd.Timestamp(year=year, month=month, day=1)

        # Извлекаем дату из правой части
        date_pattern = r'\d{2}\.\d{2}\.\d{4}'
        match = re.search(date_pattern, date_part)

        if not match:
            print(f"⚠️ Не найдена дата в: {date_part}")
            continue

        date_str = match.group()
        parsed_date = datetime.strptime(date_str, '%d.%m.%Y')

        # Добавляем в словарь
        result[key_date] = parsed_date

    return result

def load_official_analytics_expectation(path: Path, datesMapPath: Path):
    df = pd.read_excel(path, sheet_name='1', skiprows=range(5), header=None)

    data_col_idx = 4
    date_row_idx = 0
    value_row_idx = 11

    datesMap = parse_dates_from_file(datesMapPath)
    print(datesMap)

    resultDf = pd.DataFrame(columns=['Дата', 'Значение'])

    for col in range(data_col_idx, len(df.columns)):
        date_str = df.iloc[date_row_idx, col]
        value = df.iloc[value_row_idx, col]

        if value=='-':
            value_row_idx += 1
            value = df.iloc[value_row_idx, col]

        new_date = pd.to_datetime(date_str, format='%d.%m.%Y')

        correctDate = datesMap[new_date]
        correctDate = correctDate + timedelta(days=1)#на следующий день мы знаем эту инфо

        new_row = pd.DataFrame({'Дата': [correctDate], 'Значение': [value]})
        resultDf = pd.concat([resultDf, new_row], ignore_index=True)

    resultDf = resultDf.set_index('Дата')
    resultDf = resultDf.sort_index()

    return resultDf

def load_from_official_statistics(
    fileName,
    offsetDays: int = 0,
    date: Optional[Union[pd.Timestamp, dateType, str]] = None,
):
    """
    Загружает данные из файла официальной статистики.

    Args:
        fileName (str): путь к файлу Excel
        offsetDays (int): количество дней для сдвига дат (по умолчанию 0)
        date (pd.Timestamp | datetime.date | str | None): если задано,
            возвращаются только записи с датой строго больше указанной.
            По умолчанию None — возвращаются все записи (поведение как раньше).

    Returns:
        pd.DataFrame: DataFrame с датами в индексе, сдвинутыми на offsetDays
    """
    directEstimations = pd.read_excel(fileName, index_col=0)
    directEstimations.rename(
        index={
            'наблюдаемая инфляция (в %)': 'observable_inflation',
            'ожидаемая инфляция (в %)': 'expected_inflation',
        },
        inplace=True,
    )
    directEstimations = directEstimations.T
    directEstimations.index = pd.to_datetime(directEstimations.index)

    # Добавляем сдвиг в днях, если указан
    if offsetDays != 0:
        directEstimations.index = directEstimations.index + pd.Timedelta(days=offsetDays)
        print(f"📅 Даты сдвинуты на {offsetDays} дней")

    # Фильтрация по дате: строго больше указанной
    if date is not None:
        cutoff = pd.Timestamp(date)
        before = len(directEstimations)
        directEstimations = directEstimations[directEstimations.index > cutoff]
        print(
            f"🔎 Оставлено {len(directEstimations)} из {before} записей "
            f"с датой > {cutoff.date()}"
        )

    # Удаляем только первую строку, если в ней есть NaN
    if not directEstimations.empty:
        first_row = directEstimations.iloc[0]
        if first_row.isna().any():
            directEstimations = directEstimations.iloc[1:]
            print(f"🗑️ Удалена первая строка с NaN (дата: {first_row.name})")

    print(f"✅ Загружено {len(directEstimations)} записей")

    return directEstimations

def cbr_median(values):
    """
    Уточнённая медиана по сгруппированным данным
    на основе методики Банка России / инФОМ.

    values: численные оценки инфляции в процентах
            (например, 12.5 означает 12.5%).
    """

    values = np.asarray(values.dropna(), dtype=float)
    values = values[np.isfinite(values)]

    n = len(values)

    if n == 0:
        return np.nan

    # Отдельные категории: дефляция и нулевая инфляция
    n_negative = np.sum(values < 0)
    n_zero = np.sum(values == 0)

    target = n / 2.0

    # Медиана попадает в категорию дефляции
    if n_negative >= target:
        return -5.0

    # Медиана попадает в категорию отсутствия роста цен
    if n_negative + n_zero >= target:
        return 0.0

    # Границы интервалов для положительной инфляции
    bins = np.array([
        0.0, 2.5, 5.5, 8.5, 12.5,
        16.5, 20.5, 25.5, 30.5,
        40.5, 50.5, np.inf
    ])

    positive = values[values > 0]

    # Число ответов в каждом интервале
    counts, _ = np.histogram(positive, bins=bins)

    # Накопленное количество ответов
    cumulative = n_negative + n_zero + np.cumsum(counts)

    # Индекс медианного интервала
    idx = np.searchsorted(cumulative, target, side='left')

    # Нижняя и верхняя границы медианного интервала
    lower = bins[idx]
    upper = bins[idx + 1]

    # Условная верхняя граница открытого интервала
    if np.isinf(upper):
        upper = 99.5

    # Количество ответов до медианного интервала
    count_before = (
        n_negative + n_zero
        if idx == 0
        else cumulative[idx - 1]
    )

    # Количество ответов внутри медианного интервала
    count_inside = counts[idx]

    # Линейная интерполяция внутри интервала
    median = lower + (upper - lower) * (
        (target - count_before) / count_inside
    )

    return float(median)

def _to_vec(x):
    """list/tuple/np.ndarray -> np.ndarray[float]; None/NaN -> None."""
    if x is None:
        return None
    if isinstance(x, float) and np.isnan(x):
        return None
    return np.asarray(x, dtype=np.float64)


def _vec_mean(series):
    """Поэлементное среднее по колонке векторов (np.ndarray)."""
    arrs = [a for a in series if a is not None]
    if not arrs:
        return None
    return np.mean(np.stack(arrs, axis=0), axis=0)


def aggregate_survey(surveys):
    """
    Агрегирует данные по датам.

    Ожидает DataFrame из load_pdtable_only_12m_expectations_from_localLLM,
    т.е. колонки:
        - 'date': datetime
        - 'expected_12m': float
        - 'distibution': list[float]
        - 'embeddings': list[float]

    Returns:
        DataFrame с индексом из дат и колонками:
        - 'exp_mean', 'exp_median', 'exp_q25', 'exp_q75', 'exp_std', 'exp_count'
        - 'embedding_mean'            (np.ndarray, поэлементное среднее)
        - 'numeric_distribution_mean' (np.ndarray, поэлементное среднее)
    """
    surveys = surveys.copy()
    surveys['date'] = pd.to_datetime(surveys['date'])

    # Гарантируем np.ndarray (на случай, если пришли list/tuple)
    surveys['embeddings'] = surveys['embeddings'].apply(_to_vec)
    surveys['distibution'] = surveys['distibution'].apply(_to_vec)

    agg_funcs = {
        'expected_12m': ['mean', cbr_median,
                         lambda x: x.quantile(0.25),
                         lambda x: x.quantile(0.75),
                         'std', 'count'],
        'embeddings': [_vec_mean],
        'distibution': [_vec_mean],
    }

    quarterly_agg_df = surveys.groupby('date').agg(agg_funcs)

    quarterly_agg_df.columns = [
        'exp_mean', 'exp_median', 'exp_q25', 'exp_q75', 'exp_std', 'exp_count',
        'embedding_mean',
        'numeric_distribution_mean',
    ]

    return quarterly_agg_df

def aggregate_to_percentages(df, date_col='date', response_col='response', categories=None):
    """
    Агрегирует неагрегированные данные в формат процентов

    Args:
        df: DataFrame с колонками date и response
        date_col: название колонки с датами
        response_col: название колонки с ответами
        categories: список категорий (если None, определяется автоматически)

    Returns:
        DataFrame с датами в индексе и категориями в колонках
    """
    # Если категории не указаны, определяем автоматически
    if categories is None:
        categories = sorted(df[response_col].unique())

    # Группируем по дате и ответу
    grouped = df.groupby([date_col, response_col]).size().reset_index(name='count')

    # Получаем общее количество для каждой даты
    total_per_date = grouped.groupby(date_col)['count'].sum().reset_index(name='total')

    # Объединяем
    grouped = grouped.merge(total_per_date, on=date_col)

    # Вычисляем проценты
    grouped['pct'] = (grouped['count'] / grouped['total']) * 100

    # Создаем сводную таблицу
    pivot = grouped.pivot(index=date_col, columns=response_col, values='pct').fillna(0)

    # Убеждаемся, что все категории присутствуют
    for cat in categories:
        if cat not in pivot.columns:
            pivot[cat] = 0

    # Приводим к целым числам
    pivot = pivot.round().astype(int)

    # Корректируем сумму до 100
    for idx in pivot.index:
        diff = 100 - pivot.loc[idx].sum()
        if diff != 0:
            # Добавляем разницу к первой категории
            pivot.loc[idx, pivot.columns[0]] += diff

    return pivot


from scipy.stats import chi2_contingency, wasserstein_distance
import numpy as np


def safe_chi2_contingency(obs, correction=True):
    """
    Безопасная версия chi2_contingency с обработкой нулевых ожидаемых частот

    Args:
        obs: таблица сопряженности (2 x n_categories)
        correction: использовать ли поправку Йейтса

    Returns:
        chi2_stat, p_value, dof, expected
    """
    # Проверяем, есть ли категории с нулями в обоих распределениях
    obs = np.array(obs)

    # Находим категории, где сумма по строке равна 0
    zero_categories = np.where(obs.sum(axis=0) == 0)[0]

    if len(zero_categories) > 0:
        print(f"⚠️ Найдены категории с нулевыми значениями: {zero_categories}")
        # Удаляем нулевые категории
        obs_filtered = np.delete(obs, zero_categories, axis=1)

        if obs_filtered.shape[1] < 2:
            print("⚠️ Слишком мало категорий для теста")
            return np.nan, np.nan, 0, None

        # Пробуем снова с отфильтрованными данными
        try:
            return chi2_contingency(obs_filtered, correction=correction)
        except ValueError:
            # Если все еще ошибка, используем альтернативный подход
            print("⚠️ Использую альтернативный подход...")
            return alternative_chi2_test(obs)
    else:
        try:
            return chi2_contingency(obs, correction=correction)
        except ValueError as e:
            if "zero element" in str(e):
                print("⚠️ Ошибка с нулевыми ожидаемыми частотами, использую альтернативный подход...")
                return alternative_chi2_test(obs)
            else:
                raise


def alternative_chi2_test(obs):
    """
    Альтернативный тест для таблиц с нулевыми значениями
    Использует G-тест (отношение правдоподобия) вместо хи-квадрат
    """
    obs = np.array(obs)

    # Удаляем категории с нулевыми суммами
    valid_cols = obs.sum(axis=0) > 0
    obs = obs[:, valid_cols]

    if obs.shape[1] < 2:
        return np.nan, np.nan, 0, None

    # Рассчитываем ожидаемые частоты
    row_totals = obs.sum(axis=1, keepdims=True)
    col_totals = obs.sum(axis=0, keepdims=True)
    total = obs.sum()

    expected = (row_totals * col_totals) / total

    # Заменяем нулевые ожидаемые частоты на очень маленькое число
    expected = np.maximum(expected, 1e-10)

    # G-тест (отношение правдоподобия)
    # G = 2 * sum(obs * log(obs / expected))
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = obs / expected
        ratio = np.where(ratio == 0, 1e-10, ratio)  # Заменяем нули
        g_stat = 2 * np.sum(obs * np.log(ratio))

    # p-value из хи-квадрат распределения
    dof = (obs.shape[0] - 1) * (obs.shape[1] - 1)
    from scipy.stats import chi2
    p_value = 1 - chi2.cdf(g_stat, dof)

    return g_stat, p_value, dof, expected


def compare_distributions_robust(monthly, quarterly, categories):
    """
    Сравнивает два распределения с робастной обработкой нулей
    """
    # Проверяем, есть ли категории с нулями
    monthly = np.array(monthly)
    quarterly = np.array(quarterly)

    # Находим категории с нулевыми значениями
    zero_mask = (monthly == 0) | (quarterly == 0)

    if zero_mask.any():
        print(f"⚠️ Найдены нулевые значения в категориях:")
        for i, cat in enumerate(categories):
            if monthly[i] == 0:
                print(f"  - {cat}: monthly = 0")
            if quarterly[i] == 0:
                print(f"  - {cat}: quarterly = 0")

        # Вариант 1: Добавляем небольшое значение (0.5) к нулям
        monthly_adj = monthly.copy()
        quarterly_adj = quarterly.copy()

        for i in range(len(categories)):
            if monthly_adj[i] == 0:
                monthly_adj[i] = 0.5
            if quarterly_adj[i] == 0:
                quarterly_adj[i] = 0.5

        # Нормализуем сумму до 100
        monthly_adj = monthly_adj / monthly_adj.sum() * 100
        quarterly_adj = quarterly_adj / quarterly_adj.sum() * 100

        print("✅ Применена коррекция нулевых значений")
        return compare_distributions_core(monthly_adj, quarterly_adj, categories)
    else:
        return compare_distributions_core(monthly, quarterly, categories)


def compare_distributions_core(monthly, quarterly, categories):
    """
    Основная функция сравнения распределений
    """
    monthly = np.array(monthly)
    quarterly = np.array(quarterly)

    # Используем безопасную версию chi2_contingency
    chi2_stat, p_value, dof, expected = safe_chi2_contingency([monthly, quarterly])

    wasserstein_dist = wasserstein_distance(monthly, quarterly)
    mean_abs_diff = np.mean(np.abs(monthly - quarterly))
    max_diff = np.max(np.abs(monthly - quarterly))

    return {
        'chi2_stat': chi2_stat,
        'chi2_p_value': p_value,
        'wasserstein_dist': wasserstein_dist,
        'mean_abs_diff': mean_abs_diff,
        'max_diff': max_diff,
        'is_significant': p_value < 0.05 if not np.isnan(p_value) else False,
        'has_zero_categories': (monthly == 0).any() or (quarterly == 0).any()
    }


def generate_title_from_config(
        config: ExperimentsConfiguration,
        variable: Optional[str] = None,  # 'observable' или 'expected'
        include_date_range: bool = False,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        language: str = 'ru',  # 'ru' или 'en'
        use_intersection: bool = False,
        additional_info: Optional[str] = None,
        max_length: int = 100
) -> str:
    """
    Генерирует говорящий заголовок для графика на основе конфигурации

    Args:
        config: объект конфигурации
        variable: тип переменной ('observable' или 'expected')
        include_date_range: включать ли диапазон дат в заголовок
        start_date: начальная дата
        end_date: конечная дата
        language: язык заголовка ('ru' или 'en')
        use_intersection: используется ли пересечение диапазонов
        additional_info: дополнительная информация для заголовка
        max_length: максимальная длина заголовка

    Returns:
        str: сгенерированный заголовок
    """
    # Получаем активные фичи
    active_features = config.get_active_features()

    # Определяем названия на нужном языке
    if language == 'ru':
        feature_names = config.get_feature_names_ru()
        variable_names = {
            'observable': 'Наблюдаемая инфляция',
            'expected': 'Ожидаемая инфляция'
        }
        intersection_text = ' (пересечение диапазонов)' if use_intersection else ''
        of_text = 'с использованием'
        and_text = ' и '
        period_text = 'Период'
        features_text = 'Фичи'

        # Базовая конструкция для списка фич
        if active_features:
            if len(active_features) == 1:
                features_str = feature_names[0]
            elif len(active_features) == 2:
                features_str = f"{feature_names[0]}{and_text}{feature_names[1]}"
            else:
                features_str = ', '.join(feature_names[:-1]) + f"{and_text}{feature_names[-1]}"
        else:
            features_str = 'Базовый набор'

        # Формируем заголовок
        if variable:
            var_name = variable_names.get(variable, variable)
            title = f"{var_name}: {features_str}"
        else:
            title = f"{features_str}"

        # Добавляем информацию о пересечении
        if use_intersection:
            title += intersection_text

        # Добавляем диапазон дат
        if include_date_range and start_date and end_date:
            date_str = f"{start_date} - {end_date}"
            title = f"{title} ({date_str})"

        # Добавляем дополнительную информацию
        if additional_info:
            title = f"{title} - {additional_info}"

    else:  # English
        feature_names = config.get_feature_names_en()
        variable_names = {
            'observable': 'Observable Inflation',
            'expected': 'Expected Inflation'
        }
        intersection_text = ' (Range Intersection)' if use_intersection else ''
        of_text = 'with'
        and_text = ' and '
        period_text = 'Period'
        features_text = 'Features'

        if active_features:
            if len(active_features) == 1:
                features_str = feature_names[0]
            elif len(active_features) == 2:
                features_str = f"{feature_names[0]}{and_text}{feature_names[1]}"
            else:
                features_str = ', '.join(feature_names[:-1]) + f"{and_text}{feature_names[-1]}"
        else:
            features_str = 'Base Configuration'

        if variable:
            var_name = variable_names.get(variable, variable)
            title = f"{var_name}: {features_str}"
        else:
            title = f"{features_str}"

        if use_intersection:
            title += intersection_text

        if include_date_range and start_date and end_date:
            date_str = f"{start_date} - {end_date}"
            title = f"{title} ({date_str})"

        if additional_info:
            title = f"{title} - {additional_info}"

    # Ограничиваем длину заголовка
    if len(title) > max_length:
        # Обрезаем с многоточием
        title = title[:max_length - 3] + '...'

    return title

def saveMatricesToExcel(matrices, headers, filePrefix, row_names, col_names,
                        green_max_flags, extra_df):
    """
    matrices: список numpy-матриц (n, m) в долях
    headers:  список заголовков над каждой матрицей
    green_max_flags: список bool длины len(matrices)
        True  -> зелёный = максимум, красный = минимум
        False -> наоборот
        РАСКРАСКА ПРИМЕНЯЕТСЯ ОТДЕЛЬНО К КАЖДОМУ СТОЛБЦУ каждой матрицы.
        ЯЧЕЙКА, ПОЛУЧИВШАЯ ЗЕЛЁНЫЙ ЦВЕТ, ВЫДЕЛЯЕТСЯ ЖИРНЫМ ШРИФТОМ.
        ИСКЛЮЧЕНИЕ: для ПЕРВОЙ матрицы (k == 0) используется диверджующая
        раскраска с нейтральным нулём: >0 -> градация зелёного, <0 -> градация
        красного. Жирным НЕ выделяется ничего.
    extra_df: pandas.DataFrame со своими колонками, число строк == n.
        Выводится СЛЕВА от всех matrices.
        Значения 'Да' / 'Нет' подсвечиваются зелёным / красным,
        прочерк '—' — без заливки.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, Border, Side, PatternFill
    from openpyxl.formatting.rule import (
        ColorScaleRule, CellIsRule
    )
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active

    n = len(row_names)
    m = len(col_names)
    K = len(matrices)

    assert len(green_max_flags) == K, \
        f"green_max_flags должен иметь длину {K}, получено {len(green_max_flags)}"
    assert extra_df.shape[0] == n, \
        f"extra_df должен иметь {n} строк, получено {extra_df.shape[0]}"

    extra_cols = list(extra_df.columns)
    m_extra = len(extra_cols)

    thin = Side(style='thin', color='FF000000')
    cell_border = Border(left=thin, right=thin, top=thin, bottom=thin)

    extra_start_col = 2
    extra_end_col = extra_start_col + m_extra - 1
    matrices_start_col = extra_end_col + 2

    def matrix_start_col(k):
        return matrices_start_col + k * (m + 1)

    # 1a) Заголовок над extra_df
    extra_title = "Extra"
    ws.merge_cells(start_row=1, start_column=extra_start_col,
                   end_row=1, end_column=extra_end_col)
    c = ws.cell(row=1, column=extra_start_col, value=extra_title)
    c.alignment = Alignment(horizontal='center', vertical='center')
    c.font = Font(bold=True)

    # 1b) Заголовки над матрицами
    for k, title in enumerate(headers):
        start_col = matrix_start_col(k)
        end_col = start_col + m - 1
        ws.merge_cells(start_row=1, start_column=start_col,
                       end_row=1, end_column=end_col)
        c = ws.cell(row=1, column=start_col, value=title)
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.font = Font(bold=True)

    # 2) Названия строк
    for i, rname in enumerate(row_names, start=3):
        ws.cell(row=i, column=1, value=rname).font = Font(bold=True)

    # 3a) extra_df
    for j, cname in enumerate(extra_cols):
        c = ws.cell(row=2, column=extra_start_col + j, value=cname)
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal='center')
        c.border = cell_border

    for i in range(n):
        for j in range(m_extra):
            val = extra_df.iat[i, j]
            if val is None or (isinstance(val, float) and val != val):
                val = '—'
            c = ws.cell(row=3 + i, column=extra_start_col + j, value=val)
            c.border = cell_border
            c.alignment = Alignment(horizontal='center')

    for j in range(m_extra):
        ws.cell(row=1, column=extra_start_col + j).border = cell_border

    # 3a.1) Условное форматирование для extra_df
    first_cell = f"{get_column_letter(extra_start_col)}3"
    last_cell = f"{get_column_letter(extra_end_col)}{3 + n - 1}"
    extra_range = f"{first_cell}:{last_cell}"

    ws.conditional_formatting.add(
        extra_range,
        CellIsRule(
            operator='equal',
            formula=['"Да"'],
            fill=PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid'),
            font=Font(color='006100'),
        )
    )
    ws.conditional_formatting.add(
        extra_range,
        CellIsRule(
            operator='equal',
            formula=['"Нет"'],
            fill=PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid'),
            font=Font(color='9C0006'),
        )
    )

    # 3b) Матрицы
    for k, mat in enumerate(matrices):
        start_col = matrix_start_col(k)

        for j, cname in enumerate(col_names):
            c = ws.cell(row=2, column=start_col + j, value=cname)
            c.font = Font(bold=True)
            c.alignment = Alignment(horizontal='center')

        for i in range(n):
            for j in range(m):
                c = ws.cell(row=3 + i, column=start_col + j, value=float(mat[i, j]))
                c.number_format = '0.00%'
                c.border = cell_border

        for j in range(m):
            ws.cell(row=2, column=start_col + j).border = cell_border
            ws.cell(row=1, column=start_col + j).border = cell_border

        # =========================================================
        # 4) Условное форматирование ПО КАЖДОМУ СТОЛБЦУ
        # =========================================================
        if k == 0:
            # ---- ПЕРВАЯ МАТРИЦА: диверджующая раскраска, нуль = белый,
            #      симметричный масштаб [-A, +A], A = max(|vmin|, |vmax|)
            for j in range(m):
                col_letter = get_column_letter(start_col + j)
                first_cell = f"{col_letter}3"
                last_cell = f"{col_letter}{3 + n - 1}"
                col_range = f"{first_cell}:{last_cell}"

                col_values = mat[:, j]
                vmin = float(col_values.min())
                vmax = float(col_values.max())

                if vmin == vmax:
                    continue

                A = max(abs(vmin), abs(vmax))
                if A == 0:
                    continue

                rule = ColorScaleRule(
                    start_type='num', start_value=-A, start_color='F8696B',
                    mid_type='num',   mid_value=0.0, mid_color='FFFFFF',
                    end_type='num',   end_value=+A,  end_color='63BE7B',
                )
                ws.conditional_formatting.add(col_range, rule)
        else:
            # ---- ОСТАЛЬНЫЕ МАТРИЦЫ: прежняя логика min/max градиента
            if green_max_flags[k]:
                start_color, end_color = 'FF6B6B', '63BE7B'
            else:
                start_color, end_color = '63BE7B', 'FF6B6B'

            for j in range(m):
                col_letter = get_column_letter(start_col + j)
                first_cell = f"{col_letter}3"
                last_cell = f"{col_letter}{3 + n - 1}"
                col_range = f"{first_cell}:{last_cell}"

                col_values = mat[:, j]
                if col_values.min() != col_values.max():
                    ws.conditional_formatting.add(
                        col_range,
                        ColorScaleRule(
                            start_type='min', start_color=start_color,
                            end_type='max',   end_color=end_color,
                        )
                    )

        # =========================================================
        # 4.1) ЖИРНЫЙ ШРИФТ ДЛЯ "ЗЕЛЁНОЙ" ЯЧЕЙКИ В КАЖДОМ СТОЛБЦЕ
        #      Применяется КО ВСЕМ матрицам, включая первую.
        # =========================================================
        for j in range(m):
            col_values = mat[:, j]

            # Если все значения одинаковые — градиент не применяется,
            # значит явного "зелёного" нет; пропускаем столбец.
            if col_values.min() == col_values.max():
                continue

            if green_max_flags[k]:
                target_val = col_values.max()
            else:
                target_val = col_values.min()

            target_rows = [i for i in range(n) if col_values[i] == target_val]

            for i in target_rows:
                ws.cell(row=3 + i, column=start_col + j).font = Font(bold=True)

    # 5) Границы названий строк
    for i in range(3, 3 + n):
        ws.cell(row=i, column=1).border = cell_border

    # 6) Ширина колонок
    last_col = matrix_start_col(K - 1) + m - 1
    for col in range(1, last_col + 1):
        ws.column_dimensions[get_column_letter(col)].width = 12

    sep_extra_col = extra_end_col + 1
    ws.column_dimensions[get_column_letter(sep_extra_col)].width = 3

    for k in range(K - 1):
        sep_col = matrix_start_col(k) + m
        ws.column_dimensions[get_column_letter(sep_col)].width = 3

    fileName = f'{filePrefix}.xlsx'
    wb.save(fileName)
    print(f"Готово: {fileName}")

_BASE_RE = re.compile(r"^(RandomGen\s+\d+)_\d+(.*)$")


def _resolve_key(df_index, name: str):
    """Возвращает ключ, который есть в df_index: точный или базовый (без _xx)."""
    if name in df_index:
        return name

    m = _BASE_RE.match(name)
    if m:
        base = f"{m.group(1)}{m.group(2)}"
        if base in df_index:
            return base

    return None  # не нашли — получит NaN и станет '—'


def getFeaturesDescriptions(fileName: Path, row_list: list[str]):
    df = pd.read_excel(fileName, header=0)

    df = df.set_index(df.columns[0]) if df.columns[0] != 'name' else df

    # Мапим каждый запрошенный ключ на существующий в индексе (точный или базовый)
    resolved = [_resolve_key(df.index, name) for name in row_list]

    # Берём строки по найденным ключам; отсутствующие (None) дадут NaN
    result = df.reindex(resolved)

    # ВАЖНО: возвращаем исходные имена в индексе, а не базовые
    result.index = row_list

    result = result.fillna('—')
    return result

import os
from openpyxl import load_workbook, Workbook


def copy_sheet_into_target(source_path: str, target_path: str) -> None:
    """
    Копирует единственную вкладку из source_path в НОВУЮ вкладку в target_path.

    - Первая строка новой вкладки: A1 = имя исходного файла.
    - Начиная со второй строки — данные исходной вкладки без сдвига.
    - Если target_path не существует — создаётся новый файл.
    - Имя новой вкладки формируется из имени исходного файла (с уникализацией,
      чтобы не было конфликтов при повторных вызовах).

    :param source_path: путь к существующему .xlsx с одной вкладкой
    :param target_path: путь к целевому .xlsx (может не существовать)
    """
    if not os.path.isfile(source_path):
        raise FileNotFoundError(f"Исходный файл не найден: {source_path}")

    # --- 1. Читаем исходный файл ---
    src_wb = load_workbook(source_path, data_only=True)
    if len(src_wb.sheetnames) != 1:
        raise ValueError(
            f"Ожидалась ровно одна вкладка, а найдено: {src_wb.sheetnames}"
        )
    src_ws = src_wb[src_wb.sheetnames[0]]

    src_rows = list(src_ws.iter_rows(values_only=True))
    src_max_col = src_ws.max_column or 1
    src_rows = [list(r) + [None] * (src_max_col - len(r)) for r in src_rows]

    source_name = os.path.basename(source_path)

    # --- 2. Открываем или создаём целевой файл ---
    if os.path.isfile(target_path):
        tgt_wb = load_workbook(target_path)
    else:
        tgt_wb = Workbook()
        # Удаляем дефолтную пустую вкладку — она нам не нужна
        default_ws = tgt_wb.active
        tgt_wb.remove(default_ws)

    # --- 3. Формируем уникальное имя для новой вкладки ---
    # Excel ограничивает имя вкладки 31 символом и запрещает ряд символов.
    base_name = os.path.splitext(source_name)[0]
    for ch in ':\\/?*[]':
        base_name = base_name.replace(ch, "_")
    base_name = base_name[:31] or "Sheet"

    sheet_name = base_name
    counter = 1
    while sheet_name in tgt_wb.sheetnames:
        suffix = f"_{counter}"
        sheet_name = base_name[: 31 - len(suffix)] + suffix
        counter += 1

    tgt_ws = tgt_wb.create_sheet(title=sheet_name)

    # --- 4. Первая строка: имя исходного файла в A1 ---
    tgt_ws.cell(row=1, column=1).value = source_name

    # --- 5. Копируем данные, начиная со второй строки ---
    for r_idx, row in enumerate(src_rows):
        target_row = 2 + r_idx
        for c_idx, value in enumerate(row, start=1):
            tgt_ws.cell(row=target_row, column=c_idx, value=value)

    # --- 6. Сохраняем ---
    tgt_wb.save(target_path)


# Пример использования:
# copy_sheet_into_target("incoming/report.xlsx", "result/combined.xlsx")