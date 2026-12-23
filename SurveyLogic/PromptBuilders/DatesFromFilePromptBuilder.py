from SurveyLogic.PromptBuilders.BasePromptBuilder import BasePromptBuilder
from SurveyLogic.PromptBuilders.Profiles.ProfileData import ProfileData

"""Чтение годовых .txt. Зависимости: только стандартная библиотека Python.

В уже существующем классе достаточно поменять тело buildPrompt:
    from cbr_news import get_news
    return get_news(self.dataFolder, surveyDate, self.monthNames)

Для проверки дат: print(select_news(folder, surveyDate).key)
Путь folder — каталог с файлами 2012.txt, 2013.txt, …, обычно years/.
"""
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any as ProfileData

_MONTHS = ("", "январь", "февраль", "март", "апрель", "май", "июнь",
           "июль", "август", "сентябрь", "октябрь", "ноябрь", "декабрь")
_MARKER = re.compile(r"\{([^{}\r\n]+)\}")
_DATE = re.compile(r"\d{2}\.\d{2}\.\d{4}")


@dataclass(frozen=True)
class NewsItem:
    key: str
    text: str
    file: Path
    published: date | None  # None у старого формата: известен только месяц.


@lru_cache(maxsize=64)
def _read_year(path: Path, mtime_ns: int, size: int):
    # Время изменения и размер входят в ключ, чтобы не читать файл на каждый опрос.
    raw = path.read_text(encoding="utf-8-sig")
    marks = list(_MARKER.finditer(raw))
    if not marks or raw[:marks[0].start()].strip():
        raise ValueError(f"{path}: ожидалась метка {{месяц}} или {{ДД.ММ.ГГГГ}}")
    dated, monthly = {}, {}
    for i, mark in enumerate(marks):
        key = mark[1].strip()
        stop = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        text = raw[mark.end():stop].strip()
        if not text or "{" in text or "}" in text:
            raise ValueError(f"{path}: некорректный блок {{{key}}}")
        if _DATE.fullmatch(key):
            day = datetime.strptime(key, "%d.%m.%Y").date()
            if day.year != int(path.stem) or day in dated:
                raise ValueError(f"{path}: неверный год или повтор даты {key}")
            dated[day] = NewsItem(key, text, path, day)
        elif key.isalpha():
            if key.casefold() in monthly:
                raise ValueError(f"{path}: повтор месяца {key}")
            monthly[key.casefold()] = NewsItem(key, text, path, None)
        else:
            raise ValueError(f"{path}: неизвестная метка {{{key}}}")
    if dated and monthly:
        raise ValueError(f"{path}: разные форматы в одном файле")
    return tuple(sorted(dated)), dated, monthly


def _load(path: Path):
    stat = path.stat()
    return _read_year(path, stat.st_mtime_ns, stat.st_size)


def select_news(dataFolder: str | Path, surveyDate: date, monthNames=None,
                *, include_same_day: bool = True) -> NewsItem:
    """Один формат на папку. По датам: последнее решение <= дате опроса.
    По месяцам: блок предыдущего календарного месяца, как в старом коде.
    Для датированных файлов include_same_day=False означает строго до даты опроса.
    """
    folder = Path(dataFolder).resolve()
    day = surveyDate.date() if isinstance(surveyDate, datetime) else surveyDate
    latest = folder / f"{day.year:04}.txt"
    if not latest.is_file():
        latest = max((p for p in folder.glob("????.txt")
                      if p.stem.isdigit() and int(p.stem) < day.year and p.is_file()),
                     default=None)
        if latest is None:
            raise ValueError(f"{folder}: нет данных на {day:%d.%m.%Y} или раньше")

    days, dated, monthly = _load(latest)
    if monthly:
        prev = day.replace(day=1) - timedelta(days=1)
        path = folder / f"{prev.year:04}.txt"
        if not path.is_file():
            raise ValueError(f"Нет файла {path}")
        if path != latest:
            _, _, monthly = _load(path)
        names = _MONTHS if monthNames is None else monthNames
        name = names[prev.month].strip().casefold()
        if name not in monthly:
            raise ValueError(f"{path}: нет блока {{{name}}}")
        return monthly[name]

    # Если решения текущего года ещё не было, смотрим предшествующий год.
    pos = (bisect_right if include_same_day else bisect_left)(days, day)
    if pos:
        return dated[days[pos - 1]]
    for path in sorted(folder.glob("????.txt"), reverse=True):
        if path.stem.isdigit() and int(path.stem) < day.year and path.is_file():
            days, dated, _ = _load(path)
            if not days:
                raise ValueError(f"{folder}: используйте один формат для всех лет")
            return dated[days[-1]]
    raise ValueError(f"{folder}: на {day:%d.%m.%Y} нет доступного релиза")


def get_news(dataFolder: str | Path, surveyDate: date, monthNames=None,
             *, include_same_day: bool = True) -> str:
    return select_news(dataFolder, surveyDate, monthNames,
                       include_same_day=include_same_day).text

class DatesFromFilePromptBuilder(BasePromptBuilder):
    def __init__(self, dataFolder: str):
        self.dataFolder = dataFolder
        self.monthNames = {
            1: "Январь", 2: "Февраль", 3: "Март", 4: "Апрель",
            5: "Май", 6: "Июнь", 7: "Июль", 8: "Август",
            9: "Сентябрь", 10: "Октябрь", 11: "Ноябрь", 12: "Декабрь"
        }
        self.include_same_day = False

    def buildPrompt(self, surveyDate: date, profile: ProfileData):
        return get_news(self.dataFolder, surveyDate, self.monthNames,
                        include_same_day=self.include_same_day)