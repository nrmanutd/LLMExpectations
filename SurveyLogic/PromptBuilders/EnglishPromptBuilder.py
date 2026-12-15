import re
from datetime import date

from SurveyLogic.PromptBuilders import constants
from SurveyLogic.PromptBuilders.BasePromptBuilder import BasePromptBuilder
from SurveyLogic.PromptBuilders.Profiles.ProfileData import ProfileData
from SurveyLogic.PromptBuilders.Prompts import prompts


class EnglishPromptBuilder(BasePromptBuilder):
    def __init__(self, baseBuilder: BasePromptBuilder, inflationExpectationsPeriod: str):
        self.inflationExpectationsPeriod = inflationExpectationsPeriod
        self.baseBuilder = baseBuilder

    def buildPrompt(self, surveyDate: date, profile: ProfileData):
        prompt = self.baseBuilder.buildPrompt(surveyDate, profile)
        translatedPrompt = self.translate_prompt(prompt, profile)

        return translatedPrompt

    def translate_prompt(self, text: str, profile: ProfileData) -> str:
        """Переводит системный промпт или полный промпт вида «данные + задача»."""

        if text == prompts.systemPrompt:
            return prompts.systemPromptEn.replace(
                "The price tables", "The price figures"
            )

        task_ru = prompts.taskPrompt
        if not task_ru:
            raise ValueError("prompts.taskPrompt пуст")

        task_ru = task_ru.replace(constants.respondentIdTag, profile.respondentId)
        if not text.endswith(task_ru):
            raise ValueError(
                "Передан неизвестный промпт: ожидался prompts.systemPrompt "
                "или полный промпт, заканчивающийся на prompts.taskPrompt."
            )

        data_ru = text.removesuffix(task_ru)
        data_en = self._translate_statistics(data_ru)

        task_en = prompts.taskPromptTemplateEn.replace('{{PERIOD}}', self.inflationExpectationsPeriod)
        if not data_en:
            return task_en

        separator = "" if data_en.endswith(("\n", "\r")) else "\n\n"
        return f"{data_en}{separator}{task_en}"

    @staticmethod
    def _translate_rate_decision(line: str, line_no: int) -> str:
        meetings = {
            "последнем": "Latest meeting",
            "предыдущем": "Previous meeting",
            "предпредыдущем": "Two meetings ago",
        }
        # «измеинл» встречается в исходном генераторе.
        actions = {
            "не измеинл": "unchanged",
            "не изменил": "unchanged",
            "оставил без изменения": "unchanged",
            "сохранил": "unchanged",
            "повысил": "raised",
            "поднял": "raised",
            "снизил": "cut",
            "понизил": "cut",
        }
        decision = re.fullmatch(
            r"На (последнем|предыдущем|предпредыдущем) заседании "
            r"(?:ЦБ(?: РФ)?|Банк России) (.+?) ключевую ставку(.*?)\.?",
            line, re.IGNORECASE,
        )
        if not decision or decision[2].lower() not in actions:
            raise ValueError(f"Строка {line_no}: неизвестное решение по ставке {line!r}")

        result = f"{meetings[decision[1].lower()]}: {actions[decision[2].lower()]}"
        detail = decision[3].strip()
        if detail:
            pattern = (
                r"(на уровне|на|с|до)\s+(\d+(?:[.,]\d+)?)\s*"
                r"(б\.?\s*п\.?|п\.?\s*п\.?|базисн\w* пункт\w*|процентн\w* пункт\w*|%)"
            )
            prepositions = {"на": "by", "с": "from", "до": "to", "на уровне": "at"}
            while detail:
                match = re.match(pattern, detail, re.IGNORECASE)
                if not match:
                    raise ValueError(f"Строка {line_no}: неизвестное уточнение ставки {detail!r}")
                prep, amount, unit = match.groups()
                if unit != "%":
                    unit = " bp" if unit.lower().startswith("б") else " pp"
                result += f" {prepositions[prep.lower()]} {amount.replace(',', '.')}{unit}"
                detail = detail[match.end():].strip()
        return result

    def _translate_statistics(self, text: str) -> str:
        """Преобразует русские блоки статистики в компактный английский текст без таблиц."""

        products = {
            "Хлеб и булочные изделия из пшеничной муки":
                "Wheat bread and rolls",
            "Хлеб из ржаной муки и из смеси муки ржаной и пшеничной, кг":
                "Rye and mixed rye-wheat bread, kg",
            "Мясо птицы":
                "Poultry",
            "Свинина":
                "Pork",
            "Свинина (кроме бескостного мяса), кг":
                "Pork excluding boneless cuts, kg",
            "Молоко и молочная продукция":
                "Milk and dairy products",
            "Рыба и морепродукты, за исключением сельди и консервов рыбных":
                "Fish and seafood excluding herring and canned fish",
            "Бензин автомобильный":
                "Motor gasoline",
            "Дизельное топливо, л":
                "Diesel fuel, litre",
            "Легковые автомобили":
                "Passenger cars",
            "Мебель":
                "Furniture",
            "Одежда":
                "Clothing",
            "Обувь кожаная, текстильная и комбинированная":
                "Leather, textile and combination footwear",
            "Жилищно-коммунальные услуги":
                "Housing and utility services",
            "Ремонт жилищ":
                "Home repairs",
            "Услуги образования":
                "Education services",
            "Услуги пассажирского транспорта":
                "Passenger transport services",
            "Общественное питание":
                "Food services",
        }

        groups = {
            "Инфляция на товары-маркеры регулярного потребления": "Regular purchases",
            "Инфляция на товары-маркеры длительного потребления": "Durable goods",
            "Инфляция на услуги-маркеры": "Services",
        }

        # Распознаём и декоративный заголовок, и вводную строку под ним.
        sections = {
            "Общий макроэкономический фон: последние изменения ключевой ставки ЦБ": "rate",
            "Задача": "task_banner",
            "Общий контекст (новости, события в РФ и в мире)": "news",
            "Инфляция по товарам-маркерам в РФ и регионе проживания": "products",
            "Официальная государственная статистика по инфляции в регионе проживания в целом":
                "region",
            "В регионе проживания респондента по данным Росстата зафиксирована следующая инфляция":
                "region",
            "Официальная государственная статистика по инфляции по РФ в целом": "russia",
            "В России по официальным данным Росстата зафиксирована следующая инфляция":
                "russia",
            "Основная информация об экономических показателях РФ в целом в мире": "fx",
            "Курс рубля к доллару локально": "fx",
            "Курс рубля к доллару глобально": "fx",
        }

        change_pattern = re.compile(
            r"за\s+"
            r"(?:(?:последн\w*|предыдущ\w*)\s+)?"
            r"(?:(?P<count>\d+)\s+)?"
            r"(?:полн\w*\s+)?(?:календарн\w*\s+)?"
            r"(?P<unit>месяц\w*|недел\w*|день|дня|дней)\s+"
            r"(?:"
            r"(?P<unchanged>не\s+изменил\w*)"
            r"|"
            r"(?P<no_data>нет\s+информации)"
            r"|"
            r"(?P<direction>повысил\w*|понизил\w*|подорожал\w*|подешевел\w*|"
            r"укрепил\w*|обесценил\w*)\s+на\s+"
            r"(?P<number>\d+(?:[.,]\d+)?)\s*%"
            r")",
            re.IGNORECASE,
        )

        decreasing = ("пониз", "подешев", "обесцен")

        def add_changes(fragment, values, line_no):
            # Разбираем слева направо. Запятая может быть как разделителем
            # наблюдений, так и десятичным знаком внутри числа.
            remaining = fragment.strip().lstrip("-–—• \t")
            if not remaining:
                raise ValueError(f"Строка {line_no}: пустое описание изменений")

            while remaining:
                match = change_pattern.match(remaining)
                if match is None:
                    print(text)
                    raise ValueError(
                        f"Строка {line_no}: неизвестная формулировка {remaining!r}"
                    )

                unit_ru = match["unit"].lower()
                if unit_ru.startswith("месяц"):
                    unit = "month"
                elif unit_ru.startswith("недел"):
                    unit = "week"
                else:
                    unit = "day"

                period = (unit, int(match["count"] or 1))
                if period in values:
                    raise ValueError(f"Строка {line_no}: повтор горизонта {period}")

                if match["unchanged"]:
                    value = "0"
                elif match["no_data"]:
                    value = "no data"
                else:
                    value = match["number"].replace(",", ".")
                    if match["direction"].lower().startswith(decreasing):
                        value = "-" + value

                values[period] = value
                remaining = remaining[match.end():].lstrip(" \t,;.")

        # Для каждого товара и агрегата храним исходную точность чисел.
        rate_lines = []
        news_lines = []
        product_rows = {}
        aggregate_rows = {"region": {}, "russia": {}, "fx": {}}
        section = None
        group = None

        for line_no, raw_line in enumerate(text.splitlines(keepends=True), start=1):
            line = " ".join(raw_line.rstrip("\r\n").strip("\ufeff \t=").split())
            if not line:
                if section == "news" and not raw_line.strip():
                    news_lines.append(raw_line)
                continue

            heading = line.rstrip(":").strip()
            if heading in sections:
                section = sections[heading]
                if section == "news":
                    news_lines.append("Previously published Bank of Russia statement\n")
                group = None
                continue

            if heading in groups:
                section = "products"
                group = groups[heading]
                continue

            if section == "products":
                name, separator, fragment = line.partition(":")
                name = name.strip()
                if not separator or name not in products:
                    raise ValueError(f"Строка {line_no}: неизвестный товар {name!r}")

                key = (group, products[name])
                values = product_rows.setdefault(key, {})
                add_changes(fragment, values, line_no)

            elif section == "rate":
                rate_lines.append(self._translate_rate_decision(line, line_no))

            elif section == "news":
                news_lines.append(raw_line)

            elif section in aggregate_rows:
                add_changes(line, aggregate_rows[section], line_no)

            else:
                raise ValueError(f"Строка {line_no}: неизвестный блок {line!r}")

        unit_order = {"day": 0, "week": 1, "month": 2}

        def period_label(period):
            unit, count = period
            return f"{count} {unit}" + ("s" if count != 1 else "")

        def percent(value):
            return value if value == "no data" else f"{value}%"

        def render_prices(title, rows):
            # Общий порядок горизонтов экономит токены. Пропуски сохраняют
            # свои позиции и не заменяются нулями.
            periods = sorted(
                {period for _, _, values in rows for period in values},
                key=lambda p: (unit_order[p[0]], p[1]),
            )
            labels = ", ".join(period_label(p) for p in periods)
            lines = [f"{title}. Changes over the past {labels}, respectively."]
            previous_group = None
            for group_name, name, values in rows:
                if group_name and group_name != previous_group:
                    lines.append(f"{group_name}:")
                previous_group = group_name
                cells = [percent(values.get(p, "no data")) for p in periods]
                lines.append(f"{name}: " + ", ".join(cells) + ".")
            return "\n".join(lines)

        def render_changes(values):
            # Для агрегатов явно подписываем каждый горизонт, в том числе
            # при неполном наборе наблюдений.
            periods = sorted(values, key=lambda p: (unit_order[p[0]], p[1]))
            return "; ".join(
                f"past {period_label(p)}: {percent(values[p])}" for p in periods
            ) + "."

        blocks = []

        for unit, title in (
            ("week", "Observed prices in Russia"),
            ("month", "Observed prices in the respondent's region"),
        ):
            rows = []
            for (group_name, name), values in product_rows.items():
                unsupported = {p for p in values if p[0] not in {"week", "month"}}
                if unsupported:
                    raise ValueError(f"Не задана география горизонтов {unsupported} для {name}")

                selected = {p: v for p, v in values.items() if p[0] == unit}
                if selected:
                    rows.append((group_name, name, selected))

            if rows:
                blocks.append(render_prices(title, rows))

        totals = []
        for key, label in (("region", "Respondent's region"), ("russia", "Russia")):
            values = aggregate_rows[key]
            if values:
                totals.append((None, label, values))

        if totals:
            blocks.append(
                "Observed overall consumer price changes (Rosstat).\n"
                + "\n".join(f"{label}: {render_changes(values)}"
                            for _, label, values in totals)
            )

        fx = aggregate_rows["fx"]
        if fx:
            blocks.append(
                "Past changes in the ruble value against the US dollar "
                "(positive means a stronger ruble).\n"
                + render_changes(fx)
            )

        note = (
            "All price and exchange rate figures describe cumulative changes "
            "over past, overlapping periods, not forecasts. "
            "Monthly price changes refer to completed calendar months."
        )

        if blocks:
            blocks.insert(0, note)

        if news_lines:
            blocks.append("".join(news_lines))

        if rate_lines:
            blocks.append("Past Bank of Russia key rate decisions\n" + "\n".join(rate_lines))

        return "\n\n".join(blocks)