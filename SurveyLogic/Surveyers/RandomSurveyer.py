"""Воспроизводимое плацебо для опросов LLM. Не требует сети или весов модели."""

from datetime import date
from hashlib import blake2b
from numbers import Integral

import numpy as np

from SurveyLogic.SurveyResults.InflationSurveyRespond import InflationSurveyRespond
from SurveyLogic.Surveyers.BaseSurveyer import BaseSurveyer


class RandomSurveyer(BaseSurveyer):
    """Независимые шумовые признаки для сравнения с реальными эмбеддингами.

    Один seed — один повтор эксперимента. Дата и ID определяют ответ внутри
    повтора. Тексты намеренно игнорируются, поэтому один и тот же контроль
    можно использовать для разных промптов и горизонтов.
    """

    def __init__(self, embeddingDim: int, seed: int = 42):
        if isinstance(embeddingDim, bool) or not isinstance(embeddingDim, Integral) or embeddingDim <= 0:
            raise ValueError("embeddingDim должен быть положительным целым числом")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed должен быть неотрицательным целым числом")
        self.embeddingDim = int(embeddingDim)
        self.seed = int(seed)

    async def askSurvey(
        self, systemPrompt: str, prompt: str, respondentId: str, surveyDate: date
    ) -> InflationSurveyRespond:
        # Не используем hash(): его результат может меняться между процессами.
        key = f"{self.seed}|{surveyDate.toordinal()}|{respondentId}".encode("utf-8")
        entropy = int.from_bytes(blake2b(key, digest_size=16).digest(), "little")
        emb_seed, prob_seed = np.random.SeedSequence(entropy).spawn(2)

        embedding = np.random.default_rng(emb_seed).standard_normal(
            self.embeddingDim, dtype=np.float32
        )
        # Независимый поток: изменение размерности не меняет распределение.
        values = np.arange(-10, 101, dtype=np.float64)
        probabilities = np.random.default_rng(prob_seed).dirichlet(np.ones(values.size))
        expectation = float(values @ probabilities)

        result = InflationSurveyRespond(respondent_id=respondentId)
        result.target_date = surveyDate.strftime("%d.%m.%Y")
        result.embedding = ";".join(format(float(x), ".9g") for x in embedding)
        result.numeric_distribution = ";".join(format(p, ".17g") for p in probabilities)
        result.numeric_distribution_min = int(values[0])
        result.numeric_distribution_max = int(values[-1])
        result.expected_inflation_12m_pct = expectation
        result.expected_inflation_12m_pct_cat = f"{expectation:.15f}%"
        return result
