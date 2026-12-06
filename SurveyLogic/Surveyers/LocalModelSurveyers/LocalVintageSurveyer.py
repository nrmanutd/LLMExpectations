import asyncio
from abc import abstractmethod
from datetime import date
from threading import Lock

from SurveyLogic.SurveyResults.InflationSurveyRespond import InflationSurveyRespond
from SurveyLogic.Surveyers.BaseSurveyer import BaseSurveyer


class LocalVintageSurveyer(BaseSurveyer):
    """One instance per GPU. All calls share the currently loaded vintage."""

    def __init__(self, cutoffs, logger):
        self._cutoffs = sorted(cutoffs)
        self.logger = logger
        self._lock = Lock()
        self._active_cutoff = None

    def select_vintage(self, surveyDate: date) -> date:
        for cutoff in reversed(self._cutoffs):
            if cutoff < surveyDate:
                return cutoff
        raise ValueError(f"No eligible vintage before {surveyDate}")

    async def askSurvey(self, systemPrompt: str, prompt: str, respondentId: str, surveyDate: date):
        cutoff = self.select_vintage(surveyDate)
        return await asyncio.to_thread(
            self._ask_locked, cutoff, systemPrompt, prompt, respondentId, surveyDate
        )

    def _ask_locked(self, cutoff, system_prompt, prompt, respondent_id, survey_date):
        # Lock the worker itself: cancelling the awaiting coroutine cannot
        # allow a new worker to unload weights during an ongoing GPU call.
        with self._lock:
            if self._active_cutoff != cutoff:
                self._clear()
                try:
                    self._model_id, self._revision = self._load(cutoff)
                except Exception:
                    self._clear()
                    raise
                self._active_cutoff = cutoff
                self.logger.logDebug(f"Loaded {self._model_id} @ {self._revision}")

            answer = self._answer(system_prompt, prompt)
            self.logger.logDebug(
                f"surveyer={type(self).__name__}, cutoff={cutoff}, raw_answer={answer!r}"
            )

            print('=====')
            print(f'{system_prompt}\n{prompt}')
            print(f'Answer: {answer}')
            print('=====')

            result = InflationSurveyRespond(respondent_id=respondent_id)
            result.expected_inflation_12m_pct_cat = answer
            result.target_date = survey_date.strftime('%d.%m.%Y')

            return result

    def _clear(self):
        self._active_cutoff = None
        self._unload()

    async def aclose(self):
        await asyncio.to_thread(self._close_locked)

    def _close_locked(self):
        with self._lock:
            self._clear()

    @abstractmethod
    def _load(self, cutoff):
        """Load local weights and return (model_id, revision)."""
        raise NotImplementedError

    @abstractmethod
    def _unload(self):
        raise NotImplementedError

    @abstractmethod
    def _answer(self, system_prompt, prompt):
        raise NotImplementedError
