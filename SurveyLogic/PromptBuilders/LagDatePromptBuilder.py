from datetime import date
from dateutil.relativedelta import relativedelta

from SurveyLogic.PromptBuilders.BasePromptBuilder import BasePromptBuilder
from SurveyLogic.PromptBuilders.Profiles.ProfileData import ProfileData


class LagDatePromptBuilder(BasePromptBuilder):
    def __init__(self, promptBuilder: BasePromptBuilder, lagMonth: int = 12):
        self.lagMonth = lagMonth
        self.promptBuilder = promptBuilder

    def buildPrompt(self, surveyDate: date, profile: ProfileData):
        newDate = surveyDate - relativedelta(months=self.lagMonth)
        return self.promptBuilder.buildPrompt(newDate, profile)
