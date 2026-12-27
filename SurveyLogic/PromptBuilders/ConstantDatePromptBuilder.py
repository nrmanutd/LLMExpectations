from datetime import date

from SurveyLogic.PromptBuilders.BasePromptBuilder import BasePromptBuilder
from SurveyLogic.PromptBuilders.Profiles.ProfileData import ProfileData


class ConstantDatePromptBuilder(BasePromptBuilder):
    def __init__(self, promptBuilder: BasePromptBuilder, dateToReplace: date):
        self.dateToReplace = dateToReplace
        self.promptBuilder = promptBuilder

    def buildPrompt(self, surveyDate: date, profile: ProfileData):
        return self.promptBuilder.buildPrompt(self.dateToReplace, profile)