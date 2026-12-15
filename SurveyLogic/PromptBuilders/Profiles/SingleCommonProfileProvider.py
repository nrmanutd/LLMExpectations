import glob
import os
from datetime import date
from pathlib import Path

from SurveyLogic.PromptBuilders.Profiles.BaseProfilesProvider import BaseProfilesProvider
from SurveyLogic.PromptBuilders.Profiles.ProfileDataLoader import ProfileDataLoader


class SingleCommonProfileProvider(BaseProfilesProvider):
    def __init__(self, profilesFolder: Path, profileLoader: ProfileDataLoader):
        self.profileLoader = profileLoader
        self.profilesFolder = profilesFolder

    def getProfiles(self, surveyDate: date):
        folderPath = self.profilesFolder/'2024'
        pattern = os.path.join(folderPath, "*.json")
        json_files = glob.glob(pattern)

        filePath = json_files[0]
        profile = self.profileLoader.loadProfile(filePath)
        profile.currentLocalityRegionCode = '99'

        return [profile]