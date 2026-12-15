from dataclasses import dataclass

@dataclass
class ExperimentsConfiguration:
    useEconomy: bool = False
    usePolitics: bool = False
    useNews: bool = False
    useANews: bool = False
    useInflation: bool = False
    useKeyRateIncrements: bool = False
    useMarkerGoods: bool = False
    useFamilyInformation: bool = False
    useFamilyExpenses: bool = False
    useStateExpenses: bool = False
    useRegionalInflation: bool = False
    usePreviousInflationExpectations: bool = False
    useIndividualRLMSData: bool = False
    InflationExpectationsPeriod: str = '1 year'

    def get_active_features(self) -> list:
        """Возвращает список активных фич"""
        features = []
        if self.useEconomy:
            features.append('economy')
        if self.usePolitics:
            features.append('politics')
        if self.useNews:
            features.append('news')
        if self.useANews:
            features.append('a_news')
        if self.useInflation:
            features.append('inf')
        if self.useKeyRateIncrements:
            features.append('key')
        if self.useRegionalInflation:
            features.append('inf_reg')
        if self.useFamilyInformation:
            features.append('family_info')
        if self.useFamilyExpenses:
            features.append('family_exp')
        if self.useStateExpenses:
            features.append('state_exp')
        if self.useIndividualRLMSData:
            features.append('individual_info')
        if self.usePreviousInflationExpectations:
            features.append('previous_exp')
        if self.useMarkerGoods:
            features.append('marker_goods')
        features.append(f'IE_period')
        return features

    def get_feature_names_en(self) -> list[str]:
        """Возвращает английские названия активных фич"""
        names_map = {
            'economy': 'Economy',
            'politics': 'Politics',
            'news': 'News',
            'a_news': 'ANews',
            'inf': 'Inflation',
            'key': 'Key Rate Increments',
            'inf_reg': 'Regional inflation',
            'family_info': 'Family Information',
            'family_exp': 'Family Expenses',
            'state_exp': 'State Expenses',
            'individual_info': 'Individual Information',
            'previous_exp': 'Previous Inflation Expectations',
            'marker_goods': 'Marker Goods',
            'IE_period': f'Inflation Expectations period = {self.InflationExpectationsPeriod}'
        }
        active = self.get_active_features()
        return [names_map[f] for f in active]

    def get_feature_abbr(self) -> str:
        """Возвращает краткое сокращение для активных фич"""
        abbr_map = {
            'economy': 'Econ',
            'politics': 'Pol',
            'news': 'News',
            'a_news': 'ANews',
            'inf': 'Inf',
            'key': 'Key',
            'inf_reg': 'InfReg',
            'family_info': 'FamInf',
            'family_exp': 'FamExp',
            'state_exp': 'StExp',
            'individual_info': 'IndInfo',
            'previous_exp': 'PrevInfExp',
            'marker_goods': 'MGoods',
            'IE_period': f'IEPeriod({self.InflationExpectationsPeriod})'
        }
        active = self.get_active_features()
        if not active:
            return 'Base'
        return '_'.join(abbr_map[f] for f in active)
