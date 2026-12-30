completedSurveys = [
        ('mlcluster_qwen38_async_all_prevexp_-6d', 'QWEN 3.8 (все данные + IE - markers, -7d от Инфом)'),
        #('mlcluster_qwen36_async_all_time', 'QWEN 3.6 (все данные, в день Инфом)'),
        #('mlcluster_qwen36_async_all_time_week_before', 'QWEN 3.6 (все данные, -7d от Инфом)'),
        #('mlcluster_qwen36_async_all_two_weekbefore', 'QWEN 3.6 (все данные, -2w от Инфом)'),
        #('mlcluster_qwen36_async_nousdrub_time_week_before', 'QWEN 3.6 (без usdrub, -7d от Инфом)'),
        #('mlcluster_qwen36_async_nousdrub_time', 'QWEN 3.6 (без usdrub, в день Инфом)'),
        ('mlcluster_qwen36_async_norlms_weekbefore', 'QWEN 3.6 (без RLMS, -7d от Инфом)'),
        ('mlcluster_qwen36_async_only_rlms_-1week', 'QWEN 3.6 (только RLMS, -7d от Инфом)'),
        ('mlcluster_qwen38_async_no_rlms_prevexp_-6d', 'QWEN 3.8 (без RLMS + IE - markers, -7d от Инфом)'),
        ('mlcluster_qwen38_async_no_goods_no_previous_ie_prevexp_-6d', 'QWEN 3.8 (RLMS pass - markers - IE - , -7d от Инфом)'),
        ('mlcluster_qwen38_async_no_rlms_-6d', 'QWEN 3.8 (без RLMS без IE без маркеров + общ инфо, -7d от Инфом'),
        ('mlcluster_qwen38_async_norlms_noIE_keyrate_-6d', 'QWEN 3.8 (без RLMS без IE + ключ, -7d от Инфом)'),
        ('mlcluster_qwen36_async_rlms_pass_noIE_keyrate_-6d', 'QWEN 3.8 (RLMS pass -IE + ключ, -7d от Инфом)'),
        ('mlcluster_qwen36_async_rlms_pass_noIE_keyrate_news_-6d', 'QWEN 3.8 (news + RLMS pass -IE + ключ, -7d от Инфом)'),
        ('mlcluster_qwen36_async_no_rlms_pass_noIE_keyrate_news_-6d', 'QWEN 3.8 (news - RLMS - IE + ключ, 7d от Инфом)'),
        ('mlcluster_qwen36_async_rlms_expenses_noIE_keyrate_news_-6d', 'QWEN 3.8 (news + RLMS e - IE + ключ, 7d от Инфом)'),
        ('mlcluster_qwen36_async_norlms_pass_noIE_nokeyrate_-6d', 'QWEN 3.8 (news + RLMS e - IE - ключ, 7d от Инфом)'),
        ('mlcluster_qwen38_async_norlms_pass_noIE_nokeyrate_nonews_-6d', 'QWEN 3.8 (RLMS e -news -IE -ключ, 7d от Инфом)'),
        ('mlcluster_qwen38_async_norlms_noIE_nokeyrate_-6d', 'QWEN 3.8 (-RLMS +news -IE -ключ, 7d от Инфом)'),
        ('mlcluster_qwen38_async_rlmse_news_nomarkers_-6d', 'QWEN 3.8 (+RLMS e +news -markers, 7d)'),
        ('mlcluster_qwen38_async_news_rlmse_reginf_-6d', 'QWEN 3.8 (+RLMS e +news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_news_rlmsfull_reginf_-6d', 'QWEN 3.8 (+RLMS full  +news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_no_news_rlmsfull_reginf_-6d', 'QWEN 3.8 (+RLMS full  -news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_no_news_rlms_e_reginf_-6d', 'QWEN 3.8 (+RLMS e  -news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_anews_rlms_full_reginf_-6d', 'QWEN 3.8 (+RLMS full  +anews +reg inf, 7d)'),
        ('mlcluster_qwen38_async_anews_rlms_e_reginf_-6d', 'QWEN 3.8 (+RLMS e  +anews +reg inf, 7d)'),
        ('mlcluster_qwen38_async_news_only_-6d', 'QWEN 3.8 (news only, 7d)'),
        ('mlcluster_qwen38_async_news_reginf_only_-6d', 'QWEN 3.8 (+news +reg inf, 7d)'),
        ('mlcluster_qwen38_async_reginf_only_-6d', 'QWEN 3.8 (reg inf, 7d)'),
        ('mlcluster_qwen38_async_news_rlms_exp_-6d', 'QWEN 3.8 (+news +rlms e, 7d)'),
        ('mlcluster_qwen38_async_only_rlms_exp_-6d', 'QWEN 3.8 (rlms e, 7d)'),
        ('mlcluster_gemma3_27b_async_news_only_-6d', 'Gemma 3 27b (news only, 7d)'),
        ('mlcluster_gemma3_27b_async_news_rlms_e_-6d', 'Gemma 3 27b (+news +rlms e, 7d)'),
        ('mlcluster_llama33_70b_async_news_only_-6d', 'LLama 70b (news only, 7d)'),
        ('mlcluster_llama33_70b_async_news_rlms_e_-6d', 'LLama 70b (+news +rlms e, 7d)'),
        ('mlcluster_llama33_70b_async_hard_data_-6d', 'LLama 70b (hard data, 7d)'),
        ('mlcluster_gemma3_27b_async_hard_data_-6d', 'Gemma 3 27b (hard data, 7d)'),
        ('mlcluster_gwen38_27b_async_news_hard_data_-6d', 'QWEN 3.8 (news + hard data, 7d)'),
        ('mlcluster_gemma3_27b_async_news_hard_data_-6d', 'Gemma 3 27b (news + hard data, 7d)'),
        ('mlcluster_llama33_70b_async_news_hard_data_-6d', 'LLama 70b (news + hard data, 7d)'),
        ('local_datedgpt_llm_news_harddata_-6d_test', 'DatedGPT 1.5b (news + hard data, 7d)'),
        ('local_datedgpt_llm_harddata_-6d_test', 'DatedGPT 1.5b (hard data only, 7d)'),
        ('local_datedGPT_llm_news_harddata_-6d', 'DatedGPT 1.5b (news + hard data, 7d)'),
        ('local_chrono_llm_news_harddata_-6d', 'Chrono 1.5b (news + hard data, 7d)'),
        ('local_pit_llm_news_harddata_-6d', 'PITGPT 4b (news + hard data, 7d)'),
        ('local_datedgpt_llm_emb_news_harddata_-6d', 'DatedGPT 1.5b (news + hard data emb, 7d)'),
        ('local_chrono_llm_emb_news_harddata_-6d', 'Chrono 1.5b (news + hard data emb, 7d)'),
        ('local_pit_llm_emb_news_harddata_-6d', 'PITGPT 4b (news + hard data emb, 7d)'),
        ('local_datedgpt_llm_emb_harddata_only_-6d', 'DatedGPT 1.5b (hard data emb, 7d)'),
        ('local_chrono_llm_emb_harddata_only_-6d', 'Chrono 1.5b (hard data emb, 7d)'),
        ('local_pit_llm_emb_harddata_only_-6d', 'PITGPT 4b (hard data emb, 7d)'),
        ('local_datedgpt_llm_emb_news_only_-6d', 'DatedGPT 1.5b (news emb, 7d)'),
        ('local_chrono_llm_emb_news_only_-6d', 'Chrono 1.5b (news emb, 7d)'),
        ('local_pit_llm_emb_news_only_-6d', 'PITGPT 4b (news emb, 7d)'),
]

def getModelName(name: str):
        if name == 'pit':
            return 'PITGPT 4b'
        if name == 'pit15':
            return 'PITGPT 1.5b'
        if name == 'pit4':
            return 'PITGPT base 4b'
        if name == 'chrono':
            return 'Chrono 1.5b'
        if name == 'datedgpt':
            return 'DatedGPT 1.5b'
        if name == 'random_4096' or name == 'random_1536' or name == 'random_2048':
            return name.replace('r', 'R').replace('_', ' ')
        raise ValueError(f'Incorrect model type: {name}')

def getPromptType(prompt: str):
        if prompt == 'news_harddata':
                return 'news + hard data emb'
        if prompt == 'news_only':
                return 'news emb'
        if prompt == 'harddata_only':
                return 'hard data emb'
        if prompt == 'random':
                return 'random'

        raise ValueError(f'Incorrect prompt type: {prompt}')

def readSurveysWithAheadPeriodQuestion():
        models = ['datedgpt', 'chrono', 'pit']
        #models = ['random_4096', 'random_1536', 'random_2048']
        cfgs = ['news_harddata', 'news_only', 'harddata_only']
        periods = ['1 week', '1 month', '2 months', '3 months', '4 months', '5 months', '6 months', '1 year', '1.5 years', '2 years', '3 years']
        #periods = ['1 year']

        result = []
        for i in range(len(models)):
            for j in range(len(cfgs)):
                for k in range(len(periods)):

                    currentModel = models[i]
                    currentPeriod = periods[k]
                    currentPromptType = cfgs[j]
                    experimentUniqueName = f'local_{currentModel}_llm_emb_{currentPromptType}_-6d_{currentPeriod}'

                    key = f'{getModelName(currentModel)} ({getPromptType(currentPromptType)}, 7d)'
                    result.append((experimentUniqueName, key, currentPeriod))

        return result, 'news_hard'

def readSurveysWithCBRNewsConst():
    readSurveysWithCBRNews('_const_date')

def readSurveysWithCBRNews(modifier: str=''):
        models = ['pit', 'pit4', 'pit15', 'chrono', 'datedgpt']#['pit', 'datedgpt', 'chrono', 'pit15', 'pit4']
        #models = ['random_4096', 'random_1536', 'random_2048']
        cfgs = ['harddata_only', 'news_only']
        periods = ['1 week', '1 month', '2 months', '3 months', '4 months', '5 months', '6 months', '1 year']
        #periods = ['1 year']

        result = []
        for i in range(len(models)):
            for j in range(len(cfgs)):
                for k in range(len(periods)):

                    currentModel = models[i]
                    currentPeriod = periods[k]
                    currentPromptType = cfgs[j]

                    if 'lag_' in modifier and currentPromptType != 'news_only':
                        continue

                    experimentUniqueName = f'local_{currentModel}_llm_cbr_dates{modifier}_emb_{currentPromptType}_-6d_{currentPeriod}'

                    key = f'{getModelName(currentModel)} ({getPromptType(currentPromptType)}, 7d)'
                    result.append((experimentUniqueName, key, currentPeriod))

        return result, 'cbr'

def generateRandomEmbeddings(count: int = 100):
        #models = ['datedgpt', 'chrono', 'pit']
        models = ['random_4096', 'random_1536', 'random_2048']#, 'random_1536', 'random_2048']
        cfgs = ['random']
        periods = ['1 year']#['1 week', '1 month', '2 months', '3 months', '4 months', '5 months', '6 months', '1 year']

        result = []
        for i in range(len(models)):
            for j in range(len(cfgs)):
                for k in range(len(periods)):
                        for l in range(count):
                            if l%10 == 0:
                                print(f'Current l: {l}')
                            currentModel = models[i]
                            currentPeriod = periods[k]
                            currentPromptType = cfgs[j]
                            experimentUniqueName = f'local_{currentModel}_llm_emb_{currentPromptType}_{l}_-6d_{currentPeriod}'

                            modelName = currentModel.replace('random_', 'RandomGen ')
                            key = f'{modelName}_{l} ({getPromptType(currentPromptType)}, 7d)'
                            result.append((experimentUniqueName, key, currentPeriod))

        print('Finished generating random...')
        return result, 'random'