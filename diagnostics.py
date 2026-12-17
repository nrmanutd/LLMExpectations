import sys
import platform
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

print("Python:", sys.version)
print("Platform:", platform.platform())
print("Processor:", platform.processor())
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Sklearn:", sklearn.__version__)
print("XGBoost:", xgb.__version__)
print("XGBoost build:", xgb.build_info())