from dataclasses import dataclass

import pandas as pd

@dataclass
class Dataset:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.DataSeries
    y_test: pd.DataSeries