from dataclasses import dataclass
from typing import Any

import pandas as pd

from ids_eval.data.dataset import Dataset


@dataclass
class FeatureSelectionResultCheck:
    feature_names: list[str]
    result: pd.DataFrame
    dataset: Dataset
    target_col: str
    selector_instance: Any
    fsl: str
    sc: bool = True
    sf: bool = True
