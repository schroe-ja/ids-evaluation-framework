from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from ids_eval.data.dataset import Dataset
from ids_eval.dto.run_config import RunConfig
from ids_eval.enumeration.feature_selection_method import FeatureSelectionMethod
from ids_eval.enumeration.internal_label import InternalLabel


class DatasetFeatureSelector:
    """Handles the selection of features from datasets based on configured methods."""

    def __init__(self, config: RunConfig):
        self.config: RunConfig = config
        self.metadata = {"steps": []}
        self.logger = logging.getLogger(__name__)

    @staticmethod
    def _load_dataset(dataset: pd.DataFrame) -> Dataset:

        X_train, X_test, y_train, y_test = dataset

        return Dataset(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test
        )

    def select_features(self, datasets: list[pd.DataFrame]) -> list[pd.DataFrame]:

        processed_datasets = []

        for i, dataset in enumerate(datasets):

            conf_dataset = self.config.data_manager.dataset[i]
            config = conf_dataset.feature_selector

            if not config or config.method == FeatureSelectionMethod.NONE:
                self.logger.warning(f"No feature selector defined for dataset {conf_dataset.name}. Skipping.")

                processed_datasets.append(dataset)
                continue

            self.logger.info(f"Applying feature selection method '{config.method.value}' to dataset {i}.")

            data = self._load_dataset(dataset)

            match config.method:
                case FeatureSelectionMethod.LOGISTIC_REGRESSION:
                    processed_dataset = self._logistic_regression(data, i)
                case FeatureSelectionMethod.VARIANCE_THRESHOLD:
                    processed_dataset = self._variance_threshold(data, i)
                case FeatureSelectionMethod.CORRELATION_THRESHOLD:
                    processed_dataset = self._correlation_threshold(data, i)
                case _:
                    self.logger.error(f"Unsupported feature selection method: {config.method}")
                    raise ValueError(f"Unsupported feature selection method: {config.method}")

            processed_datasets.append(processed_dataset)

        self.logger.info("Feature selection completed for all datasets.")

        return processed_datasets

    def _logistic_regression(self, dataset: Dataset, config_index: int) -> pd.DataFrame:

        self.logger.info("Using Logistic Regression to select features.")

        params = self.config.data_manager.dataset[config_index].feature_selector.params
        if params is None:
            raise ValueError("Parameters for logistic regression feature selection are not configured.")

        X_train_new = dataset.X_train.replace(
            [np.inf, -np.inf], np.nan
            ).drop(columns=InternalLabel.__values__(), errors="ignore") # Ensure 'attack_category' and 'target_label' are not in X

        y = dataset.y_train

        X_test_new = dataset.X_test.replace(
            [np.inf, -np.inf], np.nan
            ).reindex(columns=X_train_new.columns)

        logreg_model = LogisticRegression(
            C=params.C,
            penalty=params.penalty.value,
            solver=params.solver.value,
            max_iter=params.max_iter,
            random_state=self.config.general.seed,
        )

        selector = SelectFromModel(logreg_model, threshold=params.threshold)

        num_cols = X_train_new.select_dtypes(include=np.number).columns
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)

        scaler = StandardScaler()
        X_fit = scaler.fit_transform(imputer.fit_transform(X_train_new[num_cols]))

        selector.fit(X_fit, y.values.ravel())
        selected_num = num_cols[selector.get_support()]

        if len(selected_num) == 0:
            raise ValueError("Logistic regression feature selection removed all numeric features.")

        selected_features = [c for c in X_train_new.columns if c in selected_num or c not in num_cols]

        X_train_selected = X_train_new.loc[:, selected_features]
        X_test_selected = X_test_new.loc[:, selected_features]

        self.logger.info(f"Selected {len(selected_features)} features using Logistic Regression.")
        self.metadata["steps"].append({
            "action": "logistic_regression_feature_selection",
            "selected_count": len(selected_features),
            "selected_features": selected_features,
        })

        # Reconstruct the DataFrame with selected features and original labels
        return X_train_selected, X_test_selected, dataset.y_train, dataset.y_test

    def _variance_threshold(self, dataset: Dataset, config_index: int) -> pd.DataFrame:

        self.logger.info("Using Variance Threshold to select features.")

        params = self.config.data_manager.dataset[config_index].feature_selector.params
        threshold = float(params.threshold) if params and hasattr(params, "threshold") else 0.0

        X_train_new = dataset.X_train.drop(
            columns=InternalLabel.__values__(), errors="ignore"
        ).replace([np.inf, -np.inf], np.nan)

        X_test_new = dataset.X_test.drop(
            columns=InternalLabel.__values__(), errors="ignore"
        ).replace([np.inf, -np.inf], np.nan).reindex(columns=X_train_new.columns)

        num_cols = X_train_new.select_dtypes(include=np.number).columns

        selector = VarianceThreshold(threshold=threshold)
        selector.fit(X_train_new[num_cols])   

        selected_num = num_cols[selector.get_support()]

        if len(selected_num) == 0:
            raise ValueError("Variance threshold removed all numeric features.")

        dropped = [c for c in num_cols if c not in selected_num]
        selected_features = [c for c in X_train_new.columns if c in selected_num or c not in num_cols]

        X_train_selected = X_train_new.loc[:, selected_features]
        X_test_selected = X_test_new.loc[:, selected_features]

        self.logger.info(f"Selected {len(selected_features)} features using VarianceThreshold with threshold={threshold}.")

        self.metadata["steps"].append({
            "action": "variance_threshold_feature_selection",
            "selected_count": len(selected_features),
            "selected_features": selected_features,
            "dropped_features": dropped,
            "threshold": threshold,
        })

        # Reconstruct the DataFrame with selected features and original labels
        return X_train_selected, X_test_selected, dataset.y_train, dataset.y_test

    def _correlation_threshold(self, dataset: Dataset, config_index: int) -> pd.DataFrame:

        self.logger.info("Using Correlation Threshold to select features.")

        params = self.config.data_manager.dataset[config_index].feature_selector.params
        threshold = float(params.threshold) if params and hasattr(params, "threshold") else 0.95

        X_train_new = dataset.X_train.drop(columns=InternalLabel.__values__(), errors="ignore")
        X_test_new = dataset.X_test.drop(
            columns=InternalLabel.__values__(), errors="ignore"
        ).reindex(columns=X_train_new.columns)

        X_numeric = X_train_new.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)

        corr_matrix = X_numeric.corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]

        selected_features = X_train_new.columns.drop(to_drop)

        X_train_selected = X_train_new.loc[:, selected_features]
        X_test_selected = X_test_new.loc[:, selected_features]

        self.logger.info(f"Dropped {len(to_drop)} highly correlated features (threshold={threshold}).")
        self.metadata["steps"].append({
            "action": "correlation_threshold_feature_selection",
            "dropped_count": len(to_drop),
            "dropped_features": to_drop,
            "threshold": threshold,
        })

        return X_train_selected, X_test_selected, dataset.y_train, dataset.y_test
