from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.linear_model import LogisticRegression

from ids_eval.dto.run_config import RunConfig
from ids_eval.data.dataset import Dataset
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
            
            if (
                not self.config.data_manager.dataset[i].feature_selector
                or self.config.data_manager.dataset[i].feature_selector.method == FeatureSelectionMethod.NONE
            ):
                self.logger.warning(
                    f"No feature selector defined for dataset {self.config.data_manager.dataset[i].name}. Skipping."
                )
                processed_datasets.append(dataset)
                continue

            config = self.config.data_manager.dataset[i].feature_selector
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

        X_train_new = (
            dataset.X_train
            .replace([np.inf, -np.inf], np.nan)
            .dropna(axis=1) # LogisticRegression is sensitive to NaNs and infinities
            .drop(columns=InternalLabel.__values__(), errors="ignore") # Ensure 'attack_category' and 'target_label' are not in X
        )
        y = dataset.y_train[InternalLabel.TARGET_LABEL.value]

        X_test_new = (
            dataset.X_test
            .replace([np.inf, -np.inf], np.nan)
            .reindex(columns=X_train_new.columns)
        )

        logreg_model = LogisticRegression(
            C=params.C,
            penalty=params.penalty.value,
            solver=params.solver.value,
            max_iter=params.max_iter,
            random_state=self.config.general.seed,
        )

        selector = SelectFromModel(logreg_model, threshold=params.threshold)

        X_train_array = selector.fit_transform(X_train_new, y.values.ravel())
        selected_features_mask = selector.get_support()
        selected_features = X_train_new.columns[selected_features_mask]

        X_train_selected = pd.DataFrame(
            X_train_array,
            columns=selected_features,
            index=X_train_new.index,
        )

        X_test_selected = pd.DataFrame(
            selector.transform(X_test_new),
            columns=selected_features,
            index=X_test_new.index,
        )

        self.logger.info(f"Selected {len(selected_features)} features using Logistic Regression.")
        self.metadata["steps"].append(
            {
                "action": "logistic_regression_feature_selection",
                "selected_count": len(selected_features),
                "selected_features": selected_features.tolist(),
            }
        )

        # Reconstruct the DataFrame with selected features and original labels
        selected_df = pd.concat([X_train_selected, X_test_selected]).sort_index()
        target = pd.concat([y, dataset.y_test]).reindex(selected_df.index)
        
        #selected_df[InternalLabel.ATTACK_CATEGORY.value] = dataset[InternalLabel.ATTACK_CATEGORY.value]
        #selected_df[InternalLabel.TARGET_LABEL.value] = dataset[InternalLabel.TARGET_LABEL.value]
        selected_df = pd.concat([selected_df, target], axis=1)
        
        return selected_df

    def _variance_threshold(self, dataset: Dataset, config_index: int) -> pd.DataFrame:

        self.logger.info("Using Variance Threshold to select features.")

        params = self.config.data_manager.dataset[config_index].feature_selector.params
        threshold = float(params.threshold) if params and hasattr(params, "threshold") else 0.0

        X_train_new = (
            dataset.X_train
            .drop(columns=InternalLabel.__values__(), errors="ignore")
            .select_dtypes(include=np.number)  # Variance is only for numeric features
        )
        X_train_new = X_train_new.replace([np.inf, -np.inf], np.nan).dropna(axis=1)

        X_test_new = (
            dataset.X_test
            .drop(columns=InternalLabel.__values__(), errors="ignore")
            .select_dtypes(include=np.number)  # Variance is only for numeric features
        )
        X_test_new = (
            X_test_new.replace([np.inf, -np.inf], np.nan)
            .reindex(columns=X_train_new.columns)
        )

        selector = VarianceThreshold(threshold=threshold)
        X_train_array = selector.fit_transform(X_train_new)

        selected_features = X_train_new.columns[selector.get_support()]

        X_test_array = selector.transform(X_test_new)

        X_train_selected = pd.DataFrame(
            X_train_array, columns=selected_features, index=X_train_new.index
        )
        X_test_selected = pd.DataFrame(
            X_test_array, columns=selected_features, index=X_test_new.index
        )

        self.logger.info(
            f"Selected {len(selected_features)} features using VarianceThreshold with threshold={threshold}."
        )
        self.metadata["steps"].append(
            {
                "action": "variance_threshold_feature_selection",
                "selected_count": len(selected_features),
                "selected_features": selected_features.tolist(),
                "threshold": threshold,
            }
        )

        # Reconstruct the DataFrame
        selected_df = pd.concat([X_train_selected, X_test_selected]).sort_index()
        # Add back non-numeric columns and labels that were dropped
        target = pd.concat([dataset.y_train, dataset.y_test]).reindex(selected_df.index)
        
        return pd.concat([selected_df, target], axis=1)

    def _correlation_threshold(self, dataset: Dataset, config_index: int) -> pd.DataFrame:

        self.logger.info("Using Correlation Threshold to select features.")

        params = self.config.data_manager.dataset[config_index].feature_selector.params
        threshold = float(params.threshold) if params and hasattr(params, "threshold") else 0.95

        y = dataset.y_train[InternalLabel.TARGET_LABEL.value]

        X_train_new = dataset.X_train.drop(columns=InternalLabel.__values__(), errors="ignore")
        X_test_new = dataset.X_test.drop(
            columns=InternalLabel.__values__(), errors="ignore"
        ).reindex(columns=X_train_new.columns)

        X_numeric = X_train_new.select_dtypes(include=np.number)

        corr_matrix = X_numeric.corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]

        selected_features = X_train_new.columns.drop(to_drop)

        X_train_selected = X_train_new.loc[:, selected_features]
        X_test_selected = X_test_new.loc[:, selected_features]

        self.logger.info(f"Dropped {len(to_drop)} highly correlated features (threshold={threshold}).")
        self.metadata["steps"].append(
            {
                "action": "correlation_threshold_feature_selection",
                "dropped_count": len(to_drop),
                "dropped_features": to_drop,
                "threshold": threshold,
            }
        )

        selected_df = pd.concat([X_train_selected, X_test_selected]).sort_index()
        targets = pd.concat([dataset.y_train, dataset.y_test]).reindex(selected_df.index)
        
        return pd.concat([selected_df, targets], axis=1)
