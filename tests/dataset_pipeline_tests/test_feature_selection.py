import logging
import unittest

from types import SimpleNamespace

import numpy as np
import pandas as pd
from tensorflow.keras.datasets import mnist

from ids_eval.enumeration.internal_label import InternalLabel
from ids_eval.data.dataset import Dataset
from ids_eval.dataset_pipeline.dataset_feature_selector import DatasetFeatureSelector

from tests.data.feature_selection import FeatureSelectionResultCheck

class TestFeatureSelection(unittest.TestCase):
    def setUp(self) -> None:
        self.c = 1.0
        self.penalty = SimpleNamespace(value="l2")
        self.solver = SimpleNamespace(value="lbfgs")
        self.max_iter = 200
        self.threshold = 0.01

    @staticmethod
    def _load_test_data() -> tuple[Dataset, list[str], str]:

        (images_train, labels_train), (images_test, labels_test) = mnist.load_data()

        # Test only a part of the dataset
        train_images = images_train[:200].reshape(200, -1).astype(np.float32)
        test_images = images_test[:50].reshape(50, -1).astype(np.float32)

        feature_names = [f"pixel_{i}" for i in range(train_images.shape[1])]
        train_index = range(200)
        test_index = range(200, 250)
    
        X_train = pd.DataFrame(train_images, columns=feature_names, index=train_index)
        X_test = pd.DataFrame(test_images, columns=feature_names, index=test_index)

        target_col = InternalLabel.TARGET_LABEL.value
        y_train = pd.DataFrame({target_col: labels_train[:200]}, index=train_index)
        y_test = pd.DataFrame({target_col: labels_test[:50]}, index=test_index)

        dataset = Dataset(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test
        )

        return dataset, feature_names, target_col
    
    def _make_selector_instance(self, params):
        
        config = SimpleNamespace(
            data_manager=SimpleNamespace(
                dataset=[
                    SimpleNamespace(
                        feature_selector=SimpleNamespace(params=params)
                    )
                ]
            ),
            general=SimpleNamespace(seed=42)
        )

        selector_instance = DatasetFeatureSelector.__new__(DatasetFeatureSelector)
        selector_instance.config = config
        selector_instance.logger = logging.getLogger("test")
        selector_instance.metadata = {"steps": []}

        return selector_instance
    
    def _calculate_result(self, fsrc: FeatureSelectionResultCheck) -> None:

        selected_count = "selected_count" if fsrc.sc else "dropped_count"
        selected_features = "selected_features" if fsrc.sf else "dropped_features"

        result = fsrc.result
        dataset = fsrc.dataset
        target_col = fsrc.target_col
        selector_instance = fsrc.selector_instance
        feature_names = fsrc.feature_names

        self.assertEqual(len(result), len(dataset.X_train) + len(dataset.X_test))
        self.assertIn(fsrc.target_col, fsrc.result.columns)
        self.assertTrue(fsrc.result.index.is_unique)

        expected_target = pd.concat([dataset.y_train, dataset.y_test])[target_col].reindex(result.index)
        pd.testing.assert_series_equal(result[target_col], expected_target)
        
        step = selector_instance.metadata["steps"][-1]
        self.assertEqual(step["action"], fsrc.fsl)
        self.assertEqual(step[selected_count], len(step[selected_features]))
        self.assertTrue(set(step[selected_features]).issubset(feature_names))

        recorded_features = set(step[selected_features])

        if fsrc.sf:  # selected_features
            self.assertTrue(recorded_features.issubset(result.columns))
        else:   # dropped_features
            self.assertTrue(recorded_features.isdisjoint(result.columns))

    """
    Feature test functions start here
    """
    def test_logistic_regression(self) -> None:
        
        dataset, feature_names, target_col = self._load_test_data()

        params = SimpleNamespace(
            C=self.c,
            penalty=self.penalty,
            solver=self.solver,
            max_iter=self.max_iter,
            threshold=self.threshold
        )

        selector_instance = self._make_selector_instance(params)

        result = selector_instance._logistic_regression(dataset, config_index=0)

        self._calculate_result(FeatureSelectionResultCheck(
            feature_names=feature_names,
            result=result,
            dataset=dataset,
            target_col=target_col,
            selector_instance=selector_instance,
            fsl="logistic_regression_feature_selection",
        ))
        self._calculate_result(feature_names, result, dataset, target_col, selector_instance, "logistic_regression_feature_selection")
    
    def test_variance_threshold(self) -> None:

        dataset, feature_names, target_col = (self._load_test_data())

        params = SimpleNamespace(threshold=0.0)
        selector_instance = self._make_selector_instance(params)

        result = selector_instance._variance_threshold(dataset, config_index=0)

        self._calculate_result(FeatureSelectionResultCheck(
            feature_names=feature_names,
            result=result,
            dataset=dataset,
            target_col=target_col,
            selector_instance=selector_instance,
            fsl="variance_threshold_feature_selection",
        ))
        self._calculate_result(feature_names, result, dataset, target_col, selector_instance, "variance_threshold_feature_selection")

    def test_correlation_threshold(self) -> None:
        dataset, feature_names, target_col = (self._load_test_data())

        params = SimpleNamespace(threshold=0.95)
        selector_instance = self._make_selector_instance(params)

        result = selector_instance._correlation_threshold(dataset, config_index=0)

        self._calculate_result(FeatureSelectionResultCheck(
            feature_names=feature_names,
            result=result,
            dataset=dataset,
            target_col=target_col,
            selector_instance=selector_instance,
            fsl="correlation_threshold_feature_selection",
            sc=False,
            sf=False,
        ))
        self._calculate_result(feature_names, result, dataset, target_col, selector_instance, "correlation_threshold_feature_selection", sc=False, sf=False)
