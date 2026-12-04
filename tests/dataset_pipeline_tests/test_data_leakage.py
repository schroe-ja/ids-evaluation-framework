import pickle
import unittest
import copy

import pandas as pd
import numpy as np

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from tensorflow.keras.datasets import mnist

from ids_eval.dataset_pipeline.data_manager import DataManager
from ids_eval.data.dataset import Dataset
from ids_eval.enumeration.internal_label import InternalLabel
from ids_eval.dto.run_config import RunConfig
from ids_eval.dataset_pipeline.dataset_constructor import DatasetConstructor
from ids_eval.dataset_pipeline.dataset_splitter import DatasetSplitter
from ids_eval.run_config_pipeline.config_manager import ConfigManager

class TestDataLeakage(unittest.TestCase):
    def setUp(self) -> None:
        self.seed = 42
        self.train_size = 200
        self.test_size = 50
        self.manipulation_factor = 100.0
        self.config = ConfigManager(Path("tests/config/data_leakage.yaml")).load()
        self.config.general.seed = self.seed
        self.config.general.name = "test_data_leakage"
    
    def _load_test_data(self) -> pd.DataFrame:

        (images_train, labels_train), (images_test, labels_test) = mnist.load_data()

        images = np.concatenate([images_train[:self.train_size], images_test[:self.test_size]])
        labels = np.concatenate([labels_train[:self.train_size], labels_test[:self.test_size]])

        images = images.reshape(len(images), -1).astype(np.float32)
        feature_names = [f"pixel_{i}" for i in range(images.shape[1])]

        df = pd.DataFrame(images, columns=feature_names)
        df[self.config.data_manager.split.target_column] = labels

        return df

    def _manipulate_test_data(self, dataset: pd.DataFrame) -> pd.DataFrame:

        splitter = DatasetSplitter(self.config)
        splits = splitter.split([dataset.copy(deep=True)])

        X_train, X_test, y_train, y_test = splits[0]

        manipulated = dataset.copy(deep=True)
        manipulated.loc[X_test.index, X_test.columns] *= (
            self.manipulation_factor
        )

        return manipulated
    
    def _calculate_result(self, original: pd.DataFrame, manipulated: pd.DataFrame) -> None:

        split = "_split"
        train = "train"
        test = "test"

        original_train = original.loc[original[split] == train]
        original_test = original.loc[original[split] == test]

        manipulated_train = manipulated.loc[manipulated[split] == train]
        manipulated_test = manipulated.loc[manipulated[split] == test]

        # Check both datasets contain training and testing data
        dataset_check = [
            original_train.empty,
            original_test.empty,
            manipulated_train.empty,
            manipulated_test.empty
        ]

        for i in dataset_check:
            self.assertFalse(i)

        # Check manipulating test data does not affect training data
        pd.testing.assert_frame_equal(original_train, manipulated_train)

        # Check that split membership remains unchanged
        pd.testing.assert_index_equal(original_test.index, manipulated_test.index)

        # Proof that training and testing data do not overlap
        self.assertTrue(original_train.index.intersection(original_test.index).empty)
        self.assertTrue(manipulated_train.index.intersection(manipulated_test.index).empty)

        # Ensure that the manipulation actually affects the test data
        self.assertFalse(original_test.equals(manipulated_test))
    
    def _run_pipeline(self, dataset: pd.DataFrame) -> pd.DataFrame:

        config = self.config.model_copy(deep=True)

        with TemporaryDirectory() as directory:

            config.general.processed_data_path = str(Path(directory) / "processed")
            config.general.report_path = str(Path(directory) / "reports")

            with patch.object(
                DatasetConstructor,
                "construct",
                return_value=[dataset.copy(deep=True)]
            ):
                DataManager(config).run()

            output_dir = ConfigManager.get_processed_data_directory(config)
            output_file = output_dir / "test_data_leakage.pkl"

            with output_file.open("rb") as f:
                results = pickle.load(f)

        self.assertEqual(len(results), 1)

        return results[0]
    
    def test_data_leakage(self) -> None:

        dataset = self._load_test_data()
        manipulated = self._manipulate_test_data(dataset)
        original_result = self._run_pipeline(dataset)
        manipulated_result = self._run_pipeline(manipulated)

        self._calculate_result(original_result, manipulated_result)