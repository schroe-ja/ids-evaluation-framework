import logging
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from ids_eval.dto.run_config import RunConfig
from ids_eval.data.dataset import Dataset
from ids_eval.enumeration.internal_label import InternalLabel
from ids_eval.enumeration.preprocess_method import PreprocessMethod


class DatasetPreprocessor:
    """Handles all preprocessing of datasets, including scaling, encoding, and imputation."""

    def __init__(self, config: RunConfig):
        self.config: RunConfig = config
        self.metadata = {"steps": []}
        self.scalers = {}
        self.encoders = {}
        self.logger = logging.getLogger(__name__)
    
    def _load_dataset(self, dataset: pd.DataFrame) -> Dataset:

        target_col = self.config.data_manager.split.target_column

        train_df = dataset.loc[dataset["_split"] == "train"]
        test_df = dataset.loc[dataset["_split"] == "test"]

        return Dataset(
            X_train=train_df.drop(columns=[target_col, "_split"]),
            X_test=test_df.drop(columns=[target_col, "_split"]),
            y_train=train_df[target_col],
            y_test=test_df[target_col]
        )
    
    @staticmethod
    def _to_dataframe(data: Dataset) -> pd.DataFrame:

        train = pd.concat([data.X_train, data.y_train], axis=1)
        test = pd.concat([data.X_test, data.y_test], axis=1)

        train["_split"] = "train"
        test["_split"] = "test"

        processed_df = pd.concat([train, test], axis=0).sort_index()
    
        return processed_df

    def preprocess(self, datasets: list[pd.DataFrame]) -> list[pd.DataFrame]:

        preprocessed_datasets = []

        for i, dataset in enumerate(datasets):
            self.logger.info(f"Preprocessing dataset {i}...")

            processed_df = dataset.copy()

            preprocess_configs = self.config.data_manager.dataset[i].preprocess
            if not preprocess_configs:
                preprocessed_datasets.append(processed_df)
                continue

            for config in preprocess_configs:
                data = self._load_dataset(processed_df)
                method = config.method

                self.logger.debug(f"Applying preprocessing method: {method.value}")

                # Determine columns to apply the transformation on
                if config.auto_columns:
                    if method in [
                        PreprocessMethod.MIN_MAX,
                        PreprocessMethod.STANDARD,
                        PreprocessMethod.IMPUTE_MEAN,
                        PreprocessMethod.IMPUTE_MEDIAN,
                    ]:
                        cols = data.X_train.select_dtypes(include=["number"]).columns.tolist()
                    elif method in [PreprocessMethod.LABEL, PreprocessMethod.ONE_HOT]:
                        cols = data.X_train.select_dtypes(include=["object", "category", "string"]).columns.tolist()
                    elif method == PreprocessMethod.IMPUTE_MOST_FREQUENT:
                        cols = data.X_train.columns.tolist()
                    else:
                        cols = config.columns or []  # Fallback to specified columns
                else:
                    cols = config.columns or []

                # never preprocess "target_label" or "attack_category" remove from cols
                if method != PreprocessMethod.REMOVE_CLASS:
                    cols = [col for col in cols if col not in InternalLabel.__values__()]

                match method:
                    case PreprocessMethod.REMOVE_DUPLICATE_ROWS:
                        processed_df = self._remove_duplicate_rows(data)
                    case PreprocessMethod.REMOVE_NAN_ROWS:
                        data.X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
                        data.X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

                        train_mask = data.X_train.notna().all(axis=1)
                        test_mask = data.X_test.notna().all(axis=1)

                        data.X_train = data.X_train.loc[train_mask]
                        data.y_train = data.y_train.loc[train_mask]

                        data.X_test = data.X_test.loc[test_mask]
                        data.y_test = data.y_test.loc[test_mask]

                        processed_df = self._to_dataframe(data)
                    case PreprocessMethod.REMOVE_SINGLE_VALUE_COLUMNS:
                        processed_df = self._remove_single_value_columns(data, cols)
                    case PreprocessMethod.REMOVE_CLASS:
                        processed_df = self._remove_class(data, cols)
                    case PreprocessMethod.REMOVE_ROWS:
                        processed_df = self._remove_rows(data, cols)
                    case PreprocessMethod.MIN_MAX:
                        processed_df = self._scale_min_max(data, cols)
                    case PreprocessMethod.STANDARD:
                        processed_df = self._scale_standard(data, cols)
                    case PreprocessMethod.LABEL:
                        processed_df = self._encode_label(data, cols)
                    case PreprocessMethod.ONE_HOT:
                        processed_df = self._encode_one_hot(data, cols)
                    case PreprocessMethod.IMPUTE_MEAN:
                        processed_df = self._impute(data, cols, strategy="mean")
                    case PreprocessMethod.IMPUTE_MEDIAN:
                        processed_df = self._impute(data, cols, strategy="median")
                    case PreprocessMethod.IMPUTE_MOST_FREQUENT:
                        processed_df = self._impute(data, cols, strategy="most_frequent")
                    case PreprocessMethod.CAST_NUMERIC:
                        processed_df = self._cast_numeric(data, cols)
                    case PreprocessMethod.NONE:
                        self.logger.info("Preprocessing method 'none' specified; no action taken.")
                    case _:
                        self.logger.error(f"Unsupported normalization method: {method}")
                        raise ValueError(f"Unsupported normalization method {method}")

            preprocessed_datasets.append(processed_df)

        self.logger.info("All datasets have been preprocessed.")

        return preprocessed_datasets

    def _remove_class(self, df: Dataset, classes: list[str]) -> pd.DataFrame:

        if not classes:
            self.logger.warning("Class removal skipped: no classes specified.")
            return self._to_dataframe(df)

        # Remove rows where attack_category is in the list of classes to remove
        train_mask = ~df.y_train.isin(classes)
        test_mask = ~df.y_test.isin(classes)

        df.X_train = df.X_train.loc[train_mask]
        df.y_train = df.y_train.loc[train_mask]

        df.X_test = df.X_test.loc[test_mask]
        df.y_test = df.y_test.loc[test_mask]

        removed_train = int((~train_mask).sum())
        removed_test = int((~test_mask).sum())
        removed_count = removed_train + removed_test

        if removed_count > 0:
            self.logger.info(f"Removed {removed_count} rows with classes: {classes}")
        else:
            self.logger.info(f"No rows found with classes: {classes}")

        self.metadata["steps"].append({
            "action": "remove_class", 
            "classes": classes, 
            "removed_rows": removed_count,
            "removed_train": removed_train,
            "removed_test": removed_test
        })

        return self._to_dataframe(df)

    def _remove_duplicate_rows(self, df: Dataset) -> pd.DataFrame:

        train_mask = ~df.X_train.duplicated(keep="first")
        test_mask = ~df.X_test.duplicated(keep="first")

        df.X_train = df.X_train.loc[train_mask]
        df.y_train = df.y_train.loc[train_mask]

        df.X_test = df.X_test.loc[test_mask]
        df.y_test = df.y_test.loc[test_mask]

        dedup_train = int((~train_mask).sum())
        dedup_test = int((~test_mask).sum())

        dedup_count = dedup_train + dedup_test
        if dedup_count:
            self.logger.info(f"Removed {dedup_count} duplicated rows.")
        
        self.metadata["steps"].append({
            "action": "remove_duplicate_rows", 
            "count": dedup_count,
            "dedup_train": dedup_train,
            "dedup_test": dedup_test
        })

        return self._to_dataframe(df)

    def _remove_single_value_columns(self, df: Dataset, cols) -> pd.DataFrame:

        single_val_cols = [col for col in cols if df.X_train[col].nunique() <= 1]
        if single_val_cols:
            df.X_train.drop(columns=single_val_cols, inplace=True)
            df.X_test.drop(columns=single_val_cols, inplace=True)
            
            assert df.X_train.columns.equals(df.X_test.columns)

            self.logger.info(f"Removing {len(single_val_cols)} single-value columns: {single_val_cols}.")

        self.metadata["steps"].append({"action": "remove_single_value_columns", "columns": single_val_cols})
        return self._to_dataframe(df)

    def _remove_rows(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Row removal skipped: no columns specified.")
            return self._to_dataframe(df)

        df.X_train = df.X_train.drop(columns=columns)
        df.X_test = df.X_test.drop(columns=columns)

        self.logger.info(f"Removed {len(columns)} columns.")
        self.metadata["steps"].append({"action": "remove_rows", "columns": columns})

        return self._to_dataframe(df)

    def _scale_min_max(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Min-Max scaling skipped: no columns specified.")
            return self._to_dataframe(df)

        scaler = MinMaxScaler()
        df.X_train[columns] = scaler.fit_transform(df.X_train[columns])
        df.X_test[columns] = scaler.transform(df.X_test[columns])

        self.logger.info(f"Normalized {len(columns)} columns using Min-Max Scaling.")
        self.scalers["min_max"] = scaler
        self.metadata["steps"].append({"action": "min_max_scaling", "columns": columns})

        return self._to_dataframe(df)

    def _encode_label(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Label encoding skipped: no columns specified.")
            return self._to_dataframe(df)

        for col in columns:
            le = LabelEncoder()
            df.X_train[col] = df.X_train[col].astype("string").fillna("MISSING")
            df.X_test[col] = df.X_test[col].astype("string").fillna("MISSING")
            self.encoders[col] = le

            le.fit(df.X_train[col])
            unknown_values = set(df.X_test[col].unique()) - set(le.classes_)

            if unknown_values:
                self.logger.warning(f"Column '{col}' contains {len(unknown_values)} unseen categories.")

            df.X_train[col] = le.transform(df.X_train[col])

            mapping = dict(zip(le.classes_, range(len(le.classes_))))

            df.X_test[col] = df.X_test[col].map(mapping).fillna(-1).astype(int)
            

        self.logger.info(f"Encoded {len(columns)} columns using label encoding.")
        self.metadata["steps"].append({"action": "encode", "columns": columns, "type": "label_encoding"})

        return self._to_dataframe(df)

    def _encode_one_hot(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("One-hot encoding skipped: no columns specified.")
            return self._to_dataframe(df)

        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

        one_hot_train = encoder.fit_transform(df.X_train[columns])
        one_hot_test = encoder.transform(df.X_test[columns])

        self.encoders["one_hot"] = encoder

        feature_names = encoder.get_feature_names_out(columns)
        one_hot_train_df = pd.DataFrame(one_hot_train, columns=feature_names, index=df.X_train.index)
        one_hot_test_df = pd.DataFrame(one_hot_test, columns=feature_names, index=df.X_test.index)

        df.X_train = pd.concat([df.X_train.drop(columns=columns), one_hot_train_df], axis=1)
        df.X_test = pd.concat([df.X_test.drop(columns=columns), one_hot_test_df], axis=1)

        self.logger.info(f"One-hot encoded {len(columns)} columns.")
        self.metadata["steps"].append({"action": "encode", "columns": columns, "type": "one_hot_encoding"})

        return self._to_dataframe(df)

    def _scale_standard(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Standard scaling skipped: no columns specified.")
            return self._to_dataframe(df)

        scaler = StandardScaler()
        scaler.fit(df.X_train[columns])

        df.X_train[columns] = scaler.transform(df.X_train[columns])
        df.X_test[columns] = scaler.transform(df.X_test[columns])

        self.logger.info(f"Standard scaled {len(columns)} columns.")
        self.scalers["standard"] = scaler
        self.metadata["steps"].append({"action": "standard_scaling", "columns": columns})

        return self._to_dataframe(df)

    def _impute(
        self, df: Dataset, columns: list[str], strategy: Literal["mean", "median", "most_frequent"]
    ) -> pd.DataFrame:

        if not columns:
            self.logger.warning(f"Imputation with strategy '{strategy}' skipped: no columns specified.")
            return self._to_dataframe(df)

        imputer = SimpleImputer(strategy=strategy, keep_empty_features=True)
        imputer.fit(df.X_train[columns])

        df.X_train[columns] = imputer.transform(df.X_train[columns])
        df.X_test[columns] = imputer.transform(df.X_test[columns])

        self.logger.info(f"Imputed {len(columns)} columns using strategy '{strategy}'.")
        self.metadata["steps"].append({"action": "impute", "columns": columns, "strategy": strategy})
        return self._to_dataframe(df)

    def _cast_numeric(self, df: Dataset, columns: list[str]) -> pd.DataFrame:

        if not columns:
            self.logger.warning("Cast to numeric skipped: no columns specified.")
            return self._to_dataframe(df)

        for col in columns:
            if col in df.X_train.columns:
                df.X_train[col] = pd.to_numeric(df.X_train[col], errors="coerce")
                df.X_test[col] = pd.to_numeric(df.X_test[col], errors="coerce")
            else:
                self.logger.warning(f"Column '{col}' not found for casting to numeric.")

        self.logger.info(f"Cast {len(columns)} columns to numeric (coerce errors).")
        self.metadata["steps"].append({"action": "cast_numeric", "columns": columns})

        return self._to_dataframe(df)
