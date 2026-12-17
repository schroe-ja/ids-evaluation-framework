import gc
import logging
import os
import tempfile

import pandas as pd

from ids_eval.dataset_pipeline.dataset_time_window_labeler import TimeWindowLabeler
from ids_eval.dto.data_manager_config import DatasetConfig, SubfileConfig
from ids_eval.dto.run_config import RunConfig
from ids_eval.enumeration.internal_label import InternalLabel
from ids_eval.exception.no_data_loaded import NoDataLoaded

class DatasetConstructor:
    def __init__(self, config: RunConfig) -> None:
        self.config: RunConfig = config
        self.metadata = {"sources": [], "steps": []}
        self.logger = logging.getLogger(__name__)
        self.labeler: TimeWindowLabeler | None = None
        self.nfstream = None

    def _load_single_file(self, file_path: str, use_pyarrow: bool = False) -> pd.DataFrame:

        _, extension = os.path.splitext(file_path)

        if extension == ".csv":
            if use_pyarrow:
                try:
                    # PyArrow backend: faster loading and lower memory usage
                    df = pd.read_csv(file_path, engine="pyarrow", dtype_backend="pyarrow")
                    self.logger.debug(f"Loaded '{file_path}' using PyArrow backend")
                except Exception as e:
                    self.logger.warning(f"PyArrow loading failed ({e}), falling back to default pandas reader")
                    df = pd.read_csv(file_path, low_memory=False)
            else:
                df = pd.read_csv(file_path, low_memory=False)
        elif extension == ".parquet":
            df = pd.read_parquet(file_path)
        elif extension == ".pcap":
            df = self._load_pcap_file(file_path)

            if df.empty:
                self.logger.warning("No .pcap was selected.")

                return df
            if self.labeler:
                self.logger.info("Applying time-window labeling.")
                df = self.labeler.label(df)
        else:
            self.logger.warning(f"Unsupported file format: {extension}. Skipping file: {file_path}")

            return pd.DataFrame()

        df.columns = df.columns.str.strip()

        return df

    def _load_pcap_file(self, file_path: str) -> pd.DataFrame:

        """Ingest a PCAP into a per-flow DataFrame via nfstream."""
        #only load nfstream's C engine when a pcap is really read
        from nfstream import NFStreamer

        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        nfs = self.nfstream

        self.logger.info(f"Loading PCAP '{file_path}' ({file_size_mb:.1f} MB) via nfstream")

        streamer = NFStreamer(
            source=file_path,
            # --- FLOW LOGIC ---
            idle_timeout= nfs.idle_timeout,
            active_timeout= nfs.active_timeout,
            # --- FEATURE LOGIC ---
            statistical_analysis= nfs.statistical_analysis,
            splt_analysis= nfs.splt_analysis,
            n_dissections= nfs.n_dissections,
            # --- BYTE-DEFINITION ---
            accounting_mode= nfs.accounting_mode,
            # --- PERFORMANCE ---
            n_meters= nfs.n_meters,
            performance_report= nfs.performance_report,
            # --- TRAFFIC ---
            decode_tunnels= nfs.decode_tunnels,
            bpf_filter= nfs.bpf_filter,
            snapshot_length= nfs.snapshot_length,
            # --- SYSTEM ---
            system_visibility_mode= nfs.system_visibility_mode
        )
        df = streamer.to_pandas()

        self.logger.info(f"Extracted {len(df)} flows from '{file_path}'")

        return df


    def _apply_label_column(self, df: pd.DataFrame, subfile: SubfileConfig) -> pd.DataFrame:

        """Extracts labels from a CSV column and sets attack_category and target_label."""
        label_col = subfile.label_column

        if label_col not in df.columns:
            available_cols = df.columns.tolist()
            raise ValueError(f"Label column '{label_col}' not found in file. " f"Available columns: {available_cols}")

        df[label_col] = df[label_col].astype(str).str.strip()

        if subfile.label_mapping:
            df[InternalLabel.ATTACK_CATEGORY.value] = df[label_col].map(lambda x: subfile.label_mapping.get(x, x))
        else:
            df[InternalLabel.ATTACK_CATEGORY.value] = df[label_col]

        benign_set = set(subfile.benign_labels or [])
        df[InternalLabel.TARGET_LABEL.value] = df[label_col].apply(lambda x: 0 if x in benign_set else 1)

        label_counts = df[InternalLabel.ATTACK_CATEGORY.value].value_counts()
        self.logger.info(f"  > Label distribution: {label_counts.to_dict()}")

        return df

    def __load_df_and_set_target(self, file_path: str, subfile: SubfileConfig, use_pyarrow: bool = False) -> pd.DataFrame:

        df = self._load_single_file(file_path, use_pyarrow=use_pyarrow)
        if df.empty:
            return df

        if subfile.label_column:
            # Dynamic mode: read labels from CSV column
            df = self._apply_label_column(df, subfile)
            self.logger.info(
                f"  > Loaded '{file_path}' with labels from column '{subfile.label_column}' ({df.shape[0]} rows)"
            )
        else:
            # Static mode: use attack_type from config
            df[InternalLabel.ATTACK_CATEGORY.value] = subfile.attack_type
            if subfile.is_benign is not None:
                df[InternalLabel.TARGET_LABEL.value] = int(not subfile.is_benign)
            else:
                df[InternalLabel.TARGET_LABEL.value] = int(subfile.attack_type.lower() != "benign")
            self.logger.info(f"  > Loaded and labeled '{file_path}' as '{subfile.attack_type}' ({df.shape[0]} rows)")

        return df

    def construct(self) -> list[pd.DataFrame]:

        if not self.config.data_manager:
            self.logger.error("No datasets configured to load.")
            raise NoDataLoaded("No datasets configured to load.")

        config_datasets: list[DatasetConfig] = self.config.data_manager.dataset
        constructed_datasets = []

        for i, dataset in enumerate(config_datasets):
            self.logger.info(f"Constructing {dataset.name} dataset.")

            self.labeler = TimeWindowLabeler(dataset.windows) if dataset.windows else None
            self.nfstream = dataset.nfstream

            check_pcap = [subfile.subpath.endswith(".pcap") for subfile in dataset.constructor.subfiles]
            if not dataset.windows and any(check_pcap):
                self.logger.warning(
                    f"Dataset '{dataset.name}' has pcap subfiles but no time windows for labeling. All extracted flows will be (BENIGN) per default."
                )

            feature_mapping = dataset.constructor.feature_mapping

            with tempfile.TemporaryDirectory(prefix=f"dataset_{i}_") as intermediate_dir:

                part_number = 0

                for subfile in dataset.constructor.subfiles:
                    full_path = os.path.join(dataset.constructor.base_path, subfile.subpath)

                    if not os.path.exists(full_path):
                        self.logger.warning(f"Path '{full_path}' does not exist. Skipping.")
                        continue
                    
                    if os.path.isdir(full_path):
                        files_to_process = [
                            os.path.join(root, name)
                            for root, _, names in os.walk(full_path)
                            for name in sorted(names)
                            if name.lower().endswith((".csv", ".parquet", ".pcap"))
                        ]
                    else:
                        files_to_process = [full_path]

                    for file_path in files_to_process:
                        loaded_df = self.__load_df_and_set_target(file_path, subfile)

                        if loaded_df.empty:
                            del loaded_df
                            continue
                        
                        if feature_mapping:
                            loaded_df = loaded_df.reindex(
                                columns=list(feature_mapping.keys()) + InternalLabel.__values__()
                            )
                            loaded_df = loaded_df.rename(columns=feature_mapping)

                        part_path = os.path.join(intermediate_dir, f"part_{part_number:06d}.parquet")

                        loaded_df.to_parquet(part_path, index=False)

                        part_number += 1

                        del loaded_df
                        gc.collect()

                if part_number == 0:
                    raise NoDataLoaded(f"No data loaded for dataset: {dataset.name}")

                dataset_df = pd.read_parquet(intermediate_dir)

            self.logger.info(f"Dataset loaded. Total size with cleaning: {str(dataset_df.shape)}")
            self.metadata["steps"].append(
                {
                    "action": "Loaded Dataset:" + self.config.data_manager.dataset[i].name,
                    "output_shape": str(dataset_df.shape),
                }
            )

            constructed_datasets.append(dataset_df)

        self.logger.info(f"Total datasets loaded: {len(constructed_datasets)}")

        return constructed_datasets
