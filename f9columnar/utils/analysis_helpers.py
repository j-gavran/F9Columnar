import logging
import os

import pandas as pd

from f9columnar.utils.rucio_db import RucioDB


class NtupleConfigGenerator:
    def __init__(self, data_path=None, df_id="hist"):
        if data_path is not None:
            self.data_path = data_path
        else:
            self.data_path = os.environ.get("DATA_PATH", None)

        self.rucio_db = RucioDB()(df_id)

    def generate_default_config(self, force=False):
        csv_path = f"{self.data_path}/default_config.csv"

        if os.path.exists(csv_path):
            logging.info("default_config.csv already exists")

            if not force:
                return None
            else:
                logging.warning("Making a new default_config.csv")

        config_selection = self.rucio_db[["dataset_name", "is_data", "version"]].drop_duplicates()
        config_selection.reset_index(drop=True, inplace=True)
        config_selection.sort_values(by=["dataset_name", "is_data", "version"], inplace=True)

        config_selection.to_csv(csv_path, index=False)

        return self

    def load_default_config(self):
        csv_path = f"{self.data_path}/default_config.csv"

        if not os.path.exists(csv_path):
            logging.error("default_config.yaml does not exist")
            return None

        return pd.read_csv(csv_path)

    def modify_config(self, new_config_name, data_name_func=None, mc_name_func=None, latest_version=True):
        csv_path = f"{self.data_path}/default_config.csv"

        if not os.path.exists(csv_path):
            logging.error("default_config.csv does not exist")
            return None

        config_selection = pd.read_csv(csv_path)

        config_data_selection = config_selection[config_selection["is_data"] == True]
        config_mc_selection = config_selection[config_selection["is_data"] == False]

        if data_name_func is not None:
            config_data_selection = config_data_selection[config_data_selection["dataset_name"].apply(data_name_func)]

        if mc_name_func is not None:
            config_mc_selection = config_mc_selection[config_mc_selection["dataset_name"].apply(mc_name_func)]

        config_selection = pd.concat([config_data_selection, config_mc_selection])

        if latest_version:
            config_selection["version"] = pd.Categorical(config_selection["version"], ordered=True)
            config_selection = config_selection.sort_values(by=["dataset_name", "version"], ascending=[True, False])
            config_selection = config_selection.drop_duplicates(subset="dataset_name", keep="first")

        config_selection.to_csv(f"{self.data_path}/{new_config_name}.csv", index=False)

        return self
