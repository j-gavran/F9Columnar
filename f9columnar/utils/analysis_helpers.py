import logging
import os

from f9columnar.utils.helpers import dump_yaml, load_yaml
from f9columnar.utils.rucio_db import RucioDB


class NtupleConfigGenerator:
    def __init__(self, data_path=None, df_id="hist"):
        if data_path is not None:
            self.data_path = data_path
        else:
            self.data_path = os.environ.get("DATA_PATH", None)

        self.rucio_db = RucioDB()(df_id)

    def generate_default_config(self, force=False):
        yaml_path = f"{self.data_path}/default_config.yaml"

        if os.path.exists(yaml_path):
            logging.info("default_config.yaml already exists")

            if not force:
                return None
            else:
                logging.warning("Making a new default_config.yaml")

        data = self.rucio_db[self.rucio_db["is_data"] == True]["dataset_name"].unique()
        mc = self.rucio_db[self.rucio_db["is_data"] == False]["dataset_name"].unique()

        yaml_dct = {"data": sorted(data.tolist()), "mc": sorted(mc.tolist())}

        dump_yaml(yaml_dct, yaml_path)

        return self

    def load_default_config(self):
        yaml_path = f"{self.data_path}/default_config.yaml"

        if not os.path.exists(yaml_path):
            logging.error("default_config.yaml does not exist")
            return None

        return load_yaml(yaml_path)

    def modify_config(self, new_config_name, data_func=None, mc_func=None):
        yaml_path = f"{self.data_path}/default_config.yaml"

        if not os.path.exists(yaml_path):
            logging.error("default_config.yaml does not exist")
            return None

        yaml_dct = load_yaml(yaml_path)
        new_yaml_dct = {"data": [], "mc": []}

        if data_func is not None:
            for field in yaml_dct["data"]:
                result = data_func(field)
                if result:
                    new_yaml_dct["data"].append(result)

        if mc_func is not None:
            for field in yaml_dct["mc"]:
                result = mc_func(field)
                if result:
                    new_yaml_dct["mc"].append(result)

        new_yaml_path = f"{self.data_path}/{new_config_name}.yaml"

        dump_yaml(new_yaml_dct, new_yaml_path)

        return self
