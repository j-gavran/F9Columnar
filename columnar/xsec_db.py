import logging

import pandas as pd


class XsecDB:
    def __init__(self, path, names=None, add_effective_xsec=True, add_br=True):
        self.path = path
        self.add_effective_xsec = add_effective_xsec
        self.add_br = add_br

        if names is None:
            self.names = [
                "dataset_number",
                "physics_short",
                "crossSection",
                "genFiltEff",
                "kFactor",
                "relUncertUP",
                "relUncertDOWN",
                "generator_name",
                "etag",
            ]
        else:
            self.names = names

        self.xsec_db = None

    def read_xsec(self):
        xsec_db = pd.read_csv(
            self.path,
            header=None,
            delimiter=r"\s+",
            names=self.names,
            engine="python",
        )

        self.xsec_db = xsec_db

        if self.add_br and "branchingratio" not in [name.lower() for name in self.names]:
            self.xsec_db["branchingRatio"] = 1.0

        if self.add_effective_xsec:
            self.calculate_effective_xsec()

        return self.xsec_db

    def calculate_effective_xsec(self):
        self.xsec_db["effectiveCrossSection"] = (
            self.xsec_db["crossSection"]
            * self.xsec_db["branchingRatio"]
            * self.xsec_db["genFiltEff"]
            * self.xsec_db["kFactor"]
        )

    def slim(self, dsids, overwrite=False, save=None):
        slim_xsec_db = self.xsec_db[self.xsec_db["dataset_number"].isin(dsids)]

        if overwrite:
            self.xsec_db = slim_xsec_db

        if save:
            logging.info(f"Saving slimmed xsec db to {save}.")
            slim_xsec_db.to_csv(save, sep=" ", index=False, header=False)

    def __call__(self):
        return self.read_xsec()
