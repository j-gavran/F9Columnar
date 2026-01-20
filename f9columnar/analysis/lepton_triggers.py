from f9columnar.analysis.triggers import Trigger, TriggerProcessor
from f9columnar.arrays import GroupArrays
from f9columnar.variations import vary


class DiElectronTrigger(TriggerProcessor):
    triggers: list[Trigger] = [
        # 2015
        Trigger(
            "HLT_2e12_lhloose_L12EM10VH",
            year=15,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        # 2016
        Trigger(
            "HLT_2e17_lhvloose_nod0",
            year=16,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        # 2017
        Trigger(
            "HLT_2e24_lhvloose_nod0",
            year=171,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_2e17_lhvloose_nod0_L12EM15VHI",
            year=171,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e17_lhvloose_nod0_L1EM15VHI",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_2e24_lhvloose_nod0",
            year=170,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_2e24_lhvloose_nod0",
            year=172,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_2e17_lhvloose_nod0_L12EM15VHI",
            year=172,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e17_lhvloose_nod0_L1EM15VHI",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        # 2018
        Trigger(
            "HLT_2e24_lhvloose_nod0",
            year=18,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_2e17_lhvloose_nod0_L12EM15VHI",
            year=18,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e17_lhvloose_nod0_L1EM15VHI",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
    ]

    def __init__(
        self,
        name: str = "diElectronTrigger",
        el_id: str | None = None,
        el_iso: str | None = None,
        use_sf: bool = True,
        trigger_match: bool = True,
        prescale: bool = False,
        disable_variations: bool = False,
    ) -> None:
        super().__init__(name, use_sf, trigger_match, prescale, disable_variations)
        self.set_working_points(el_id=el_id, el_iso=el_iso)
        self.set_trigger_branches()

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        arrays = self.run_triggers(arrays)
        return {"arrays": arrays}


class DiMuonTrigger(TriggerProcessor):
    triggers: list[Trigger] = [
        # 2015
        Trigger(
            "HLT_mu18_mu8noL1",
            year=15,
            leg1_eff="HLT_mu18",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu10",
            year=15,
            leg1_eff="HLT_mu10",
        ),
        # 2016
        Trigger(
            "HLT_mu22_mu8noL1",
            year=16,
            leg1_eff="HLT_mu22",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu14",
            year=16,
            leg1_eff="HLT_mu14",
        ),
        # 2017
        Trigger(
            "HLT_mu22_mu8noL1",
            year=17,
            leg1_eff="HLT_mu22",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu14",
            year=17,
            leg1_eff="HLT_mu14",
        ),
        # 2018
        Trigger(
            "HLT_mu22_mu8noL1",
            year=18,
            leg1_eff="HLT_mu22",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu14",
            year=18,
            leg1_eff="HLT_mu14",
        ),
    ]

    def __init__(
        self,
        name: str = "diMuonTrigger",
        mu_reco: str | None = None,
        use_sf: bool = True,
        trigger_match: bool = True,
        prescale: bool = False,
        disable_variations: bool = False,
    ) -> None:
        super().__init__(name, use_sf, trigger_match, prescale, disable_variations)
        self.set_working_points(mu_reco=mu_reco)
        self.set_trigger_branches()

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        arrays = self.run_triggers(arrays)
        return {"arrays": arrays}


class ElectronMuonTrigger(TriggerProcessor):
    triggers: list[Trigger] = [
        # 2015
        Trigger(
            "HLT_e17_lhloose_mu14",
            year=15,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
        # 2016
        Trigger(
            "HLT_e17_lhloose_nod0_mu14",
            year=16,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
        # 2017
        Trigger(
            "HLT_e17_lhloose_nod0_mu14",
            year=17,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
        # 2018
        Trigger(
            "HLT_e17_lhloose_nod0_mu14",
            year=18,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
    ]

    def __init__(
        self,
        name: str = "electronMuonTrigger",
        el_id: str | None = None,
        el_iso: str | None = None,
        mu_reco: str | None = None,
        use_sf: bool = True,
        trigger_match: bool = True,
        prescale: bool = False,
        disable_variations: bool = False,
    ) -> None:
        super().__init__(name, use_sf, trigger_match, prescale, disable_variations)
        self.set_working_points(el_id=el_id, el_iso=el_iso, mu_reco=mu_reco)
        self.set_trigger_branches()

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        arrays = self.run_triggers(arrays)
        return {"arrays": arrays}


class DiLeptonTrigger(TriggerProcessor):
    triggers: list[Trigger] = [
        # 2015
        Trigger(
            "HLT_2e12_lhloose_L12EM10VH",
            year=15,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_mu18_mu8noL1",
            year=15,
            leg1_eff="HLT_mu18",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu10",
            year=15,
            leg1_eff="HLT_mu10",
        ),
        Trigger(
            "HLT_e17_lhloose_mu14",
            year=15,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
        # 2016
        Trigger(
            "HLT_2e17_lhvloose_nod0",
            year=16,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_mu22_mu8noL1",
            year=16,
            leg1_eff="HLT_mu22",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu14",
            year=16,
            leg1_eff="HLT_mu14",
        ),
        Trigger(
            "HLT_e17_lhloose_nod0_mu14",
            year=16,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
        # 2017 - beofre prescale
        Trigger(
            "HLT_2e24_lhvloose_nod0",
            year=171,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_2e17_lhvloose_nod0_L12EM15VHI",
            year=171,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e17_lhvloose_nod0_L1EM15VHI",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_mu22_mu8noL1",
            year=171,
            leg1_eff="HLT_mu22",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu14",
            year=171,
            leg1_eff="HLT_mu14",
        ),
        Trigger(
            "HLT_e17_lhloose_nod0_mu14",
            year=171,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
        # 2017 - during prescale
        Trigger(
            "HLT_2e24_lhvloose_nod0",
            year=170,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_mu22_mu8noL1",
            year=170,
            leg1_eff="HLT_mu22",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu14",
            year=170,
            leg1_eff="HLT_mu14",
        ),
        Trigger(
            "HLT_e17_lhloose_nod0_mu14",
            year=170,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
        # 2017 - after prescale
        Trigger(
            "HLT_2e24_lhvloose_nod0",
            year=172,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_2e17_lhvloose_nod0_L12EM15VHI",
            year=172,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e17_lhvloose_nod0_L1EM15VHI",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_mu22_mu8noL1",
            year=172,
            leg1_eff="HLT_mu22",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu14",
            year=172,
            leg1_eff="HLT_mu14",
        ),
        Trigger(
            "HLT_e17_lhloose_nod0_mu14",
            year=172,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
        # 2018
        Trigger(
            "HLT_2e24_lhvloose_nod0",
            year=18,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e24_lhvloose_nod0_L1EM20VH",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_2e17_lhvloose_nod0_L12EM15VHI",
            year=18,
            leg1_eff="DI_E_2015_e12_lhloose_L1EM10VH_2016_e17_lhvloose_nod0_2017_2018_e17_lhvloose_nod0_L1EM15VHI",
            leg1_use_eff_sf=True,
            leg2_use_eff_sf=True,
        ),
        Trigger(
            "HLT_mu22_mu8noL1",
            year=18,
            leg1_eff="HLT_mu22",
            leg2_eff="HLT_mu8noL1",
        ),
        Trigger(
            "HLT_2mu14",
            year=18,
            leg1_eff="HLT_mu14",
        ),
        Trigger(
            "HLT_e17_lhloose_nod0_mu14",
            year=18,
            leg1_eff="MULTI_L_2015_e17_lhloose_2016_2018_e17_lhloose_nod0",
            leg2_eff="HLT_mu14",
            leg1_use_eff_sf=True,
        ),
    ]

    def __init__(
        self,
        name: str = "diLeptonTrigger",
        el_id: str | None = None,
        el_iso: str | None = None,
        mu_reco: str | None = None,
        use_sf: bool = True,
        trigger_match: bool = True,
        prescale: bool = False,
        disable_variations: bool = False,
    ) -> None:
        super().__init__(name, use_sf, trigger_match, prescale, disable_variations)
        self.set_working_points(el_id=el_id, el_iso=el_iso, mu_reco=mu_reco)
        self.set_trigger_branches()

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        arrays = self.run_triggers(arrays)
        return {"arrays": arrays}


class FakesSingleElectronTrigger(TriggerProcessor):
    triggers = [
        # 2015
        Trigger("HLT_e5_lhvloose", year=15, pt_low="ptBaselineLow", pt_high="pt10", prescale=True),
        Trigger("HLT_e10_lhvloose_L1EM7", year=15, pt_low="pt10", pt_high="pt12", prescale=True),
        Trigger("HLT_e12_lhvloose_L1EM10VH", year=15, pt_low="pt12", pt_high="pt15", prescale=True),
        Trigger("HLT_e15_lhvloose_L1EM13VH", year=15, pt_low="pt15", pt_high="pt17", prescale=True),
        Trigger("HLT_e17_lhvloose", year=15, pt_low="pt17", pt_high="pt20", prescale=True),
        Trigger("HLT_e20_lhvloose", year=15, pt_low="pt20", pt_high="pt26", prescale=True),
        Trigger("HLT_e26_lhvloose_nod0_L1EM20VH", year=15, pt_low="pt26", pt_high="pt60", prescale=True),
        Trigger("HLT_e60_lhvloose_nod0", year=15, pt_low="pt60", pt_high="ptUnprescaledEl", prescale=True),
        Trigger("HLT_e200_etcut", year=15, pt_low="ptUnprescaledEl", pt_high="ptMax", prescale=True),
        # 2016
        Trigger("HLT_e5_lhvloose_nod0", year=16, pt_low="ptBaselineLow", pt_high="pt12", prescale=True),
        Trigger("HLT_e12_lhvloose_nod0_L1EM10VH", year=16, pt_low="pt12", pt_high="pt17", prescale=True),
        Trigger("HLT_e17_lhvloose_nod0", year=16, pt_low="pt17", pt_high="pt20", prescale=True),
        Trigger("HLT_e20_lhvloose_nod0", year=16, pt_low="pt20", pt_high="pt24", prescale=True),
        Trigger("HLT_e24_lhvloose_nod0_L1EM18VH", year=16, pt_low="pt24", pt_high="pt26", prescale=True),
        Trigger("HLT_e26_lhvloose_nod0_L1EM20VH", year=16, pt_low="pt26", pt_high="pt60", prescale=True),
        Trigger("HLT_e60_lhvloose_nod0", year=16, pt_low="pt60", pt_high="pt120", prescale=True),
        Trigger("HLT_e120_lhvloose_nod0", year=16, pt_low="pt120", pt_high="ptUnprescaledEl", prescale=True),
        Trigger("HLT_e300_etcut", year=16, pt_low="ptUnprescaledEl", pt_high="ptMax", prescale=True),
        # 2017
        Trigger("HLT_e5_lhvloose_nod0", year=17, pt_low="ptBaselineLow", pt_high="pt12", prescale=True),
        Trigger("HLT_e12_lhvloose_nod0_L1EM10VH", year=17, pt_low="pt12", pt_high="pt17", prescale=True),
        Trigger("HLT_e17_lhvloose_nod0", year=17, pt_low="pt17", pt_high="pt20", prescale=True),
        Trigger("HLT_e20_lhvloose_nod0", year=17, pt_low="pt20", pt_high="pt28", prescale=True),
        Trigger("HLT_e28_lhvloose_nod0_L1EM20VH", year=17, pt_low="pt28", pt_high="pt60", prescale=True),
        Trigger("HLT_e60_lhvloose_nod0", year=17, pt_low="pt60", pt_high="pt140", prescale=True),
        Trigger("HLT_e140_lhvloose_nod0", year=17, pt_low="pt140", pt_high="pt160", prescale=True),
        Trigger("HLT_e160_lhvloose_nod0", year=17, pt_low="pt160", pt_high="ptUnprescaledEl", prescale=True),
        Trigger("HLT_e300_etcut", year=17, pt_low="ptUnprescaledEl", pt_high="ptMax", prescale=True),
        # 2018
        Trigger("HLT_e5_lhvloose_nod0", year=18, pt_low="ptBaselineLow", pt_high="pt10", prescale=True),
        Trigger("HLT_e10_lhvloose_nod0_L1EM7", year=18, pt_low="pt10", pt_high="pt12", prescale=True),
        Trigger("HLT_e12_lhvloose_nod0_L1EM10VH", year=18, pt_low="pt12", pt_high="pt15", prescale=True),
        Trigger("HLT_e15_lhvloose_nod0_L1EM7", year=18, pt_low="pt15", pt_high="pt17", prescale=True),
        Trigger("HLT_e17_lhvloose_nod0", year=18, pt_low="pt17", pt_high="pt20", prescale=True),
        Trigger("HLT_e20_lhvloose_nod0", year=18, pt_low="pt20", pt_high="pt28", prescale=True),
        Trigger("HLT_e28_lhvloose_nod0_L1EM22VH", year=18, pt_low="pt28", pt_high="pt60", prescale=True),
        Trigger("HLT_e60_lhvloose_nod0", year=18, pt_low="pt60", pt_high="pt70", prescale=True),
        Trigger("HLT_e70_lhvloose_nod0", year=18, pt_low="pt70", pt_high="pt80", prescale=True),
        Trigger("HLT_e80_lhvloose_nod0", year=18, pt_low="pt80", pt_high="pt100", prescale=True),
        Trigger("HLT_e100_lhvloose_nod0", year=18, pt_low="pt100", pt_high="pt120", prescale=True),
        Trigger("HLT_e120_lhvloose_nod0", year=18, pt_low="pt120", pt_high="pt140", prescale=True),
        Trigger("HLT_e140_lhvloose_nod0", year=18, pt_low="pt140", pt_high="pt160", prescale=True),
        Trigger("HLT_e160_lhvloose_nod0", year=18, pt_low="pt160", pt_high="ptUnprescaledEl", prescale=True),
        Trigger("HLT_e300_etcut", year=18, pt_low="ptUnprescaledEl", pt_high="ptMax", prescale=True),
    ]

    def __init__(
        self,
        name: str = "fakesSingleElectronTrigger",
        el_id: str | None = None,
        el_iso: str | None = None,
        use_sf: bool = True,
        trigger_match: bool = True,
        prescale: bool = True,
        disable_variations: bool = False,
    ) -> None:
        super().__init__(name, use_sf, trigger_match, prescale, disable_variations)
        self.set_working_points(el_id=el_id, el_iso=el_iso)
        self.set_trigger_branches()

    @vary("arrays")
    def run(self, arrays: GroupArrays) -> dict[str, GroupArrays]:
        arrays = self.run_triggers(arrays)
        return {"arrays": arrays}
