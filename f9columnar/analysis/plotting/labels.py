from dataclasses import dataclass

from f9columnar.analysis.plotting.colors import get_color


@dataclass(frozen=True)
class Label:
    key: str
    value: str
    latex_value: str | None = None
    color: str | None = None
    is_signal: bool = False

    @property
    def latex_name(self) -> str:
        if self.latex_value is not None:
            return self.latex_value
        else:
            return self.value


def get_label(key: str) -> Label:
    return switch_on_label(key)


_SEESAW_COLORS = {
    500: "#FFCBA4",
    600: "#FFB07F",
    700: "#FF965B",
    800: "#FF7B36",
    900: "#FF6112",
    1000: "#F04C00",
    1100: "#E03A0C",
    1200: "#D02818",
    1300: "#BD1F1F",
    1400: "#A91A1A",
    1500: "#951515",
    1600: "#821010",
    1700: "#6E0B0B",
    1800: "#5A0707",
    1900: "#470404",
    2000: "#330000",
}


def switch_on_label(key: str) -> Label:
    match key:
        case "signal_typeIIseesaw_fast_500":
            return Label(
                key,
                "Type-II Seesaw 500 GeV",
                r"$m_{H^{\pm\pm}}=500$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[500],
            )
        case "signal_typeIIseesaw_fast_600":
            return Label(
                key,
                "Type-II Seesaw 600 GeV",
                r"$m_{H^{\pm\pm}}=600$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[600],
            )
        case "signal_typeIIseesaw_fast_700":
            return Label(
                key,
                "Type-II Seesaw 700 GeV",
                r"$m_{H^{\pm\pm}}=700$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[700],
            )
        case "signal_typeIIseesaw_fast_800":
            return Label(
                key,
                "Type-II Seesaw 800 GeV",
                r"$m_{H^{\pm\pm}}=800$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[800],
            )
        case "signal_typeIIseesaw_fast_900":
            return Label(
                key,
                "Type-II Seesaw 900 GeV",
                r"$m_{H^{\pm\pm}}=900$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[900],
            )
        case "signal_typeIIseesaw_fast_1000":
            return Label(
                key,
                "Type-II Seesaw 1000 GeV",
                r"$m_{H^{\pm\pm}}=1000$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1000],
            )
        case "signal_typeIIseesaw_fast_1100":
            return Label(
                key,
                "Type-II Seesaw 1100 GeV",
                r"$m_{H^{\pm\pm}}=1100$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1100],
            )
        case "signal_typeIIseesaw_fast_1200":
            return Label(
                key,
                "Type-II Seesaw 1200 GeV",
                r"$m_{H^{\pm\pm}}=1200$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1200],
            )
        case "signal_typeIIseesaw_fast_1300":
            return Label(
                key,
                "Type-II Seesaw 1300 GeV",
                r"$m_{H^{\pm\pm}}=1300$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1300],
            )
        case "signal_typeIIseesaw_fast_1400":
            return Label(
                key,
                "Type-II Seesaw 1400 GeV",
                r"$m_{H^{\pm\pm}}=1400$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1400],
            )
        case "signal_typeIIseesaw_fast_1500":
            return Label(
                key,
                "Type-II Seesaw 1500 GeV",
                r"$m_{H^{\pm\pm}}=1500$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1500],
            )
        case "signal_typeIIseesaw_fast_1600":
            return Label(
                key,
                "Type-II Seesaw 1600 GeV",
                r"$m_{H^{\pm\pm}}=1600$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1600],
            )
        case "signal_typeIIseesaw_fast_1700":
            return Label(
                key,
                "Type-II Seesaw 1700 GeV",
                r"$m_{H^{\pm\pm}}=1700$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1700],
            )
        case "signal_typeIIseesaw_fast_1800":
            return Label(
                key,
                "Type-II Seesaw 1800 GeV",
                r"$m_{H^{\pm\pm}}=1800$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1800],
            )
        case "signal_typeIIseesaw_fast_1900":
            return Label(
                key,
                "Type-II Seesaw 1900 GeV",
                r"$m_{H^{\pm\pm}}=1900$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[1900],
            )
        case "signal_typeIIseesaw_fast_2000":
            return Label(
                key,
                "Type-II Seesaw 2000 GeV",
                r"$m_{H^{\pm\pm}}=2000$ GeV",
                is_signal=True,
                color=_SEESAW_COLORS[2000],
            )
        case "diboson_EW":
            return Label(
                key,
                "VVjj (EW)",
                r"$\mathrm{VVjj}\,\mathrm{(EW)}$",
                color="#2C7FB8",
            )
        case "diboson_QCD_ZZ":
            return Label(
                key,
                "ZZ->4l (QCD)",
                r"$\mathrm{ZZ}\rightarrow 4\ell\,\mathrm{(QCD)}$",
                color="#A1DAB4",
            )
        case "diboson_QCD_WZ":
            return Label(
                key,
                "WZ->3lv (QCD)",
                r"$\mathrm{WZ}\rightarrow 3\ell\nu\,\mathrm{(QCD)}$",
                color="#7FCDBB",
            )
        case "diboson_QCD_WW":
            return Label(
                key,
                "WW->2l2v (QCD)",
                r"$\mathrm{WW}\rightarrow 2\ell2\nu\,\mathrm{(QCD)}$",
                color="#41B6C4",
            )
        case "diboson_VVsemilep_2l":
            return Label(
                key,
                "VV semilep. (2l)",
                r"$\mathrm{VV}\,\mathrm{semilep.}\,(2\ell)$",
                color="#C7E9B4",
            )
        case "ttbar_enhanced":
            return Label(
                key,
                "ttbar",
                r"$\mathrm{t\bar{t}}$",
                color="#525252",
            )
        case "singletop_inclusive_DR_dyn":
            return Label(
                key,
                "Single Top Inclusive",
                "Single Top Inclusive",
                color="#BCBDDC",
            )
        case "VH_inclusive":
            return Label(
                key,
                "VH Inclusive",
                r"$\mathrm{VH}$ Inclusive",
                color=get_color("RedDarker").hex,
            )
        case "VH":
            return Label(
                key,
                "VH(->bb/cc)",
                r"$\mathrm{VH}(\rightarrow b\bar{b}/c\bar{c})$",
                color=get_color("MicroCvdPurple5").hex,
            )
        case "EWK":
            return Label(
                key,
                "V(V)+jets",
                r"$\mathrm{V(V)+jets}$",
                color=get_color("MicroCvdOrange1").hex,
            )
        case "othertop_nottX":
            return Label(
                key,
                "Other top",
                "Other top",
                color=get_color("MicroCvdOrange3").hex,
            )
        case "ttH_bb":
            return Label(
                key,
                "ttH(->bb)",
                r"$\mathrm{t\bar{t}H}(\rightarrow b\bar{b})$",
                color=get_color("MicroCvdPurple1").hex,
            )
        case "ttH_cc":
            return Label(
                key,
                "ttH(->cc)",
                r"$\mathrm{t\bar{t}H}(\rightarrow c\bar{c})$",
                color=get_color("MicroCvdPurple3").hex,
            )
        case "ttH_other":
            return Label(
                key,
                "ttH(->other)",
                r"$\mathrm{t\bar{t}H}(\rightarrow \mathrm{other})$",
                color=get_color("MicroCvdPurple4").hex,
            )
        case "ttW":
            return Label(
                key,
                "ttW",
                r"$\mathrm{t\bar{t}W}$",
                color=get_color("MicroCvdOrange5").hex,
            )
        case "ttZ_bb":
            return Label(
                key,
                "ttZ(->bb)",
                r"$\mathrm{t\bar{t}Z}(\rightarrow b\bar{b})$",
                color=get_color("MicroCvdBlue2").hex,
            )
        case "ttZ_cc":
            return Label(
                key,
                "ttZ(->cc)",
                r"$\mathrm{t\bar{t}Z}(\rightarrow c\bar{c})$",
                color=get_color("MicroCvdBlue4").hex,
            )
        case "ttZ_other":
            return Label(
                key,
                "ttZ(->other)",
                r"$\mathrm{t\bar{t}Z}(\rightarrow \mathrm{other})$",
                color=get_color("MicroCvdBlue5").hex,
            )
        case "ttbar_bb_HF1b1B":
            return Label(
                key,
                "tt+1b",
                r"$\mathrm{t\bar{t}} + 1b$",
                color=get_color("MicroCvdGreen2").hex,
            )
        case "ttbar_bb_HF2bNo1B":
            return Label(
                key,
                "tt+>=2b",
                r"$\mathrm{t\bar{t}} + \geq 2b$",
                color=get_color("MicroCvdGreen5").hex,
            )
        case "ttbar_enhanced_HF1c1C":
            return Label(
                key,
                "tt+1c",
                r"$\mathrm{t\bar{t}} + 1c$",
                color=get_color("MicroCvdTurquoise2").hex,
            )
        case "ttbar_enhanced_HF2cNo1C":
            return Label(
                key,
                "tt+>=2c",
                r"$\mathrm{t\bar{t}} + \geq 2c$",
                color=get_color("MicroCvdTurquoise5").hex,
            )
        case "ttbar_enhanced_HFlight":
            return Label(
                key,
                "tt+light",
                r"$\mathrm{t\bar{t}} + \mathrm{light}$",
                color=get_color("MicroCvdGray2").hex,
            )
        case "dijet_bb":
            return Label(
                key,
                "QCD multijet",
                "QCD multijet",
                color=get_color("MicroCvdGray3").hex,
            )
        case "ttbar_dilepton":
            return Label(
                key,
                "ttbar Dilepton",
                r"$\mathrm{t\bar{t}}$ Dilepton",
                color=get_color("AltDeepGreen").hex,
            )
        case "ttbar_inclusive":
            return Label(
                key,
                "ttbar Inclusive",
                r"$\mathrm{t\bar{t}}$ Inclusive",
                color=get_color("AltGreen").hex,
            )
        case "ttbar_inclusive_sliced":
            return Label(
                key,
                "ttbar Inclusive",
                r"$\mathrm{t\bar{t}}$ Inclusive",
                color=get_color("AltGreen").hex,
            )
        case "ttbar":
            return Label(
                key,
                "ttbar",
                r"$\mathrm{t\bar{t}}$",
                color=get_color("AltDeepGreen").hex,
            )
        case "singletop_inclusive":
            return Label(
                key,
                "Single Top Inclusive",
                "Single Top Inclusive",
                color=get_color("PurpleDarker").hex,
            )
        case "singletop_inclusive_DR":
            return Label(
                key,
                "Single Top Inclusive",
                "Single Top Inclusive",
                color=get_color("PurpleDarker").hex,
            )
        case "singletop_inclusive_DS":
            return Label(
                key,
                "Single Top Inclusive",
                "Single Top Inclusive",
                color=get_color("PurpleDarker").hex,
            )
        case "singletop_dilepton":
            return Label(
                key,
                "Single Top Dilepton",
                "Single Top Dilepton",
                color=get_color("PinkDarker").hex,
            )
        case "singletop_dilepton_DR":
            return Label(
                key,
                "Single Top Dilepton",
                "Single Top Dilepton",
                color=get_color("PinkDarker").hex,
            )
        case "singletop_dilepton_DS":
            return Label(
                key,
                "Single Top Dilepton",
                "Single Top Dilepton",
                color=get_color("PinkDarker").hex,
            )
        case "singletop":
            return Label(
                key,
                "Single Top",
                "Single Top",
                color=get_color("GreenDarker").hex,
            )
        case "othertop":
            return Label(
                key,
                "Other Top",
                "Other Top",
                color="#756BB1",
            )
        case "Zjets":
            return Label(
                key,
                "Drell-Yan",
                "Drell-Yan",
                color="#FEC44F",
            )
        case "Wjets":
            return Label(
                key,
                "W+jets",
                "W+jets",
                color=get_color("Orange").hex,
            )
        case "diboson":
            return Label(
                key,
                "Diboson",
                "Diboson",
                color=get_color("Blue").hex,
            )
        case "dijet":
            return Label(
                key,
                "QCD",
                "QCD",
                color=get_color("Purple").hex,
            )
        case "top":
            return Label(
                key,
                "Top",
                "Top",
                color=get_color("Red").hex,
            )
        case "background":
            return Label(
                key,
                "Background",
                "Background",
                color=get_color("Gray").hex,
            )
        case "fakes":
            return Label(
                key,
                "Fakes",
                "Fakes",
                color=get_color("Pink").hex,
            )
        case "data":
            return Label(key, "Data", "Data")
        case "signal":
            return Label(key, "Signal", "Signal", is_signal=True)
        case _:
            return Label(key, key)
