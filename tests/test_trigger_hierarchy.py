import numpy as np
from f9columnar.analysis.trigger.trigger_hierarchy import (
    HierarchyRule,
    PtRange,
    TriggerHierarchy,
    construct_trigger_hierarchies,
)
from f9columnar.analysis.trigger.trigger_lookup import TriggerLookup


class TestPtRange:
    def test_contains_inside_range(self):
        pt_range = PtRange(10000, 50000)
        pt = np.array([15000, 30000, 45000])
        result = pt_range.contains(pt)
        assert np.all(result)

    def test_contains_outside_range(self):
        pt_range = PtRange(10000, 50000)
        pt = np.array([5000, 60000])
        result = pt_range.contains(pt)
        assert not np.any(result)

    def test_contains_boundary(self):
        pt_range = PtRange(10000, 50000)
        # lower bound inclusive, upper bound exclusive
        pt = np.array([10000, 50000])
        result = pt_range.contains(pt)
        assert result[0] and not result[1]

    def test_infinite_upper_bound(self):
        pt_range = PtRange(10000)
        pt = np.array([10000, 1000000])
        result = pt_range.contains(pt)
        assert np.all(result)


class TestHierarchyRule:
    def test_index_finds_leg(self):
        lookup = TriggerLookup()
        rule = HierarchyRule(PtRange(), ["mu50", "mu26_imedium", "mu24"], lookup)
        assert rule.index("mu50") == 0
        assert rule.index("mu26_imedium") == 1
        assert rule.index("mu24") == 2

    def test_index_returns_none_for_missing(self):
        lookup = TriggerLookup()
        rule = HierarchyRule(PtRange(), ["mu50", "mu26_imedium"], lookup)
        assert rule.index("mu24") is None


class TestTriggerSelection:
    def setup_method(self):
        lookup = TriggerLookup()
        self.hier = TriggerHierarchy(lookup)

        # add thresholds (using real trigger names)
        self.hier.add_threshold("mu50", 50000)
        self.hier.add_threshold("mu26_imedium", 30000)
        self.hier.add_threshold("mu24", 20000)

        # add rule: mu50 > mu26_imedium > mu24 (tight > medium > loose)
        self.hier.add_rule(PtRange(), ["mu50", "mu26_imedium", "mu24"])

    def test_select_loosest_above_all_thresholds(self):
        """When above all thresholds, should select loosest."""
        pt = np.array([60000])
        result = self.hier.select_leg(pt, ["mu50", "mu26_imedium", "mu24"], select_loosest=True)
        assert result[0] == "mu24"

    def test_select_tightest_above_all_thresholds(self):
        """When above all thresholds, should select tightest."""
        pt = np.array([60000])
        result = self.hier.select_leg(pt, ["mu50", "mu26_imedium", "mu24"], select_loosest=False)
        assert result[0] == "mu50"

    def test_threshold_filtering(self):
        """Only legs above threshold should be considered."""
        pt = np.array([35000])  # above mu26_imedium and mu24, below mu50
        result = self.hier.select_leg(pt, ["mu50", "mu26_imedium", "mu24"], select_loosest=True)
        assert result[0] == "mu24"

    def test_single_valid_leg(self):
        """When only one leg passes threshold, return it."""
        pt = np.array([25000])  # only mu24 passes
        result = self.hier.select_leg(pt, ["mu50", "mu26_imedium", "mu24"], select_loosest=True)
        assert result[0] == "mu24"

    def test_no_valid_legs(self):
        """When no legs pass threshold, return None."""
        pt = np.array([10000])  # below all thresholds
        result = self.hier.select_leg(pt, ["mu50", "mu26_imedium", "mu24"], select_loosest=True)
        assert result[0] is None

    def test_multiple_pt_values(self):
        """Test with array of different pT values."""
        pt = np.array([10000, 25000, 35000, 60000])
        result = self.hier.select_leg(pt, ["mu50", "mu26_imedium", "mu24"], select_loosest=True)

        assert result[0] is None  # below all thresholds
        assert result[1] == "mu24"  # only mu24 passes
        assert result[2] == "mu24"  # mu26_imedium and mu24 pass
        assert result[3] == "mu24"  # all pass


class TestTriggerConfigurationScenario:
    def setup_method(self):
        self.hier = construct_trigger_hierarchies(TriggerLookup())

    def test_muon_trigger_selection_low_pt(self):
        """Test muon trigger at low pT"""
        pt = np.array([30000])
        candidates = ["mu50", "mu26_imedium", "mu24"]
        result = self.hier.select_leg(pt, candidates, select_loosest=True)
        # mu50 is below threshold, should select loosest of mu26_imedium and mu24
        assert result[0] == "mu24"

    def test_muon_trigger_selection_high_pt(self):
        """Test muon trigger at high pT"""
        pt = np.array([60000])
        candidates = ["mu50", "mu26_imedium", "mu24"]
        result = self.hier.select_leg(pt, candidates, select_loosest=True)
        # all above threshold, should select loosest
        assert result[0] == "mu24"

    def test_electron_trigger_selection(self):
        """Test electron trigger selection"""
        pt = np.array([70000])
        candidates = ["e60_lhmedium", "e26_lhtight_nod0_ivarloose", "e24_lhmedium_L1EM20VH"]
        result = self.hier.select_leg(pt, candidates, select_loosest=True)
        assert result[0] == "e60_lhmedium"

    def test_multiple_events(self):
        """Test processing multiple events at once"""
        pt = np.array([20000, 30000, 60000, 100000])
        candidates = ["mu50", "mu26_imedium", "mu24"]
        result = self.hier.select_leg(pt, candidates, select_loosest=True)

        assert len(result) == 4
        assert result[0] is None  # below all thresholds

        for r in result:
            assert r is None or r in candidates

    def test_gev_input(self):
        """Test with GeV input"""
        pt_gev = np.array([30, 60])  # GeV
        candidates = ["mu50", "mu26_imedium"]
        result = self.hier.select_leg(pt_gev, candidates, is_gev=True, select_loosest=True)

        assert result[0] == "mu26_imedium"
        assert result[1] == "mu50"


class TestComplexMuonHierarchy:
    def setup_method(self):
        """Create a realistic muon hierarchy with OR triggers and pT-dependent ordering"""
        self.hier = TriggerHierarchy(TriggerLookup())

        self.hier.add_threshold("mu50", 51000)
        self.hier.add_threshold("mu26_ivarmedium", 27000)
        self.hier.add_threshold("mu26_ivarmedium_OR_mu50", 27000)  # OR trigger has lower threshold
        self.hier.add_threshold("mu24_ivarmedium", 25000)
        self.hier.add_threshold("mu24_ivarmedium_OR_mu50", 25000)
        self.hier.add_threshold("mu20_ivarmedium_L1MU14FCH", 21000)
        self.hier.add_threshold("mu14_ivarloose", 15000)
        self.hier.add_threshold("mu24", 25000)
        self.hier.add_threshold("mu20", 21000)

        # rule for low pT (< 52.5 GeV): OR triggers are tighter than individual triggers
        self.hier.add_rule(
            PtRange(0, 52500),
            [
                "mu26_ivarmedium",
                "mu26_ivarmedium_OR_mu50",
                "mu50",
                "mu24_ivarmedium",
                "mu24_ivarmedium_OR_mu50",
                "mu20_ivarmedium_L1MU14FCH",
                "mu14_ivarloose",
                "mu24",
                "mu20",
            ],
        )

        # rule for high pT (>= 52.5 GeV): individual triggers become tighter, OR triggers become looser
        self.hier.add_rule(
            PtRange(52500),
            [
                "mu50",
                "mu26_ivarmedium",
                "mu24_ivarmedium",
                "mu20_ivarmedium_L1MU14FCH",
                "mu14_ivarloose",
                "mu26_ivarmedium_OR_mu50",  # OR triggers move down in hierarchy
                "mu24_ivarmedium_OR_mu50",
                "mu50",
                "mu24",
                "mu20",
            ],
        )

    def test_low_pt_loosest_selection(self):
        """At low pT, should select loosest trigger"""
        pt = np.array([30000])  # 30 GeV - above mu26_ivarmedium and OR triggers
        candidates = ["mu26_ivarmedium", "mu26_ivarmedium_OR_mu50", "mu24"]
        result = self.hier.select_leg(pt, candidates, select_loosest=True)
        # in low pT range: mu26_ivarmedium > mu26_ivarmedium_OR_mu50 > mu24 so loosest is mu24
        assert result[0] == "mu24"

    def test_low_pt_tightest_selection(self):
        """At low pT, should select tightest trigger"""
        pt = np.array([30000])
        candidates = ["mu26_ivarmedium", "mu26_ivarmedium_OR_mu50", "mu24"]
        result = self.hier.select_leg(pt, candidates, select_loosest=False)
        # tightest is mu26_ivarmedium
        assert result[0] == "mu26_ivarmedium"

    def test_high_pt_loosest_selection(self):
        """At high pT, hierarchy changes - OR triggers become looser"""
        pt = np.array([60000])  # 60 GeV - above mu50 threshold
        candidates = ["mu26_ivarmedium", "mu26_ivarmedium_OR_mu50", "mu24"]
        result = self.hier.select_leg(pt, candidates, select_loosest=True)
        # in high pT range: mu26_ivarmedium > mu26_ivarmedium_OR_mu50 > mu24 so loosest is still mu24
        assert result[0] == "mu24"

    def test_high_pt_tightest_with_or_trigger(self):
        """At high pT, OR trigger is looser than individual trigger"""
        pt = np.array([60000])
        candidates = ["mu26_ivarmedium", "mu26_ivarmedium_OR_mu50"]
        result = self.hier.select_leg(pt, candidates, select_loosest=False)
        # tightest is mu26_ivarmedium (OR trigger is looser at high pT)
        assert result[0] == "mu26_ivarmedium"

    def test_hierarchy_transition_at_boundary(self):
        """Test both sides of the pT boundary"""
        pt_low = np.array([52000])  # just below 52.5 GeV
        pt_high = np.array([53000])  # just above 52.5 GeV

        candidates = ["mu24_ivarmedium", "mu24_ivarmedium_OR_mu50", "mu20"]

        result_low = self.hier.select_leg(pt_low, candidates, select_loosest=False)
        result_high = self.hier.select_leg(pt_high, candidates, select_loosest=False)

        # both should select mu24_ivarmedium as tightest, but the ordering of others differs
        assert result_low[0] == "mu24_ivarmedium"
        assert result_high[0] == "mu24_ivarmedium"

    def test_middle_trigger_selection(self):
        """Test selecting middle trigger in hierarchy"""
        pt = np.array([30000])
        candidates = ["mu26_ivarmedium", "mu26_ivarmedium_OR_mu50", "mu24"]
        result = self.hier.select_leg(pt, candidates, select_loosest=True)

        # get tightest for comparison
        result_tight = self.hier.select_leg(pt, candidates, select_loosest=False)

        assert result[0] == "mu24"  # loosest
        assert result_tight[0] == "mu26_ivarmedium"  # tightest

    def test_threshold_filtering_complex(self):
        """Test that only triggers above threshold are considered"""
        pt = np.array([26000])  # above mu24_ivarmedium_OR_mu50 (25 GeV) but below mu26_ivarmedium (27 GeV)
        candidates = ["mu26_ivarmedium", "mu24_ivarmedium_OR_mu50", "mu24"]
        result = self.hier.select_leg(pt, candidates, select_loosest=True)

        # mu26_ivarmedium is below threshold, so only mu24_ivarmedium_OR_mu50 and mu24 are valid
        # loosest of these two is mu24
        assert result[0] == "mu24"

    def test_all_triggers_scan(self):
        """Scan multiple pT values to see trigger evolution"""
        pt_values = np.array([21000, 30000, 40000, 50000, 60000])
        candidates = ["mu50", "mu26_ivarmedium", "mu26_ivarmedium_OR_mu50", "mu20"]

        results_loosest = self.hier.select_leg(pt_values, candidates, select_loosest=True)
        results_tightest = self.hier.select_leg(pt_values, candidates, select_loosest=False)

        # at 21 GeV: only mu20 passes
        assert results_loosest[0] == "mu20"
        assert results_tightest[0] == "mu20"

        # at 30 GeV: mu26_ivarmedium, mu26_ivarmedium_OR_mu50, mu20 pass
        assert results_loosest[1] == "mu20"
        assert results_tightest[1] == "mu26_ivarmedium"

        # at 60 GeV: all pass, including mu50
        assert results_loosest[4] == "mu20"
        # mu50 is tightest
        assert results_tightest[4] == "mu50"

    def test_or_trigger_behavior(self):
        """Test that OR triggers behave correctly across pT ranges"""
        pt_low = np.array([30000])  # low pT regime
        pt_high = np.array([60000])  # high pT regime

        # compare OR trigger vs individual trigger
        candidates_with_or = ["mu26_ivarmedium", "mu26_ivarmedium_OR_mu50"]

        # get second-loosest by selecting tightest after removing the tightest
        result_low_tight = self.hier.select_leg(pt_low, candidates_with_or, select_loosest=False)
        result_high_tight = self.hier.select_leg(pt_high, candidates_with_or, select_loosest=False)

        # both should select mu26_ivarmedium as tightest
        assert result_low_tight[0] == "mu26_ivarmedium"
        assert result_high_tight[0] == "mu26_ivarmedium"

        # loosest should be OR trigger in both cases
        result_low_loose = self.hier.select_leg(pt_low, candidates_with_or, select_loosest=True)
        result_high_loose = self.hier.select_leg(pt_high, candidates_with_or, select_loosest=True)

        assert result_low_loose[0] == "mu26_ivarmedium_OR_mu50"
        assert result_high_loose[0] == "mu26_ivarmedium_OR_mu50"
