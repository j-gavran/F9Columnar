import math

import numpy as np
import pytest
from f9columnar.analysis.significance import Significance, SignificanceResult
from hist import Hist
from hist.axis import Regular
from hist.storage import Weight


class TestComputeBinSignificance:
    """Static formula: ``Significance.compute_bin_significance``."""

    def test_s_sqrt_b(self) -> None:
        # 10 / sqrt(4) = 5
        assert Significance.compute_bin_significance("SsqrtB", 10.0, 4.0) == 5.0

    def test_s_sqrt_b_zero_background(self) -> None:
        # C++ returns 0 when sumBkg <= 0
        assert Significance.compute_bin_significance("SsqrtB", 10.0, 0.0) == 0.0
        assert Significance.compute_bin_significance("SsqrtB", 10.0, -5.0) == 0.0

    def test_s_sqrt_b_zero_signal(self) -> None:
        assert Significance.compute_bin_significance("SsqrtB", 0.0, 4.0) == 0.0
        assert Significance.compute_bin_significance("SsqrtB", -10.0, 4.0) == 0.0

    def test_s_sqrt_sb(self) -> None:
        # 10 / sqrt(10 + 14) = 10 / sqrt(24)
        expected = 10.0 / math.sqrt(24.0)
        got = Significance.compute_bin_significance("SsqrtSB", 10.0, 14.0)
        assert got == pytest.approx(expected)

    def test_s_sqrt_sb_only_signal(self) -> None:
        # 10 / sqrt(10) = sqrt(10)
        got = Significance.compute_bin_significance("SsqrtSB", 10.0, 0.0)
        assert got == pytest.approx(math.sqrt(10.0))

    def test_s_sqrt_sb_both_zero_is_nan(self) -> None:
        # C++ returns 0/sqrt(0) = NaN
        got = Significance.compute_bin_significance("SsqrtSB", 0.0, 0.0)
        assert math.isnan(got)

    def test_log_zero_background(self) -> None:
        assert Significance.compute_bin_significance("Log", 10.0, 0.0) == 0.0
        assert Significance.compute_bin_significance("Log", 10.0, -1.0) == 0.0

    def test_log_value(self) -> None:
        # sqrt(2 * ((S+B) ln(S/B + 1) - S)) for S=4, B=16
        s, b = 4.0, 16.0
        expected = math.sqrt(2.0 * ((s + b) * math.log(s / b + 1.0) - s))
        got = Significance.compute_bin_significance("Log", s, b)
        assert got == pytest.approx(expected)

    def test_log_small_signal_approaches_s_sqrt_b(self) -> None:
        # For S << B, the asymptotic Log significance approaches S/sqrt(B).
        s, b = 0.01, 1000.0
        log_sig = Significance.compute_bin_significance("Log", s, b)
        sb_sig = Significance.compute_bin_significance("SsqrtB", s, b)
        assert log_sig == pytest.approx(sb_sig, rel=1e-3)

    def test_negative_inputs_clamped(self) -> None:
        # negative S is treated as 0
        assert Significance.compute_bin_significance("SsqrtB", -3.0, 4.0) == 0.0
        # negative B is treated as 0 -> returns 0
        assert Significance.compute_bin_significance("SsqrtB", 4.0, -3.0) == 0.0

    def test_unknown_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown significance_type"):
            Significance.compute_bin_significance("nonsense", 1.0, 1.0)  # type: ignore[arg-type]


class TestConstructorValidation:
    def test_invalid_significance_type(self) -> None:
        with pytest.raises(ValueError, match="Unknown significance_type"):
            Significance(significance_type="bogus")  # type: ignore[arg-type]

    def test_invalid_plot_type(self) -> None:
        with pytest.raises(ValueError, match="Unknown plot_type"):
            Significance(plot_type="bogus")  # type: ignore[arg-type]


class TestPerBinSignificance:
    """``plot_type = "Significance"`` (per-bin) path."""

    def test_basic_s_sqrt_b(self) -> None:
        sig = np.array([1.0, 4.0, 9.0])
        bkg = np.array([1.0, 4.0, 9.0])
        result = Significance("SsqrtB", "Significance").compute(sig, bkg)

        # per bin: 1/1, 4/2, 9/3
        np.testing.assert_allclose(result.values, [1.0, 2.0, 3.0])
        assert result.max_value == 3.0
        # total = sqrt(1 + 4 + 9) = sqrt(14)
        assert result.total_significance == pytest.approx(math.sqrt(14.0))

    def test_total_significance_set_only_for_per_bin(self) -> None:
        sig = np.array([1.0, 4.0])
        bkg = np.array([1.0, 4.0])
        per_bin = Significance(plot_type="Significance").compute(sig, bkg)
        integrated = Significance(plot_type="IntegratedSignificance").compute(sig, bkg)

        assert per_bin.total_significance is not None
        assert integrated.total_significance is None

    def test_max_excludes_inf_and_nan(self) -> None:
        # SsqrtSB with S=B=0 in a bin produces NaN; should not poison the max.
        sig = np.array([0.0, 4.0])
        bkg = np.array([0.0, 4.0])
        result = Significance("SsqrtSB", "Significance").compute(sig, bkg)
        assert math.isnan(result.values[0])
        # second bin: 4 / sqrt(8)
        assert result.values[1] == pytest.approx(4.0 / math.sqrt(8.0))
        assert result.max_value == pytest.approx(4.0 / math.sqrt(8.0))


class TestIntegratedSignificanceForward:
    """Default integrated mode: cumulative sum from bin ``i`` to the end."""

    def test_forward_sums_from_right(self) -> None:
        # signal=[1,2,3,4], background=[1,4,9,16]
        # bin i (1-based) sums: i=1 -> S=10, B=30; i=2 -> S=9, B=29;
        #                       i=3 -> S=7, B=25; i=4 -> S=4, B=16
        sig = np.array([1.0, 2.0, 3.0, 4.0])
        bkg = np.array([1.0, 4.0, 9.0, 16.0])
        result = Significance("SsqrtB", "IntegratedSignificance").compute(sig, bkg)

        expected = np.array(
            [
                10.0 / math.sqrt(30.0),
                9.0 / math.sqrt(29.0),
                7.0 / math.sqrt(25.0),
                4.0 / math.sqrt(16.0),
            ]
        )
        np.testing.assert_allclose(result.values, expected)
        assert result.max_value == pytest.approx(expected.max())


class TestIntegratedSignificanceReverse:
    """``reverse=True``: cumulative sum from bin 1 up to bin ``i``."""

    def test_reverse_sums_from_left(self) -> None:
        sig = np.array([1.0, 2.0, 3.0, 4.0])
        bkg = np.array([1.0, 4.0, 9.0, 16.0])
        result = Significance("SsqrtB", "IntegratedSignificance", reverse=True).compute(sig, bkg)

        # i=1 -> S=1, B=1; i=2 -> S=3, B=5; i=3 -> S=6, B=14; i=4 -> S=10, B=30
        expected = np.array(
            [
                1.0 / math.sqrt(1.0),
                3.0 / math.sqrt(5.0),
                6.0 / math.sqrt(14.0),
                10.0 / math.sqrt(30.0),
            ]
        )
        np.testing.assert_allclose(result.values, expected)
        assert result.max_value == pytest.approx(expected.max())


class TestIntegratedSignificanceSymmetric:
    """``symmetric=True``: integrate from both ends inwards."""

    def test_symmetric_even_bins(self) -> None:
        # 4 bins, symmetric — iterations: (i=1) sum[1..4], (i=2) sum[2..3]
        # signal=[1,2,3,4], background=[2,4,6,8]
        sig = np.array([1.0, 2.0, 3.0, 4.0])
        bkg = np.array([2.0, 4.0, 6.0, 8.0])
        result = Significance("SsqrtB", "IntegratedSignificance", symmetric=True).compute(sig, bkg)

        outer = 10.0 / math.sqrt(20.0)  # sum of all
        inner = 5.0 / math.sqrt(10.0)  # bins 2 & 3
        expected = np.array([outer, inner, inner, outer])
        np.testing.assert_allclose(result.values, expected)
        assert result.max_value == pytest.approx(max(outer, inner))

    def test_symmetric_odd_bins_middle_bin_untouched(self) -> None:
        # 5 bins, symmetric only writes pairs (1,5) and (2,4); middle stays 0.
        sig = np.array([1.0, 2.0, 100.0, 2.0, 1.0])
        bkg = np.array([1.0, 4.0, 100.0, 4.0, 1.0])
        result = Significance("SsqrtB", "IntegratedSignificance", symmetric=True).compute(sig, bkg)

        # i=1: sum bins [1..5] = S=106, B=110
        # i=2: sum bins [2..4] = S=104, B=108
        outer = 106.0 / math.sqrt(110.0)
        inner = 104.0 / math.sqrt(108.0)
        expected = np.array([outer, inner, 0.0, inner, outer])
        np.testing.assert_allclose(result.values, expected)


class TestEdgeCases:
    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="same shape"):
            Significance().compute(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))

    def test_non_1d_raises(self) -> None:
        with pytest.raises(ValueError, match="1D"):
            Significance().compute(np.zeros((2, 3)), np.zeros((2, 3)))

    def test_all_zero_bins(self) -> None:
        sig = np.zeros(3)
        bkg = np.zeros(3)
        result = Significance("SsqrtB").compute(sig, bkg)
        np.testing.assert_array_equal(result.values, np.zeros(3))
        # All bins return 0 (finite), so the max settles at 0.
        assert result.max_value == 0.0
        assert result.total_significance == 0.0

    def test_max_is_minus_inf_when_all_bins_nan(self) -> None:
        # SsqrtSB with S=B=0 in every bin yields NaN everywhere; max never
        # gets updated and stays at the sentinel -inf.
        sig = np.zeros(3)
        bkg = np.zeros(3)
        result = Significance("SsqrtSB").compute(sig, bkg)
        assert np.all(np.isnan(result.values))
        assert result.max_value == -math.inf

    def test_accepts_list_input(self) -> None:
        result = Significance().compute([1.0, 4.0, 9.0], [1.0, 4.0, 9.0])
        np.testing.assert_allclose(result.values, [1.0, 2.0, 3.0])

    def test_accepts_hist_input(self) -> None:
        # Build two hist.Hist objects with the same axis and feed them in directly.
        sig_h: Hist = Hist(Regular(3, 0, 3, name="x"), storage=Weight())
        bkg_h: Hist = Hist(Regular(3, 0, 3, name="x"), storage=Weight())
        sig_h.fill([0.5, 1.5, 1.5, 2.5, 2.5, 2.5])
        bkg_h.fill([0.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.5])

        result = Significance("SsqrtB").compute(sig_h, bkg_h)

        np.testing.assert_allclose(
            result.values,
            np.array(
                [
                    1.0 / math.sqrt(1.0),
                    2.0 / math.sqrt(2.0),
                    3.0 / math.sqrt(4.0),
                ]
            ),
        )


class TestResultDataclass:
    def test_is_significance_result(self) -> None:
        result = Significance().compute([1.0], [1.0])
        assert isinstance(result, SignificanceResult)
        assert isinstance(result.values, np.ndarray)
