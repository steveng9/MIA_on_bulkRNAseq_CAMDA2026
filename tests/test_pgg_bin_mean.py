"""The `bin_mean` parameter of the challenge's DP-PGM (`pgg`), added 2026-12-24.

The winning submission's fallback for a middle bin that no training record fell
into reads the *next* bin's quartile interval.  `bin_mean="as_released"` keeps
that, so the cohorts the challenge covers stay bit-identical to its release;
`"corrected"` uses the bin's own interval.  See `PGGGenerator._empty_bin_mean`.
"""

import numpy as np
import pytest

from mia.generators.pgg import PGGGenerator

Q = np.array([1.0, 1.0, 5.0])          # q25 == q50, so bin 1 is always empty


def test_as_released_reproduces_the_submissions_off_by_one():
    g = PGGGenerator()
    assert g.bin_mean == "as_released"          # the default must not change
    assert g._empty_bin_mean(Q, 1, "g0") == pytest.approx((Q[1] + Q[2]) / 2)


def test_corrected_uses_the_bins_own_interval():
    g = PGGGenerator(bin_mean="corrected")
    assert g._empty_bin_mean(Q, 1, "g0") == pytest.approx((Q[0] + Q[1]) / 2)
    assert g._empty_bin_mean(Q, 2, "g0") == pytest.approx((Q[1] + Q[2]) / 2)


def test_as_released_refuses_an_empty_third_bin_with_an_explanation():
    g = PGGGenerator()
    with pytest.raises(IndexError, match="bin_mean=corrected"):
        g._empty_bin_mean(Q, 2, "g0")


def test_an_unknown_setting_is_rejected():
    with pytest.raises(ValueError, match="as_released"):
        PGGGenerator(bin_mean="midpoint")._empty_bin_mean(Q, 1, "g0")
