# ruff: noqa: D103
"""Config globals are written in fixed units: ne_tau in m^-3 s, evolution times in s."""

import warnings

import numpy as np
import pytest
import xarray as xr

from radas.read_rate_coeffs import write_global_attributes


def test_ne_tau_in_m3_ms_is_written_in_m3_s():
    config = dict(ne_tau=dict(value=[1e18, 0.5e20], units="m^-3 ms"))
    ds = write_global_attributes(xr.Dataset(), config).pint.dequantify()

    np.testing.assert_array_equal(ds.dim_ne_tau, [1e15, 5e16])
    assert ds.ne_tau.attrs == {"units": "second / meter ** 3"}


def test_conversion_warns_with_verbose_and_rounding_removes_float_error():
    config = dict(ne_tau=dict(value=[0.5e10], units="cm^-3 s"))  # unrounded: 4999999999999999.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert write_global_attributes(xr.Dataset(), config).dim_ne_tau == 5e15

    with pytest.warns(UserWarning, match="Converted ne_tau"):
        write_global_attributes(xr.Dataset(), config, verbose=1)

    with pytest.warns(UserWarning, match="Rounded ne_tau"):
        write_global_attributes(xr.Dataset(), dict(ne_tau=dict(value=[1.2345678e19], units="m^-3 ms")))
