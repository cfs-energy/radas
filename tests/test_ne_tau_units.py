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


def test_si_ne_tau_is_rounded_too():
    config = dict(ne_tau=dict(value=[1.2345678e16], units="m^-3 s"))

    with pytest.warns(UserWarning, match="Rounded ne_tau in"):
        ds = write_global_attributes(xr.Dataset(), config)

    assert ds.dim_ne_tau == 1.23457e16


def test_equal_ne_tau_in_ms_and_s_give_the_same_index():
    ms = write_global_attributes(xr.Dataset(), dict(ne_tau=dict(value=[0.5e20], units="m^-3 ms")))
    s = write_global_attributes(xr.Dataset(), dict(ne_tau=dict(value=[0.5e17], units="m^-3 s")))

    xr.testing.assert_identical(ms.dim_ne_tau, s.dim_ne_tau)


def test_evolution_times_are_converted_and_rounded_in_any_units():
    config = dict(
        evolution_start=dict(value=1e-5, units="ms"),
        evolution_stop=dict(value=1.2345678e2, units="s"),
    )

    with pytest.warns(UserWarning, match="Rounded evolution_stop in"):
        ds = write_global_attributes(xr.Dataset(), config).pint.dequantify()

    assert ds.evolution_start == 1e-8
    assert ds.evolution_stop == 123.457
