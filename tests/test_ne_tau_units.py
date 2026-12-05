# ruff: noqa: D103
"""Config globals are written in fixed units (ne_tau in m^-3 s, evolution times in s), whatever unit the config uses."""

import warnings

import numpy as np
import pytest
import xarray as xr

from radas.cli import run_radas_computation
from radas.read_rate_coeffs import write_global_attributes

from .test_steady_state import synthetic_dataset

NE_TAU_PER_M3_S = [1e15, 1e16, 5e16, 1e17, 1e18]
CONFIG_UNITS = {
    "m^-3 s": NE_TAU_PER_M3_S,
    "m^-3 ms": [1e18, 1e19, 0.5e20, 1e20, 1e21],
    "m^-3 us": [1e21, 1e22, 5e22, 1e23, 1e24],
}


def written(tmp_path, units):
    run_radas_computation(synthetic_dataset(ne_tau=CONFIG_UNITS[units], ne_tau_units=units), tmp_path / units, 0)
    return xr.open_dataset(tmp_path / units / "synthetic.nc")


@pytest.mark.parametrize("units", ["m^-3 ms", "m^-3 us"])
def test_dim_ne_tau_is_independent_of_config_units(tmp_path, units):
    reference, converted = written(tmp_path, "m^-3 s"), written(tmp_path, units)

    np.testing.assert_allclose(converted.dim_ne_tau, NE_TAU_PER_M3_S, rtol=1e-12)
    np.testing.assert_allclose(converted.dim_ne_tau, reference.dim_ne_tau, rtol=1e-12)
    np.testing.assert_allclose(converted.ne_tau, reference.ne_tau, rtol=1e-12)
    assert converted.ne_tau.attrs == reference.ne_tau.attrs == {"units": "second / meter ** 3"}
    for name in ("equilibrium_Lz", "equilibrium_mean_charge_state", "residence_time", "coronal_Lz"):
        np.testing.assert_allclose(converted[name], reference[name], rtol=1e-12, err_msg=name)
        if "dim_ne_tau" in converted[name].dims:
            np.testing.assert_allclose(converted[name].dim_ne_tau, NE_TAU_PER_M3_S, rtol=1e-12, err_msg=name)


def test_selecting_by_ne_tau_in_m3_s_works_for_a_ms_config(tmp_path):
    # 0.5 ms n20 = 5e16 m^-3 s
    ds = written(tmp_path, "m^-3 ms")
    selected = ds["equilibrium_Lz"].sel(dim_ne_tau=5e16)
    assert selected.dim_ne_tau == 5e16
    xr.testing.assert_equal(selected, ds["equilibrium_Lz"].isel(dim_ne_tau=2))
    with pytest.raises(KeyError):
        ds["equilibrium_Lz"].sel(dim_ne_tau=5e19)


@pytest.mark.parametrize("units, start, stop", [("s", 1e-8, 1e2), ("ms", 1e-5, 1e5), ("us", 1e-2, 1e8)])
def test_evolution_times_are_independent_of_config_units(units, start, stop):
    config = dict(evolution_start=dict(value=start, units=units), evolution_stop=dict(value=stop, units=units))
    converted = write_global_attributes(xr.Dataset(), config).pint.dequantify()
    np.testing.assert_allclose(converted.evolution_start, 1e-8, rtol=1e-12)
    np.testing.assert_allclose(converted.evolution_stop, 1e2, rtol=1e-12)
    assert converted.evolution_stop.attrs == {"units": "second"}


def test_rounding_warns_only_when_it_changes_a_value():
    float_error = dict(ne_tau=dict(value=[0.5e10, 1e11, 3e12], units="cm^-3 s"))  # unrounded: 4999999999999999.0 etc.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = write_global_attributes(xr.Dataset(), float_error)  # not verbose
        write_global_attributes(xr.Dataset(), dict(ne_tau=dict(value=[5e15], units="m^-3 s")), verbose=1)  # no conversion
    np.testing.assert_array_equal(ds.dim_ne_tau, [5e15, 1e17, 3e18])

    with pytest.warns(UserWarning, match=r"Converted ne_tau from 'cm\^-3 s' to"):
        write_global_attributes(xr.Dataset(), float_error, verbose=1)

    with pytest.warns(UserWarning, match="Rounded ne_tau .* to 6 significant figures"):
        ds = write_global_attributes(xr.Dataset(), dict(ne_tau=dict(value=[1.2345678e19], units="m^-3 ms")))
    np.testing.assert_array_equal(ds.dim_ne_tau, [1.23457e16])
