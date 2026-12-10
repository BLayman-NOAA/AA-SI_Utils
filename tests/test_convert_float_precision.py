"""Tests for convert_float_precision."""

import numpy as np
import pytest
import xarray as xr

from aa_si_utils import utils


def _make_ds_sv():
    dims = ("channel", "ping_time", "range_sample")
    rng = np.random.default_rng(0)
    sv = rng.uniform(-120, -20, (2, 6, 5))
    sv[0, 0, 0] = np.nan
    return xr.Dataset(
        {
            "Sv": (dims, sv, {"units": "dB"}),
            "echo_range": (dims, rng.uniform(0, 500, (2, 6, 5))),
            "gain_correction": ("channel", [26.1, 27.3]),
            "flag": (dims, np.ones((2, 6, 5), dtype=bool)),
        },
        coords={
            "channel": ["a", "b"],
            "ping_time": np.arange(6).astype("datetime64[s]").astype("datetime64[ns]"),
            "range_sample": np.arange(5),
            "depth": (("ping_time", "range_sample"), rng.uniform(0, 500, (6, 5))),
        },
    )


def test_converts_only_per_sample_float_variables():
    ds_Sv = _make_ds_sv()

    result = utils.convert_float_precision(ds_Sv)

    for name in ("Sv", "echo_range", "depth"):
        assert result[name].dtype == "float32"
        assert ds_Sv[name].dtype == "float64"
    for name in ("gain_correction", "flag", "range_sample", "ping_time", "channel"):
        assert result[name].dtype == ds_Sv[name].dtype
    assert set(result.coords) == set(ds_Sv.coords)
    assert result["Sv"].attrs == {"units": "dB"}
    xr.testing.assert_allclose(result, ds_Sv, rtol=1e-6)


def test_converts_back_to_float64():
    single = utils.convert_float_precision(_make_ds_sv())

    result = utils.convert_float_precision(single, dtype="float64")

    assert result["Sv"].dtype == "float64"
    np.testing.assert_array_equal(result["Sv"], single["Sv"])


def test_stored_dataset_stays_lazy_and_is_written_in_the_new_type(tmp_path):
    pytest.importorskip("dask.array")
    pytest.importorskip("zarr")
    _make_ds_sv().to_zarr(tmp_path / "double.zarr")
    stored = xr.open_zarr(tmp_path / "double.zarr")

    result = utils.convert_float_precision(stored)
    assert result["Sv"].chunks is not None
    result.to_zarr(tmp_path / "single.zarr")

    assert xr.open_zarr(tmp_path / "single.zarr")["Sv"].dtype == "float32"
    assert stored["Sv"].encoding["dtype"] == "float64"


def test_rejects_other_types():
    with pytest.raises(ValueError, match="float16"):
        utils.convert_float_precision(_make_ds_sv(), dtype="float16")


def test_rejects_a_dataset_with_nothing_to_convert():
    with pytest.raises(ValueError, match="range_sample"):
        utils.convert_float_precision(_make_ds_sv()[["gain_correction"]])
