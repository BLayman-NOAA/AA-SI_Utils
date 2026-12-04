# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: NOAA Fisheries
"""Unit tests for the Sv moving average."""

import numpy as np
import pytest
import xarray as xr

from aa_si_utils import utils


def _make_ds_sv(n_pings=60, n_channels=2, n_range=50, nan_fraction=0.1, seed=0,
                spacing=0.19):
    """Random Sv on a 1 s ping cadence with scattered NaN samples."""
    rng = np.random.default_rng(seed)
    shape = (n_channels, n_pings, n_range)
    sv = rng.uniform(-90.0, -30.0, size=shape)
    sv[rng.random(shape) < nan_fraction] = np.nan
    ping_time = (
        np.datetime64("2024-10-15T00:00:00")
        + np.arange(n_pings, dtype="timedelta64[s]")
    )
    echo_range = np.broadcast_to(np.arange(n_range) * spacing, shape).copy()
    dims = ("channel", "ping_time", "range_sample")
    return xr.Dataset(
        data_vars={
            "Sv": (dims, sv, {"units": "dB"}),
            "echo_range": (dims, echo_range),
            "frequency_nominal": (("channel",), np.array([38000.0, 120000.0])),
        },
        coords={
            "channel": np.array([f"ch{i}" for i in range(n_channels)]),
            "ping_time": ping_time,
            "range_sample": np.arange(n_range),
        },
    )


def _rolling_reference(ds, ping_num, range_sample_num):
    """The same average through xarray's rolling window."""
    linear = 10.0 ** (ds["Sv"] / 10.0)
    mean = linear.rolling(
        ping_time=ping_num, range_sample=range_sample_num,
        center=True, min_periods=1,
    ).mean()
    return 10.0 * np.log10(mean)


def test_matches_a_linear_rolling_mean():
    ds = _make_ds_sv()
    expected = _rolling_reference(ds, 7, 21)

    filled = utils.smooth_sv(ds, ping_num=7, range_sample_num=21, fill_missing=True)
    np.testing.assert_allclose(filled["Sv"].values, expected.values, rtol=1e-10)

    kept = utils.smooth_sv(ds, ping_num=7, range_sample_num=21)
    np.testing.assert_allclose(
        kept["Sv"].values, expected.where(ds["Sv"].notnull()).values, rtol=1e-10
    )


def test_averages_in_the_linear_domain():
    ds = _make_ds_sv(n_pings=3, n_range=1, nan_fraction=0.0)
    ds["Sv"].values[:] = np.array([-10.0, -20.0, -30.0])[None, :, None]
    out = utils.smooth_sv(ds, ping_num=3, range_sample_num=1)
    expected = 10.0 * np.log10((1e-1 + 1e-2 + 1e-3) / 3)
    assert out["Sv"].values[0, 1, 0] == pytest.approx(expected)


def test_nan_samples_stay_nan_unless_filled():
    ds = _make_ds_sv(nan_fraction=0.0)
    ds["Sv"].values[:, 20:30, 10:40] = np.nan

    kept = utils.smooth_sv(ds)
    assert np.isnan(kept["Sv"].values[:, 20:30, 10:40]).all()
    assert np.isfinite(kept["Sv"].values[:, 19, 10:40]).all()

    # Filled where the box reaches valid samples, still NaN where it holds none.
    filled = utils.smooth_sv(ds, fill_missing=True)
    assert np.isfinite(filled["Sv"].values[:, 20, 10:40]).all()
    assert np.isnan(filled["Sv"].values[:, 24, 25]).all()


def test_other_variables_and_the_input_are_untouched():
    ds = _make_ds_sv()
    before = ds["Sv"].values.copy()
    out = utils.smooth_sv(ds)
    np.testing.assert_array_equal(ds["Sv"].values, before)
    np.testing.assert_array_equal(
        out["frequency_nominal"].values, ds["frequency_nominal"].values
    )
    assert out["Sv"].attrs["units"] == "dB"
    assert out["Sv"].attrs["smooth_ping_num"] == 7
    assert "smooth_ping_num" not in ds["Sv"].attrs


def test_dask_chunks_give_the_same_values():
    ds = _make_ds_sv()
    expected = utils.smooth_sv(ds)["Sv"].values

    chunked = ds.chunk({"channel": 1, "ping_time": 9, "range_sample": 16})
    out = utils.smooth_sv(chunked)
    assert hasattr(out["Sv"].data, "dask")
    np.testing.assert_array_equal(out["Sv"].values, expected)


def test_merged_files_match_the_whole_and_per_file_does_not():
    ds = _make_ds_sv()
    whole = utils.smooth_sv(ds)["Sv"].values

    first, second = ds.isel(ping_time=slice(0, 30)), ds.isel(ping_time=slice(30, None))
    merged = utils.concat_datasets([first, second])
    np.testing.assert_array_equal(utils.smooth_sv(merged)["Sv"].values, whole)

    per_file = utils.concat_datasets([utils.smooth_sv(first), utils.smooth_sv(second)])
    seam = slice(27, 33)
    assert not np.array_equal(
        per_file["Sv"].values[:, seam], whole[:, seam], equal_nan=True
    )
    np.testing.assert_array_equal(per_file["Sv"].values[:, 3:27], whole[:, 3:27])


def test_padded_window_matches_the_whole_dataset_at_its_ends(capsys):
    ds = _make_ds_sv()
    whole = utils.smooth_sv(ds)["Sv"]
    start, end = "2024-10-15T00:00:20", "2024-10-15T00:00:39"

    padded = utils.select_ping_time_range(ds, start=start, end=end, pad="5s")
    assert padded.sizes["ping_time"] == 30
    capsys.readouterr()
    out = utils.smooth_sv(padded, start=start, end=end)

    assert "WARNING" not in capsys.readouterr().out
    assert out.sizes["ping_time"] == 20
    np.testing.assert_array_equal(
        out["Sv"].values, whole.sel(ping_time=slice(start, end)).values
    )


def test_unpadded_window_warns_and_differs_at_its_ends(capsys):
    ds = _make_ds_sv()
    whole = utils.smooth_sv(ds)["Sv"]
    start, end = "2024-10-15T00:00:20", "2024-10-15T00:00:39"

    unpadded = utils.select_ping_time_range(ds, start=start, end=end)
    capsys.readouterr()
    out = utils.smooth_sv(unpadded, start=start, end=end)

    printed = capsys.readouterr().out
    assert "WARNING" in printed
    assert "0 before its start and 0 after its end" in printed
    expected = whole.sel(ping_time=slice(start, end)).values
    np.testing.assert_array_equal(out["Sv"].values[:, 3:-3], expected[:, 3:-3])
    assert not np.array_equal(out["Sv"].values[:, :3], expected[:, :3], equal_nan=True)


def test_window_mapping_trims_like_start_and_end():
    ds = _make_ds_sv()
    bounds = {"start": "2024-10-15T00:00:10", "end": "2024-10-15T00:00:19"}
    out = utils.smooth_sv(ds, window=bounds)
    assert out.sizes["ping_time"] == 10
    direct = utils.smooth_sv(ds, start=bounds["start"], end=bounds["end"])
    np.testing.assert_array_equal(out["Sv"].values, direct["Sv"].values)


def test_window_selecting_nothing_raises():
    ds = _make_ds_sv()
    with pytest.raises(ValueError, match="selects no pings"):
        utils.smooth_sv(ds, start="2025-01-01T00:00:00", end="2025-01-02T00:00:00")


@pytest.mark.parametrize("kwargs", [
    {"ping_num": 6},
    {"ping_num": 0},
    {"range_sample_num": 20},
    {"range_sample_num": 2.0},
])
def test_window_lengths_must_be_positive_odd_integers(kwargs):
    with pytest.raises(ValueError, match="positive odd integer"):
        utils.smooth_sv(_make_ds_sv(), **kwargs)


def test_missing_dimension_raises():
    ds = _make_ds_sv().rename({"range_sample": "depth"})
    with pytest.raises(ValueError, match="range_sample"):
        utils.smooth_sv(ds)


def _with_gap(ds, after, gap_s):
    """Shift every ping after index *after* later by *gap_s* seconds."""
    shift = np.zeros(ds.sizes["ping_time"], dtype="timedelta64[s]")
    shift[after + 1:] = np.timedelta64(gap_s, "s")
    return ds.assign_coords(ping_time=ds["ping_time"].values + shift)


def _smooth_runs_separately(ds, edge, **kwargs):
    """Smooth the pings before and from *edge* on their own and join them."""
    runs = [ds.isel(ping_time=slice(0, edge)), ds.isel(ping_time=slice(edge, None))]
    return np.concatenate(
        [utils.smooth_sv(run, **kwargs)["Sv"].values for run in runs], axis=1
    )


def test_max_gap_splits_the_average_at_a_time_gap(capsys):
    ds = _with_gap(_make_ds_sv(), after=29, gap_s=120)
    out = utils.smooth_sv(ds, max_gap="60s")
    np.testing.assert_array_equal(out["Sv"].values, _smooth_runs_separately(ds, 30))
    printed = capsys.readouterr().out
    assert "split at 1 time gap(s) and 0 range spacing change(s)" in printed


def test_without_max_gap_the_average_crosses_the_gap():
    ds = _with_gap(_make_ds_sv(), after=29, gap_s=120)
    out = utils.smooth_sv(ds)
    whole = utils.smooth_sv(_make_ds_sv())
    np.testing.assert_array_equal(out["Sv"].values, whole["Sv"].values)


def test_a_gap_no_longer_than_max_gap_does_not_split():
    ds = _with_gap(_make_ds_sv(), after=29, gap_s=30)
    out = utils.smooth_sv(ds, max_gap="60s")
    whole = utils.smooth_sv(_make_ds_sv())
    np.testing.assert_array_equal(out["Sv"].values, whole["Sv"].values)


def test_a_range_spacing_change_splits_the_average(capsys):
    first = _make_ds_sv(seed=1).isel(ping_time=slice(0, 25))
    second = _make_ds_sv(seed=2, spacing=0.77).isel(ping_time=slice(25, None))
    merged = utils.concat_datasets([first, second])
    capsys.readouterr()
    out = utils.smooth_sv(merged)
    np.testing.assert_array_equal(
        out["Sv"].values, _smooth_runs_separately(merged, 25)
    )
    printed = capsys.readouterr().out
    assert "split at 0 time gap(s) and 1 range spacing change(s)" in printed


def test_without_echo_range_there_is_no_spacing_split():
    first = _make_ds_sv(seed=1).isel(ping_time=slice(0, 25))
    second = _make_ds_sv(seed=2, spacing=0.77).isel(ping_time=slice(25, None))
    merged = utils.concat_datasets([first, second]).drop_vars("echo_range")
    out = utils.smooth_sv(merged)
    assert not np.array_equal(
        out["Sv"].values, _smooth_runs_separately(merged, 25), equal_nan=True
    )


def test_the_spacing_check_can_be_switched_off():
    first = _make_ds_sv(seed=1).isel(ping_time=slice(0, 25))
    second = _make_ds_sv(seed=2, spacing=0.77).isel(ping_time=slice(25, None))
    merged = utils.concat_datasets([first, second])
    out = utils.smooth_sv(merged, check_range_spacing=False)
    unchecked = utils.smooth_sv(merged.drop_vars("echo_range"))
    np.testing.assert_array_equal(out["Sv"].values, unchecked["Sv"].values)


def test_split_runs_stay_lazy_and_match_numpy():
    ds = _with_gap(_make_ds_sv(), after=29, gap_s=120)
    expected = utils.smooth_sv(ds, max_gap="60s")["Sv"].values
    chunked = ds.chunk({"channel": 1, "ping_time": 9, "range_sample": 16})
    out = utils.smooth_sv(chunked, max_gap="60s")
    assert hasattr(out["Sv"].data, "dask")
    np.testing.assert_array_equal(out["Sv"].values, expected)


@pytest.mark.parametrize("max_gap", ["0s", "-5s"])
def test_max_gap_must_be_positive(max_gap):
    with pytest.raises(ValueError, match="max_gap must be a positive duration"):
        utils.smooth_sv(_make_ds_sv(), max_gap=max_gap)


@pytest.mark.parametrize("n_run, ping_chunk", [(1, 9), (2, 9), (2, 1), (4, 1)])
def test_a_dask_run_shorter_than_the_window_matches_numpy(n_run, ping_chunk):
    ds = _with_gap(_make_ds_sv(), after=n_run - 1, gap_s=120)
    kwargs = dict(ping_num=11, max_gap="60s")
    expected = utils.smooth_sv(ds, **kwargs)["Sv"].values
    chunked = ds.chunk({"channel": 1, "ping_time": ping_chunk, "range_sample": 16})
    out = utils.smooth_sv(chunked, **kwargs)
    assert hasattr(out["Sv"].data, "dask")
    np.testing.assert_array_equal(out["Sv"].values, expected)


def test_a_short_dask_run_at_the_end_matches_numpy():
    ds = _with_gap(_make_ds_sv(), after=57, gap_s=120)
    expected = utils.smooth_sv(ds, max_gap="60s")["Sv"].values
    chunked = ds.chunk({"channel": 1, "ping_time": 9, "range_sample": 16})
    out = utils.smooth_sv(chunked, max_gap="60s")
    np.testing.assert_array_equal(out["Sv"].values, expected)


def test_a_dask_dataset_of_two_pings_matches_numpy():
    ds = _make_ds_sv(n_pings=2)
    expected = utils.smooth_sv(ds)["Sv"].values
    chunked = ds.chunk({"channel": 1, "ping_time": 1, "range_sample": 16})
    np.testing.assert_array_equal(utils.smooth_sv(chunked)["Sv"].values, expected)


def test_a_dask_range_axis_shorter_than_half_the_window_matches_numpy():
    ds = _make_ds_sv(n_range=6)
    expected = utils.smooth_sv(ds)["Sv"].values
    chunked = ds.chunk({"channel": 1, "ping_time": 9, "range_sample": 3})
    np.testing.assert_array_equal(utils.smooth_sv(chunked)["Sv"].values, expected)


def test_padded_window_with_a_minute_end_gives_no_warning(capsys):
    """An end of "00:01" covers that whole minute, and the pad starts after it."""
    ds = _make_ds_sv(n_pings=150)
    whole = utils.smooth_sv(ds)["Sv"]
    start, end = "2024-10-15T00:00:50", "2024-10-15T00:01"

    padded = utils.select_ping_time_range(ds, start=start, end=end, pad="5s")
    assert padded.sizes["ping_time"] == 80
    capsys.readouterr()
    out = utils.smooth_sv(padded, start=start, end=end)

    assert "WARNING" not in capsys.readouterr().out
    assert out.sizes["ping_time"] == 70
    np.testing.assert_array_equal(
        out["Sv"].values, whole.sel(ping_time=slice(start, end)).values
    )
