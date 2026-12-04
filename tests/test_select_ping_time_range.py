# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: NOAA Fisheries
"""Unit tests for ping_time window selection."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aa_si_utils import utils


def _make_ds_sv(n_pings=100, n_channels=2, n_range=6, start="2024-10-15T00:00:00"):
    """Sv dataset on a 1 s ping cadence."""
    ping_time = np.datetime64(start) + np.arange(n_pings, dtype="timedelta64[s]")
    shape = (n_channels, n_pings, n_range)
    return xr.Dataset(
        data_vars={
            "Sv": (("channel", "ping_time", "range_sample"), np.ones(shape)),
            "echo_range": (
                ("channel", "ping_time", "range_sample"),
                np.broadcast_to(np.arange(n_range, dtype=float) * 2.0, shape).copy(),
            ),
            "frequency_nominal": (("channel",), np.array([38000.0, 120000.0])),
        },
        coords={
            "channel": np.array([f"ch{i}" for i in range(n_channels)]),
            "ping_time": ping_time,
            "range_sample": np.arange(n_range),
        },
    )


def test_selects_the_requested_window():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:10", end="2024-10-15T00:00:19"
    )
    assert out.sizes["ping_time"] == 10
    assert str(out["ping_time"].values[0]).startswith("2024-10-15T00:00:10")
    assert str(out["ping_time"].values[-1]).startswith("2024-10-15T00:00:19")


def test_bounds_are_inclusive():
    ds = _make_ds_sv(n_pings=10)
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:00", end="2024-10-15T00:00:09"
    )
    assert out.sizes["ping_time"] == 10


def test_open_start_and_open_end():
    ds = _make_ds_sv(n_pings=100)
    assert utils.select_ping_time_range(
        ds, end="2024-10-15T00:00:09"
    ).sizes["ping_time"] == 10
    assert utils.select_ping_time_range(
        ds, start="2024-10-15T00:01:30"
    ).sizes["ping_time"] == 10


def test_no_bounds_is_a_no_op():
    ds = _make_ds_sv(n_pings=20)
    assert utils.select_ping_time_range(ds) is ds


def test_window_outside_the_data_raises():
    ds = _make_ds_sv(n_pings=20)
    with pytest.raises(ValueError, match="selects no pings"):
        utils.select_ping_time_range(
            ds, start="2024-10-20T00:00:00", end="2024-10-20T01:00:00"
        )


def test_reversed_bounds_raise():
    ds = _make_ds_sv(n_pings=20)
    with pytest.raises(ValueError, match="is after end"):
        utils.select_ping_time_range(
            ds, start="2024-10-15T00:00:10", end="2024-10-15T00:00:01"
        )


def test_other_variables_and_coords_survive():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:10", end="2024-10-15T00:00:19"
    )
    np.testing.assert_array_equal(
        out["frequency_nominal"].values, ds["frequency_nominal"].values
    )
    assert out.sizes["channel"] == ds.sizes["channel"]
    assert out.sizes["range_sample"] == ds.sizes["range_sample"]


def test_dask_input_stays_lazy():
    ds = _make_ds_sv(n_pings=100).chunk({"ping_time": 10})
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:10", end="2024-10-15T00:00:29"
    )
    assert out["Sv"].chunks is not None


def test_window_reads_only_the_chunks_it_touches():
    """The point of the step: on a chunked store, a narrow window must prune
    the dask graph rather than pulling the whole array."""
    ds = _make_ds_sv(n_pings=100).chunk({"ping_time": 10})
    before = ds["Sv"].data.npartitions
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:10", end="2024-10-15T00:00:29"
    )
    assert out["Sv"].data.npartitions < before
    assert out["Sv"].data.npartitions == 2


def test_dask_and_numpy_agree():
    ds = _make_ds_sv(n_pings=100)
    kwargs = dict(start="2024-10-15T00:00:10", end="2024-10-15T00:00:29")
    eager = utils.select_ping_time_range(ds, **kwargs)
    lazy = utils.select_ping_time_range(ds.chunk({"ping_time": 10}), **kwargs)
    np.testing.assert_array_equal(
        eager["ping_time"].values, lazy["ping_time"].values
    )


def test_reports_the_window(capsys):
    ds = _make_ds_sv(n_pings=100)
    utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:10", end="2024-10-15T00:00:19"
    )
    out = capsys.readouterr().out
    assert "100 -> 10 pings" in out


# ---------------------------------------------------------------------------
# allow_empty: mapping the window over a survey's per-file Sv
# ---------------------------------------------------------------------------
#
# Applied to one merged store, a window that selects nothing is a mistake and
# should fail. Mapped over a survey's per-file Sv it is the normal case: most
# files lie outside any one window, and the instances that miss have to drop out
# rather than take the run down with them.


def test_allow_empty_returns_none_instead_of_raising():
    ds = _make_ds_sv(n_pings=20, start="2016-06-27T00:00:00")

    out = utils.select_ping_time_range(
        ds, start="2016-07-07T00:00:00", end="2016-07-07T01:00:00",
        allow_empty=True,
    )

    assert out is None


def test_allow_empty_still_returns_the_slice_when_the_window_hits():
    ds = _make_ds_sv(n_pings=60, start="2016-06-27T00:00:00")

    out = utils.select_ping_time_range(
        ds, start="2016-06-27T00:00:10", end="2016-06-27T00:00:19",
        allow_empty=True,
    )

    assert out is not None
    assert out.sizes["ping_time"] == 10


def test_allow_empty_defaults_off():
    """A merged-store recipe must keep failing on a window that selects nothing."""
    ds = _make_ds_sv(n_pings=20, start="2016-06-27T00:00:00")

    with pytest.raises(ValueError, match="selects no pings"):
        utils.select_ping_time_range(
            ds, start="2016-07-07T00:00:00", end="2016-07-07T01:00:00"
        )


def test_a_mapped_window_collects_to_only_the_overlapping_files():
    """The whole point: fan out over the survey, fan in on what the window hits."""
    per_file = [
        _make_ds_sv(n_pings=20, start=f"2016-06-27T0{hour}:00:00")
        for hour in range(6)
    ]
    window = {"start": "2016-06-27T02:00:00", "end": "2016-06-27T03:00:19"}

    selected = [
        utils.select_ping_time_range(ds, window=window, allow_empty=True)
        for ds in per_file
    ]

    assert sum(s is None for s in selected) == 4, "non-overlapping files drop out"
    merged = utils.concat_datasets(selected, dim="ping_time")
    assert merged.sizes["ping_time"] == 40


# ---------------------------------------------------------------------------
# dim: windowing a binned product
# ---------------------------------------------------------------------------
#
# compute_per_cell_statistics stores its cells on cell_ping_time, holding each
# bin's left edge as a datetime. Windowing that to a dive needs the same slice
# against a differently named coordinate.


def _ds_cells(n_cells=12, start="2016-06-27T00:00:00", step_s=10):
    cell_ping_time = np.datetime64(start) + np.arange(
        0, n_cells * step_s, step_s, dtype="timedelta64[s]"
    )
    return xr.Dataset(
        {"cell_cv": (("channel", "cell_ping_time", "cell_echo_range"),
                     np.ones((1, n_cells, 4)))},
        coords={
            "channel": ["ch0"],
            "cell_ping_time": cell_ping_time,
            "cell_echo_range": np.arange(4) * 2.0,
        },
    )


def test_dim_windows_a_cell_grid():
    ds = _ds_cells(n_cells=12)

    out = utils.select_ping_time_range(
        ds, start="2016-06-27T00:00:20", end="2016-06-27T00:00:49",
        dim="cell_ping_time",
    )

    assert out.sizes["cell_ping_time"] == 3


def test_dim_combines_with_allow_empty():
    ds = _ds_cells(n_cells=12)

    out = utils.select_ping_time_range(
        ds, start="2016-07-07T00:00:00", end="2016-07-07T01:00:00",
        dim="cell_ping_time", allow_empty=True,
    )

    assert out is None


def test_a_missing_dim_is_an_error_not_a_silent_pass_through():
    """Naming the wrong coordinate must not quietly return everything."""
    ds = _ds_cells(n_cells=4)

    with pytest.raises(ValueError, match="no 'ping_time' dimension"):
        utils.select_ping_time_range(
            ds, start="2016-06-27T00:00:00", end="2016-06-27T00:00:20"
        )


# ---------------------------------------------------------------------------
# windows: the union of several windows in one call
# ---------------------------------------------------------------------------


def _w(start_s, end_s, label=None):
    w = {"start": f"2024-10-15T00:00:{start_s:02d}", "end": f"2024-10-15T00:00:{end_s:02d}"}
    if label:
        w["label"] = label
    return w


def test_union_of_windows_keeps_pings_from_each_in_time_order():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(ds, windows=[_w(40, 44), _w(10, 12)])
    seconds = out["ping_time"].values.astype("datetime64[s]").astype(int) % 60
    assert list(seconds) == [10, 11, 12, 40, 41, 42, 43, 44]


def test_union_of_overlapping_windows_keeps_each_ping_once():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(ds, windows=[_w(10, 20), _w(15, 25)])
    assert out.sizes["ping_time"] == 16
    assert not out.indexes["ping_time"].has_duplicates
    assert out.indexes["ping_time"].is_monotonic_increasing


def test_union_skips_windows_that_miss_and_returns_none_when_all_miss():
    ds = _make_ds_sv(n_pings=30)
    out = utils.select_ping_time_range(ds, windows=[_w(50, 55), _w(5, 6)])
    assert out.sizes["ping_time"] == 2
    assert utils.select_ping_time_range(ds, windows=[_w(50, 55)], allow_empty=True) is None
    with pytest.raises(ValueError, match="none of the 1 windows"):
        utils.select_ping_time_range(ds, windows=[_w(50, 55)])


def test_union_of_windows_is_lazy_on_dask_input():
    dask = pytest.importorskip("dask")
    ds = _make_ds_sv(n_pings=100).chunk({"ping_time": 25})
    out = utils.select_ping_time_range(ds, windows=[_w(10, 12), _w(40, 42)])
    assert dask.is_dask_collection(out["Sv"].data)
    assert out.sizes["ping_time"] == 6


def test_windows_is_exclusive_with_the_single_window_forms():
    ds = _make_ds_sv(n_pings=30)
    with pytest.raises(ValueError, match="windows alone"):
        utils.select_ping_time_range(ds, windows=[_w(1, 2)], window=_w(3, 4))
    with pytest.raises(ValueError, match="windows alone"):
        utils.select_ping_time_range(ds, windows=[_w(1, 2)], start="2024-10-15T00:00:03")


def test_empty_windows_list_means_not_given():
    """The op spec defaults windows to [], which must not shadow start/end."""
    ds = _make_ds_sv(n_pings=30)
    out = utils.select_ping_time_range(
        ds, windows=[], start="2024-10-15T00:00:03", end="2024-10-15T00:00:05"
    )
    assert out.sizes["ping_time"] == 3


# ---------------------------------------------------------------------------
# snap_to_bin: widening a window to whole bins ahead of time binning
# ---------------------------------------------------------------------------


def test_snap_to_bin_widens_both_ends_to_whole_bins():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:13", end="2024-10-15T00:00:32", snap_to_bin="10s"
    )
    assert str(out["ping_time"].values[0]).startswith("2024-10-15T00:00:10")
    assert str(out["ping_time"].values[-1]).startswith("2024-10-15T00:00:39")


def test_snap_to_bin_leaves_out_the_next_bins_left_edge():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:10", end="2024-10-15T00:00:30", snap_to_bin="10s"
    )
    # An end on a bin edge belongs to the bin that starts there.
    assert out.sizes["ping_time"] == 30
    assert str(out["ping_time"].values[-1]).startswith("2024-10-15T00:00:39")


def test_snap_to_bin_keeps_a_bin_the_exact_window_would_leave_empty():
    """Pings every 4 s: a window ending 1 s into a bin holds none of its pings."""
    ds = _make_ds_sv(n_pings=100).isel(ping_time=slice(2, None, 4))
    bounds = dict(start="2024-10-15T00:00:20", end="2024-10-15T00:00:41")

    exact = utils.select_ping_time_range(ds, **bounds)
    snapped = utils.select_ping_time_range(ds, snap_to_bin="10s", **bounds)

    def last_bin(out):
        return out["ping_time"].to_index().floor("10s")[-1].second

    assert last_bin(exact) == 30
    assert last_bin(snapped) == 40


def test_snap_to_bin_applies_to_every_window_of_a_union():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(
        ds,
        windows=[
            {"start": "2024-10-15T00:00:13", "end": "2024-10-15T00:00:17"},
            {"start": "2024-10-15T00:00:55", "end": "2024-10-15T00:01:02"},
        ],
        snap_to_bin="10s",
    )
    seconds = out["ping_time"].to_index()
    assert out.sizes["ping_time"] == 10 + 20
    assert str(seconds[0].time()) == "00:00:10" and str(seconds[-1].time()) == "00:01:09"


def test_snap_to_bin_none_changes_nothing():
    ds = _make_ds_sv(n_pings=100)
    bounds = dict(start="2024-10-15T00:00:13", end="2024-10-15T00:00:32")
    assert utils.select_ping_time_range(ds, **bounds).sizes["ping_time"] == 20


def _span(ds, dim="ping_time"):
    values = ds[dim].values
    return {dim: [str(values[0]), str(values[-1])]}


# ---------------------------------------------------------------------------
# pad: extra pings past each end for a windowed operation downstream
# ---------------------------------------------------------------------------


def test_pad_widens_both_ends():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:20", end="2024-10-15T00:00:39", pad="5s"
    )
    seconds = out["ping_time"].to_index()
    assert out.sizes["ping_time"] == 30
    assert str(seconds[0].time()) == "00:00:15"
    assert str(seconds[-1].time()) == "00:00:44"


def test_pad_leaves_an_open_bound_open():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(ds, end="2024-10-15T00:00:09", pad="5s")
    assert out.sizes["ping_time"] == 15


def test_pad_is_added_after_snapping():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(
        ds, start="2024-10-15T00:00:13", end="2024-10-15T00:00:32",
        snap_to_bin="10s", pad="2s",
    )
    seconds = out["ping_time"].to_index()
    assert str(seconds[0].time()) == "00:00:08"
    assert str(seconds[-1].time()) == "00:00:41"


def test_pad_applies_to_every_window_of_a_union():
    ds = _make_ds_sv(n_pings=100)
    out = utils.select_ping_time_range(
        ds,
        windows=[
            {"start": "2024-10-15T00:00:10", "end": "2024-10-15T00:00:19"},
            {"start": "2024-10-15T00:01:00", "end": "2024-10-15T00:01:09"},
        ],
        pad="2s",
    )
    assert out.sizes["ping_time"] == 14 + 14


def test_pad_brings_in_a_file_the_exact_window_misses():
    ds = _make_ds_sv(n_pings=20)
    kwargs = dict(start="2024-10-15T00:00:22", end="2024-10-15T00:01:00",
                  allow_empty=True)
    assert utils.select_ping_time_range(ds, **kwargs) is None
    assert utils.ping_time_selection_is_empty(_span(ds), **kwargs)

    padded = utils.select_ping_time_range(ds, pad="5s", **kwargs)
    assert padded.sizes["ping_time"] == 3
    assert not utils.ping_time_selection_is_empty(_span(ds), pad="5s", **kwargs)


def test_negative_pad_raises():
    ds = _make_ds_sv(n_pings=100)
    with pytest.raises(ValueError, match="pad must not be negative"):
        utils.select_ping_time_range(ds, start="2024-10-15T00:00:20", pad="-5s")


# ---------------------------------------------------------------------------
# ping_time_selection_is_empty: deciding a miss from the time span alone
# ---------------------------------------------------------------------------
#
# A runner uses this to skip opening a stored dataset that every window misses.
# A wrong True would silently drop data, so True must imply the op returns None.


def test_a_window_past_the_span_is_empty():
    ds = _make_ds_sv(n_pings=20)
    kwargs = dict(start="2024-10-15T00:01:00", end="2024-10-15T00:02:00",
                  allow_empty=True)
    assert utils.ping_time_selection_is_empty(_span(ds), **kwargs)
    assert utils.select_ping_time_range(ds, **kwargs) is None


def test_bounds_one_nanosecond_from_the_span_follow_the_op():
    ds = _make_ds_sv(n_pings=20)
    first, last = ds["ping_time"].values[[0, -1]]
    one_ns = np.timedelta64(1, "ns")
    cases = [
        dict(end=str(first - one_ns)),
        dict(end=str(first)),
        dict(start=str(last)),
        dict(start=str(last + one_ns)),
    ]
    for bounds in cases:
        predicted = utils.ping_time_selection_is_empty(
            _span(ds), allow_empty=True, **bounds
        )
        actual = utils.select_ping_time_range(ds, allow_empty=True, **bounds) is None
        assert predicted == actual, bounds


def test_a_window_between_two_pings_is_left_to_the_op():
    """Inside the span the answer depends on the pings, which the span lacks."""
    ds = _make_ds_sv(n_pings=20).isel(ping_time=[0, 19])
    kwargs = dict(start="2024-10-15T00:00:05", end="2024-10-15T00:00:06",
                  allow_empty=True)
    assert utils.select_ping_time_range(ds, **kwargs) is None
    assert not utils.ping_time_selection_is_empty(_span(ds), **kwargs)


def test_without_allow_empty_the_op_must_run_to_raise():
    ds = _make_ds_sv(n_pings=20)
    assert not utils.ping_time_selection_is_empty(
        _span(ds), start="2024-10-20T00:00:00", end="2024-10-20T01:00:00"
    )


def test_every_window_must_miss():
    ds = _make_ds_sv(n_pings=30)
    assert utils.ping_time_selection_is_empty(
        _span(ds), windows=[_w(40, 45), _w(50, 55)], allow_empty=True
    )
    assert not utils.ping_time_selection_is_empty(
        _span(ds), windows=[_w(50, 55), _w(5, 6)], allow_empty=True
    )


def test_arguments_the_op_rejects_are_left_to_the_op():
    span = _span(_make_ds_sv(n_pings=20))
    far = {"start": "2024-10-20T00:00:00", "end": "2024-10-20T01:00:00"}
    rejected = [
        dict(windows=[far, {"label": "no bounds"}]),
        dict(windows=[far, "not a mapping"]),
        dict(windows=[far, {"start": "2024-10-21", "end": "2024-10-20"}]),
        dict(windows=[far], start="2024-10-20T00:00:00"),
        dict(window=far, start="2024-10-20T00:00:00"),
        dict(window="not a mapping"),
        dict(start="2024-10-21", end="2024-10-20"),
        dict(),
        dict(windows=[far], snap_to_bin="not a width"),
    ]
    for kwargs in rejected:
        empty = utils.ping_time_selection_is_empty(span, allow_empty=True, **kwargs)
        assert not empty, kwargs


def test_a_missing_or_malformed_span_is_left_to_the_op():
    far = dict(start="2024-10-20T00:00:00", allow_empty=True)
    assert not utils.ping_time_selection_is_empty({}, **far)
    bad = {"ping_time": ["bad", "worse"]}
    assert not utils.ping_time_selection_is_empty(bad, **far)
    assert not utils.ping_time_selection_is_empty(
        {"ping_time": ["2024-10-15T00:00:10", "2024-10-15T00:00:00"]}, **far
    )
    assert not utils.ping_time_selection_is_empty(
        {"cell_ping_time": ["2024-10-15T00:00:00", "2024-10-15T00:00:10"]}, **far
    )


def test_the_dim_argument_picks_the_span():
    ds = _ds_cells(n_cells=12)
    kwargs = dict(start="2016-07-07T00:00:00", end="2016-07-07T01:00:00",
                  dim="cell_ping_time", allow_empty=True)
    assert utils.ping_time_selection_is_empty(_span(ds, "cell_ping_time"), **kwargs)


def test_partial_string_bounds_cover_their_whole_period():
    """An end of "2024-10-15" reaches the end of that day, as in .sel."""
    ds = _make_ds_sv(n_pings=20, start="2024-10-15T23:59:50")
    kwargs = dict(start="2024-10-14", end="2024-10-15", allow_empty=True)
    assert utils.select_ping_time_range(ds, **kwargs) is not None
    assert not utils.ping_time_selection_is_empty(_span(ds), **kwargs)


def test_seeded_parity_with_the_op():
    """Random spans, cadences and windows: True must always mean None."""
    rng = np.random.default_rng(20261118)
    base = np.datetime64("2024-10-15T00:00:00", "ns")
    trues = 0
    for _ in range(400):
        n = int(rng.integers(1, 40))
        step = int(rng.integers(1, 5))
        offset = int(rng.integers(0, 300))
        first = base + np.timedelta64(offset, "s")
        times = first + np.arange(n) * np.timedelta64(step, "s")
        ds = xr.Dataset(
            {"Sv": (("ping_time",), np.ones(n))}, coords={"ping_time": times}
        )
        windows = []
        for _ in range(int(rng.integers(1, 4))):
            a = int(rng.integers(-60, 500))
            b = a + int(rng.integers(0, 60))
            jitter = np.timedelta64(int(rng.integers(0, 1000)), "ms")
            windows.append({
                "start": str(base + np.timedelta64(a, "s") + jitter),
                "end": str(base + np.timedelta64(b, "s")),
            })
        snap = rng.choice([None, "5s", "10s"])
        pad = rng.choice([None, "3s", "30s"])
        kwargs = dict(windows=windows, allow_empty=True, snap_to_bin=snap, pad=pad)
        if utils.ping_time_selection_is_empty(_span(ds), **kwargs):
            trues += 1
            assert utils.select_ping_time_range(ds, **kwargs) is None, kwargs
    assert trues > 50, "the check should be exercised, not vacuous"


# A string end names a whole period, with pad and snap_to_bin as without.
# Each of these names one whose last instant is just before midnight.
_PERIOD_ENDS = [
    "2024-10-15",
    "2024-10-15T23",
    "2024-10-15T23:59",
    "2024-10-15T23:59:59",
    "2024-10-15T23:59:59.9",
]


def _make_ds_around_midnight():
    """Pings every 250 ms from 20 s before midnight to 20 s after it."""
    ping_time = (
        np.datetime64("2024-10-15T23:59:40", "ns")
        + np.arange(160) * np.timedelta64(250, "ms")
    )
    return xr.Dataset(
        {"Sv": (("ping_time",), np.ones(ping_time.size))},
        coords={"ping_time": ping_time},
    )


def _last_time(out):
    return str(out["ping_time"].to_index()[-1].time())


@pytest.mark.parametrize("end", _PERIOD_ENDS)
@pytest.mark.parametrize("widen", [
    dict(pad="5s"),
    dict(snap_to_bin="10s"),
    dict(snap_to_bin="10s", pad="5s"),
])
def test_a_widened_selection_keeps_every_ping_of_the_exact_one(end, widen):
    ds = _make_ds_around_midnight()
    start = "2024-10-14"
    exact = utils.select_ping_time_range(ds, start=start, end=end)
    wider = utils.select_ping_time_range(ds, start=start, end=end, **widen)

    assert _last_time(exact) == "23:59:59.750000"
    assert np.isin(exact["ping_time"].values, wider["ping_time"].values).all()
    expected_last = "00:00:04.750000" if "pad" in widen else "23:59:59.750000"
    assert _last_time(wider) == expected_last


@pytest.mark.parametrize("end", _PERIOD_ENDS)
def test_a_zero_pad_selects_what_no_pad_selects(end):
    ds = _make_ds_around_midnight()
    start = "2024-10-14"
    exact = utils.select_ping_time_range(ds, start=start, end=end)
    padded = utils.select_ping_time_range(ds, start=start, end=end, pad="0s")
    xr.testing.assert_identical(padded, exact)


@pytest.mark.parametrize("end", _PERIOD_ENDS)
@pytest.mark.parametrize("widen", [
    dict(pad="0s"), dict(pad="5s"), dict(snap_to_bin="10s"),
])
def test_the_span_check_follows_a_partial_string_end(end, widen):
    ds = _make_ds_around_midnight()
    kwargs = dict(start="2024-10-14", end=end, allow_empty=True, **widen)

    inside = ds.sel(ping_time=slice("2024-10-15T23:59:59.5", "2024-10-15T23:59:59.9"))
    assert inside.sizes["ping_time"] == 2
    assert utils.select_ping_time_range(inside, **kwargs).sizes["ping_time"] == 2
    assert not utils.ping_time_selection_is_empty(_span(inside), **kwargs)

    after = ds.sel(ping_time=slice("2024-10-16T00:00:06", None))
    assert utils.select_ping_time_range(after, **kwargs) is None
    assert utils.ping_time_selection_is_empty(_span(after), **kwargs)


@pytest.mark.parametrize("end", [
    np.datetime64("2024-10-15T23:59:59"),
    pd.Timestamp("2024-10-15T23:59:59"),
])
def test_a_datetime_end_is_an_instant_not_a_period(end):
    ds = _make_ds_around_midnight()
    start = "2024-10-14"
    exact = utils.select_ping_time_range(ds, start=start, end=end)
    assert _last_time(exact) == "23:59:59"

    unpadded = utils.select_ping_time_range(ds, start=start, end=end, pad="0s")
    xr.testing.assert_identical(unpadded, exact)
    padded = utils.select_ping_time_range(ds, start=start, end=end, pad="5s")
    assert _last_time(padded) == "00:00:04"
    snapped = utils.select_ping_time_range(ds, start=start, end=end, snap_to_bin="10s")
    assert _last_time(snapped) == "23:59:59.750000"


@pytest.mark.parametrize("widen", [dict(pad="5s"), dict(snap_to_bin="10s")])
def test_a_timezone_aware_end_is_still_refused_on_a_naive_index(widen):
    ds = _make_ds_sv(n_pings=100)
    with pytest.raises(TypeError, match="tz-naive and tz-aware"):
        utils.select_ping_time_range(ds, end="2024-10-15T00:00:39Z", **widen)
