"""create_seafloor_mask with a line that covers more pings than the data."""

import numpy as np
import pytest
import xarray as xr

from aa_si_utils.utils import create_seafloor_mask


def _pings(n, start=0):
    first = np.datetime64("2016-08-15T18:00:00", "ns")
    return first + (np.arange(n) + start) * np.timedelta64(8, "s")


def _sv(pings):
    depth = np.broadcast_to(np.arange(5) * 10.0, (1, len(pings), 5))
    return xr.Dataset(
        {"depth": (("channel", "ping_time", "range_sample"), depth.copy())},
        coords={"channel": ["38"], "ping_time": pings},
    )


def _line(pings):
    values = 10.0 * np.arange(1, len(pings) + 1)
    return xr.DataArray(values, dims="ping_time", coords={"ping_time": pings})


def test_a_whole_file_line_serves_a_window_of_it():
    line = _line(_pings(4))
    whole = create_seafloor_mask(_sv(_pings(4)), line)

    window = create_seafloor_mask(_sv(_pings(2, start=1)), line)

    xr.testing.assert_equal(window, whole.isel(ping_time=slice(1, 3)))


def test_a_line_missing_a_ping_is_still_refused():
    with pytest.raises(ValueError, match="must match ds_Sv ping_time exactly"):
        create_seafloor_mask(_sv(_pings(3, start=2)), _line(_pings(4)))
