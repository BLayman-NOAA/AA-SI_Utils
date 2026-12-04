"""Tests for add_splitbeam_angle's check of the angle calibration parameters."""

import numpy as np
import pytest
import xarray as xr

from aa_si_utils import utils

CHANNELS = ["GPT 18 kHz", "GPT 38 kHz"]


def _ds_sv(**params):
    ds = xr.Dataset(
        {"Sv": (("channel", "ping_time"), np.zeros((2, 3)))},
        coords={"channel": CHANNELS, "ping_time": np.arange(3)},
    )
    for name in utils._ANGLE_PARAMS:
        values = params.get(name, [1.0, 2.0])
        ds[name] = ("channel", np.array(values, dtype=object if None in values else float))
    return ds


def test_a_parameter_missing_on_one_channel_is_named(monkeypatch):
    monkeypatch.setattr(utils.ep.consolidate, "add_splitbeam_angle", pytest.fail)
    ds = _ds_sv(angle_sensitivity_athwartship=[None, 18.0])

    with pytest.raises(ValueError, match="angle_sensitivity_athwartship has no value on channel.s. GPT 18 kHz,"):
        utils.add_splitbeam_angle(ds, echodata=None)


def test_a_parameter_missing_on_every_channel_names_them_all(monkeypatch):
    monkeypatch.setattr(utils.ep.consolidate, "add_splitbeam_angle", pytest.fail)
    ds = _ds_sv(angle_offset_alongship=[None, None])

    with pytest.raises(ValueError, match="GPT 18 kHz, GPT 38 kHz"):
        utils.add_splitbeam_angle(ds, echodata=None)


def test_complete_parameters_go_to_echopype_unchanged(monkeypatch):
    calls = []

    def fake(source_Sv, echodata, **kwargs):
        calls.append((source_Sv, echodata, kwargs))
        return source_Sv.assign(angle_alongship=source_Sv["Sv"])

    monkeypatch.setattr(utils.ep.consolidate, "add_splitbeam_angle", fake)
    ds = _ds_sv()

    out = utils.add_splitbeam_angle(ds, "ed", waveform_mode="BB", encode_mode="complex")

    assert "angle_alongship" in out
    assert calls[0][0] is ds and calls[0][1] == "ed"
    assert calls[0][2] == {
        "waveform_mode": "BB",
        "encode_mode": "complex",
        "pulse_compression": False,
        "to_disk": False,
        "drop_last_hanning_zero": False,
    }


def test_nan_on_a_channel_is_left_to_echopype(monkeypatch):
    monkeypatch.setattr(
        utils.ep.consolidate, "add_splitbeam_angle", lambda ds, ed, **_: ds
    )
    ds = _ds_sv(angle_sensitivity_athwartship=[np.nan, 18.0])

    assert utils.add_splitbeam_angle(ds, None) is ds


def test_a_missing_parameter_variable_is_left_to_echopype(monkeypatch):
    monkeypatch.setattr(
        utils.ep.consolidate, "add_splitbeam_angle", lambda ds, ed, **_: ds
    )
    ds = _ds_sv().drop_vars("angle_offset_alongship")

    assert utils.add_splitbeam_angle(ds, None) is ds
