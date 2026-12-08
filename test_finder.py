import numpy as np
import pytest
from finder import (
    clean_flux,
    find_transits,
    planet_radius_ratio,
    synthetic_light_curve,
)


def test_clean_flux_removes_nan():
    time = np.arange(1000, dtype=float)
    flux = np.ones(1000)
    flux[5] = np.nan
    t, f = clean_flux(time, flux)
    assert len(t) == 999
    assert np.all(np.isfinite(f))


def test_clean_flux_normalizes():
    time = np.arange(1000, dtype=float)
    flux = np.full(1000, 500.0)
    _, f = clean_flux(time, flux)
    assert np.allclose(f, 1.0)


def test_finds_known_period():
    time, flux = synthetic_light_curve(period=3.0, depth=0.01)
    found = find_transits(time, flux, max_period=10.0)
    assert found["period"] == pytest.approx(3.0, abs=0.05)


def test_finds_known_depth():
    time, flux = synthetic_light_curve(period=4.0, depth=0.02)
    found = find_transits(time, flux, max_period=10.0)
    assert found["depth"] == pytest.approx(0.02, rel=0.2)


def test_radius_ratio():
    assert planet_radius_ratio(0.01) == pytest.approx(0.1)


def test_negative_depth_raises():
    with pytest.raises(ValueError):
        planet_radius_ratio(-0.1)


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        find_transits(np.arange(10.0), np.ones(10))