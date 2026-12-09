"""Pruebas unitarias para las métricas hidrológicas de metrics.py."""

import numpy as np
import pytest

from hourly_hydrology.metrics import delta_t_peak, fhv, flv, kge, nse


def test_perfect_predictions_all_metrics() -> None:
    obs = np.linspace(0.5, 10.0, 200)
    sim = obs.copy()

    assert nse(obs, sim) == pytest.approx(1.0)
    res = kge(obs, sim)
    assert res["kge"] == pytest.approx(1.0)
    assert res["r"] == pytest.approx(1.0)
    assert res["alpha"] == pytest.approx(1.0)
    assert res["beta"] == pytest.approx(1.0)
    assert fhv(obs, sim) == pytest.approx(0.0)
    assert flv(obs, sim) == pytest.approx(0.0)
    assert delta_t_peak(obs, sim) == pytest.approx(0.0)


def test_nse_mean_baseline_is_zero_and_ignores_nans() -> None:
    obs = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    sim = np.array([2.5, 2.5, 999.0, 2.5, 2.5])  # media exacta de [1, 2, 3, 4]
    assert nse(obs, sim) == pytest.approx(0.0)


def test_kge_detects_volume_bias() -> None:
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    sim = obs * 0.7  # timing perfecto (r=1), pero 30% menos volumen y variabilidad
    res = kge(obs, sim)
    assert res["r"] == pytest.approx(1.0)
    assert res["alpha"] == pytest.approx(0.7)
    assert res["beta"] == pytest.approx(0.7)
    expected_kge = 1.0 - np.sqrt(0.0 + (0.7 - 1.0) ** 2 + (0.7 - 1.0) ** 2)
    assert res["kge"] == pytest.approx(expected_kge)


def test_fhv_underestimation_is_negative() -> None:
    obs = np.arange(1.0, 101.0)
    sim = obs * 0.8  # -20% uniforme en toda la curva de duración (incluyendo el top 2%)
    assert fhv(obs, sim, top_frac=0.02) == pytest.approx(-20.0)


def test_delta_t_peak_positive_when_late_and_preserves_index_with_nans() -> None:
    obs = np.array([0.5, 1.0, np.nan, 5.0, 2.0, 1.0, 0.5])  # pico en índice 3
    sim = np.array([0.5, 1.0, 1.0,    2.0, 2.0, 5.0, 0.5])  # pico en índice 5 (+2 pasos tarde)
    assert delta_t_peak(obs, sim) == pytest.approx(2.0)
