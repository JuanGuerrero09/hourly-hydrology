"""Métricas hidrológicas de evaluación sobre el periodo Test (EXPERIMENTS.md).

Métricas incluidas:
- NSE (Nash-Sutcliffe Efficiency)
- KGE (Kling-Gupta Efficiency, desglosado en kge, r, alpha, beta)
- FHV (sesgo porcentual en el top 2% de caudales máximos, Yilmaz et al. 2008)
- FLV (sesgo porcentual en el bottom 30% de caudales bajos, en escala log)
- delta_t_peak (desfase temporal del pico máximo, en pasos/horas para Bloque 2)

Todas las funciones aceptan arrays 1D de NumPy y filtran automáticamente pasos con NaN.
"""

import numpy as np


def _valid_pair(y_obs: np.ndarray, y_sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convierte a float64 1D y descarta pasos donde y_obs o y_sim sean NaN."""
    obs = np.asarray(y_obs, dtype=np.float64).ravel()
    sim = np.asarray(y_sim, dtype=np.float64).ravel()
    assert obs.shape == sim.shape, f"Formas incompatibles: {obs.shape} vs {sim.shape}"
    mask = np.isfinite(obs) & np.isfinite(sim)
    return obs[mask], sim[mask]


def nse(y_obs: np.ndarray, y_sim: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency en (-inf, 1]. Devuelve NaN si la varianza observada es 0."""
    obs, sim = _valid_pair(y_obs, y_sim)
    if len(obs) == 0:
        return float("nan")
    denom = float(np.sum((obs - obs.mean()) ** 2))
    if denom == 0.0:
        return float("nan")
    return float(1.0 - np.sum((sim - obs) ** 2) / denom)


def kge(y_obs: np.ndarray, y_sim: np.ndarray) -> dict[str, float]:
    """Kling-Gupta Efficiency (Gupta et al., 2009) desglosado en kge, r, alpha y beta."""
    obs, sim = _valid_pair(y_obs, y_sim)
    if (
        len(obs) < 2
        or obs.std() == 0.0
        or sim.std() == 0.0
        or obs.mean() == 0.0
    ):
        return {
            "kge": float("nan"),
            "r": float("nan"),
            "alpha": float("nan"),
            "beta": float("nan"),
        }

    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = float(sim.std() / obs.std())
    beta = float(sim.mean() / obs.mean())
    val = float(
        1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    )
    return {"kge": val, "r": r, "alpha": alpha, "beta": beta}


def fhv(y_obs: np.ndarray, y_sim: np.ndarray, top_frac: float = 0.02) -> float:
    """Sesgo porcentual en el top 2% de caudales máximos (curva de duración de caudales).

    Valor 0.0 = sin sesgo; negativo = subestima crecidas; positivo = sobrestima crecidas.
    """
    obs, sim = _valid_pair(y_obs, y_sim)
    if len(obs) == 0:
        return float("nan")
    s_obs = np.sort(obs)[::-1]
    s_sim = np.sort(sim)[::-1]
    k = max(1, int(np.ceil(len(obs) * top_frac)))
    obs_top = s_obs[:k]
    sim_top = s_sim[:k]
    if obs_top.sum() == 0.0:
        return float("nan")
    return float(100.0 * (sim_top.sum() - obs_top.sum()) / obs_top.sum())


def flv(
    y_obs: np.ndarray,
    y_sim: np.ndarray,
    bottom_frac: float = 0.30,
    eps: float = 1e-6,
) -> float:
    """Sesgo porcentual en el bottom 30% de caudales bajos (Yilmaz et al., 2008, en escala log)."""
    obs, sim = _valid_pair(y_obs, y_sim)
    if len(obs) == 0:
        return float("nan")
    # Ordenamos de menor a mayor (sin [::-1]) para tomar el bottom 30%
    k = max(1, int(np.ceil(len(obs) * bottom_frac)))
    obs_low = np.sort(obs)[:k]
    sim_low = np.sort(sim)[:k]

    log_obs = np.log(np.clip(obs_low, 0.0, None) + eps)
    log_sim = np.log(np.clip(sim_low, 0.0, None) + eps)
    obs_min = log_obs[0]
    sim_min = log_sim[0]

    denom = float(np.sum(log_obs - obs_min))
    if denom == 0.0:
        return float("nan")
    return float(-100.0 * (np.sum(log_sim - sim_min) - denom) / denom)


def delta_t_peak(y_obs: np.ndarray, y_sim: np.ndarray) -> float:
    """Desfase temporal entre el pico simulado y el pico observado: argmax(sim) - argmax(obs).

    Positivo = el pico simulado llega tarde; negativo = llega adelantado; 0 = exacto.
    """
    obs = np.asarray(y_obs, dtype=np.float64).ravel()
    sim = np.asarray(y_sim, dtype=np.float64).ravel()
    assert obs.shape == sim.shape, f"Formas incompatibles: {obs.shape} vs {sim.shape}"
    mask = np.isfinite(obs) & np.isfinite(sim)
    if not mask.any():
        return float("nan")

    # Reemplazamos inválidos por -inf para conservar el índice temporal real al hacer argmax
    obs_clean = np.where(mask, obs, -np.inf)
    sim_clean = np.where(mask, sim, -np.inf)
    return float(int(np.argmax(sim_clean)) - int(np.argmax(obs_clean)))
