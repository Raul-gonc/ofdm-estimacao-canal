"""Estimação de canal por pilotos (comb type), interpolação e equalização zero-forcing."""
import numpy as np
from scipy.interpolate import interp1d


def estimar_nos_pilotos(Y, pos_pilotos, piloto):
    """H_piloto = Y_piloto / X_piloto (estimativa LS nas subportadoras piloto)."""
    return Y[:, pos_pilotos] / piloto


def interpolar(H_p, pos_pilotos, K, metodo="linear"):
    """Interpola H das posições piloto para as K subportadoras.

    metodo: 'linear' ou 'cubica' (spline cúbica). Interpola ao longo da
    frequência, símbolo a símbolo (eixo -1), em valores complexos.
    """
    kind = {"linear": "linear", "cubica": "cubic"}[metodo]
    f = interp1d(pos_pilotos, H_p, kind=kind, axis=-1)
    return f(np.arange(K))


def covariancia_canal(K, atrasos, decaimento):
    """Correlação de H entre subportadoras, R[k,l] = sum_i p_i exp(-j2π(k-l)τ_i/K).

    p_i é o perfil de potência (exponencial, normalizado). Supõe o perfil
    conhecido pelo receptor (estimador "genie"), como em um LMMSE clássico.
    """
    atrasos = np.asarray(atrasos)
    pot = np.exp(-decaimento * atrasos)
    pot = pot / pot.sum()
    dif = np.arange(K)[:, None] - np.arange(K)[None, :]
    return (pot * np.exp(-2j * np.pi * dif[..., None] * atrasos / K)).sum(axis=-1)


def pesos_lmmse(pos_pilotos, K, atrasos, decaimento, var_ruido_piloto):
    """Matriz W (K x P) do estimador LMMSE: H_est = W @ H_p.

    W = R_hp (R_pp + σ² I)^-1, com σ² a variância do ruído em H_p = Y_p/X_p.
    Diferente da interpolação, também filtra o ruído dos pilotos.
    """
    R = covariancia_canal(K, atrasos, decaimento)
    Rpp = R[np.ix_(pos_pilotos, pos_pilotos)]
    Rhp = R[:, pos_pilotos]
    return Rhp @ np.linalg.inv(Rpp + var_ruido_piloto * np.eye(len(pos_pilotos)))


def equalizar_zf(Y, H):
    """Zero-forcing: X_est = Y / H."""
    return Y / H
