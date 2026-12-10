"""Modelos de canal: AWGN e multipercurso (filtro FIR)."""
import numpy as np


def awgn(x, esn0_db, rng, potencia_sinal=1.0):
    """Soma ruído gaussiano complexo circular.

    Es/N0 é medido por amostra: N0 = Ps / 10^(Es/N0 / 10). Cada componente
    (real e imaginária) recebe variância N0/2. Como a FFT é unitária, o ruído
    tem variância N0 em cada subportadora, e Es = 1.
    """
    n0 = potencia_sinal / 10 ** (esn0_db / 10)
    ruido = np.sqrt(n0 / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return x + ruido


def gerar_canal(rng, atrasos=(0, 1, 2), decaimento=0.5):
    """Resposta ao impulso h com taps complexos (Rayleigh) nos atrasos dados.

    Perfil de potência exponencial: potência do tap ~ exp(-decaimento * atraso).
    Normalizado para sum |h|² = 1 (o canal não altera a potência média).
    """
    atrasos = np.asarray(atrasos)
    pot = np.exp(-decaimento * atrasos)
    h = np.zeros(atrasos.max() + 1, dtype=complex)
    ganhos = np.sqrt(pot / 2) * (rng.standard_normal(len(atrasos)) + 1j * rng.standard_normal(len(atrasos)))
    h[atrasos] = ganhos
    return h / np.sqrt(np.sum(np.abs(h) ** 2))


def multipercurso(x, h):
    """Convolução do sinal com h (mesmo comprimento de x; a cauda final é descartada)."""
    return np.convolve(x, h)[: len(x)]


def resposta_em_frequencia(h, K):
    """H_k = FFT de h com K pontos (canal "visto" por cada subportadora)."""
    return np.fft.fft(h, K)
