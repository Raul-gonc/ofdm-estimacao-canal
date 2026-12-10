"""BER teórica do M-QAM quadrado em AWGN (aproximação com Gray)."""
import numpy as np
from scipy.special import erfc


def q_func(x):
    """Função Q: probabilidade da cauda da gaussiana padrão."""
    return 0.5 * erfc(x / np.sqrt(2))


def ber_qam(M, ebn0_db):
    """Pb ≈ 2(1-1/L)/log2(L) · Q( sqrt(3 log2(L)/(L²-1) · 2 Eb/N0) ), L = sqrt(M)."""
    L = np.sqrt(M)
    ebn0 = 10 ** (np.asarray(ebn0_db, dtype=float) / 10)
    arg = np.sqrt(3 * np.log2(L) / (L ** 2 - 1) * 2 * ebn0)
    return 2 * (1 - 1 / L) / np.log2(L) * q_func(arg)
