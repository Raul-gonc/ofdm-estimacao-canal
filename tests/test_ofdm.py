import numpy as np

from src import modulacao, ofdm


def test_posicoes_pilotos():
    pos = ofdm.posicoes_pilotos(256, 9)
    assert len(pos) == 9 and pos[0] == 0 and pos[-1] == 255
    assert np.all(np.diff(pos[:-1]) == 32)


def test_ifft_fft_com_cp_recupera_simbolo():
    rng = np.random.default_rng(2)
    K, G = 256, 64
    pos = ofdm.posicoes_pilotos(K, 9)
    bits = rng.integers(0, 2, 5 * (K - 9) * 4)
    X = ofdm.montar_simbolos(modulacao.mapear(bits, 16), K, pos, ofdm.valor_piloto(16))
    Y = ofdm.demodular(ofdm.modular(X, G), K, G)
    assert np.allclose(X, Y)
    assert np.array_equal(modulacao.demapear(ofdm.extrair_dados(Y, pos), 16), bits)


def test_potencia_preservada():
    rng = np.random.default_rng(3)
    X = (rng.standard_normal((50, 256)) + 1j * rng.standard_normal((50, 256))) / np.sqrt(2)
    x = ofdm.modular(X, 64)
    assert abs(np.mean(np.abs(x) ** 2) - 1) < 0.05
