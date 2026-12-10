import numpy as np
import pytest

from src import modulacao


@pytest.mark.parametrize("M", [4, 16, 64])
def test_ida_e_volta_sem_ruido(M):
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 6000 * int(np.log2(M)) // 6 * 6)
    assert np.array_equal(modulacao.demapear(modulacao.mapear(bits, M), M), bits)


@pytest.mark.parametrize("M", [4, 16, 64])
def test_energia_media_unitaria(M):
    k = int(np.log2(M))
    bits = ((np.arange(M)[:, None] >> np.arange(k - 1, -1, -1)) & 1).reshape(-1)
    s = modulacao.mapear(bits, M)
    assert np.mean(np.abs(s) ** 2) == pytest.approx(1.0)


@pytest.mark.parametrize("M", [16, 64])
def test_gray_vizinhos_diferem_em_um_bit(M):
    k = int(np.log2(M))
    bits = ((np.arange(M)[:, None] >> np.arange(k - 1, -1, -1)) & 1)
    s = modulacao.mapear(bits.reshape(-1), M)
    d_min = np.min(np.abs(s[:, None] - s[None, :])[~np.eye(M, dtype=bool)])
    for i in range(M):
        for j in range(M):
            if i != j and abs(s[i] - s[j]) < d_min * 1.01:
                assert np.sum(bits[i] != bits[j]) == 1
