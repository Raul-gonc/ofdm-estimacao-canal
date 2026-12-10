"""Alocação de pilotos, IFFT/FFT e adição/remoção do prefixo cíclico.

A FFT/IFFT é unitária (fator 1/sqrt(K)), então a potência é preservada entre
os domínios do tempo e da frequência: com Es = 1 nas subportadoras, a potência
média das amostras no tempo também é 1.
"""
import numpy as np


def posicoes_pilotos(K=256, n_pilotos=9):
    """Pilotos comb type: espaçados uniformemente, incluindo a última subportadora.

    Com K=256 e 9 pilotos: 0, 32, ..., 224 e 255 (espaçamento K/8 = 32).
    """
    passo = K // (n_pilotos - 1)
    return np.concatenate([np.arange(0, K - 1, passo)[: n_pilotos - 1], [K - 1]])


def valor_piloto(M):
    """Piloto QPSK-like com energia igual à energia média da constelação.

    Es = 1 (constelação normalizada), logo |piloto|² = 1 e piloto = (1+1j)/sqrt(2).
    Sem normalizar (níveis ímpares) seria sqrt(Es/2)(1+1j), com Es = 2(M-1)/3.
    M é aceito apenas por clareza da interface: a constelação já é normalizada.
    """
    return (1 + 1j) / np.sqrt(2)


def montar_simbolos(dados, K, pos_pilotos, piloto):
    """dados (n_sym * n_dados) -> matriz (n_sym, K) com pilotos inseridos."""
    n_dados = K - len(pos_pilotos)
    dados = np.asarray(dados).reshape(-1, n_dados)
    X = np.zeros((dados.shape[0], K), dtype=complex)
    mascara = np.ones(K, dtype=bool)
    mascara[pos_pilotos] = False
    X[:, mascara] = dados
    X[:, pos_pilotos] = piloto
    return X


def extrair_dados(X, pos_pilotos):
    """Inverso de montar_simbolos: descarta os pilotos e achata os dados."""
    mascara = np.ones(X.shape[1], dtype=bool)
    mascara[pos_pilotos] = False
    return X[:, mascara].reshape(-1)


def modular(X, G):
    """(n_sym, K) no domínio da frequência -> sinal serial no tempo com CP de G amostras."""
    K = X.shape[1]
    x = np.fft.ifft(X, axis=1) * np.sqrt(K)
    x_cp = np.concatenate([x[:, K - G:], x], axis=1) if G > 0 else x
    return x_cp.reshape(-1)


def demodular(y, K, G):
    """Sinal serial recebido -> (n_sym, K) no domínio da frequência (remove CP e aplica FFT)."""
    y = np.asarray(y).reshape(-1, K + G)
    return np.fft.fft(y[:, G:], axis=1) / np.sqrt(K)
