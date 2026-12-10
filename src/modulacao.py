"""Mapeamento e demapeamento M-QAM quadrado com codificação Gray.

Convenção: os bits de cada símbolo são divididos ao meio. A primeira metade
define o nível do eixo I (parte real) e a segunda metade o nível do eixo Q
(parte imaginária). Em cada eixo os níveis são PAM com código Gray, então
símbolos vizinhos diferem em apenas 1 bit.

A constelação é normalizada para energia média por símbolo Es = 1.
"""
import numpy as np


def _bits_por_eixo(M):
    """Valida M (quadrado e potência de 4) e devolve bits por eixo."""
    k = int(np.log2(M))
    if 2 ** k != M or k % 2 != 0:
        raise ValueError("M deve ser 4, 16, 64, 256, ...")
    return k // 2


def fator_normalizacao(M):
    """Fator que divide os níveis {±1, ±3, ...} para obter Es = 1.

    Com níveis ímpares, Es = 2(M-1)/3, logo escala = sqrt(2(M-1)/3).
    """
    _bits_por_eixo(M)
    return np.sqrt(2 * (M - 1) / 3)


def _tabela_gray(n):
    """Tabela indexada pelos bits (como inteiro) -> nível PAM ímpar.

    O índice de nível v (0..L-1) tem código Gray g = v ^ (v >> 1);
    portanto tabela[g] = 2v - (L-1).
    """
    L = 2 ** n
    tabela = np.zeros(L)
    for v in range(L):
        tabela[v ^ (v >> 1)] = 2 * v - (L - 1)
    return tabela


def mapear(bits, M):
    """bits (0/1, tamanho múltiplo de log2 M) -> símbolos complexos com Es = 1."""
    n = _bits_por_eixo(M)
    bits = np.asarray(bits, dtype=np.int64).reshape(-1, 2 * n)
    pesos = 2 ** np.arange(n - 1, -1, -1)  # MSB primeiro
    idx_i = bits[:, :n] @ pesos
    idx_q = bits[:, n:] @ pesos
    tabela = _tabela_gray(n)
    return (tabela[idx_i] + 1j * tabela[idx_q]) / fator_normalizacao(M)


def demapear(simbolos, M):
    """Decisão rígida: símbolos complexos -> bits (vetor 1-D de 0/1)."""
    n = _bits_por_eixo(M)
    L = 2 ** n
    simbolos = np.asarray(simbolos) * fator_normalizacao(M)

    def eixo(x):
        v = np.clip(np.round((x + (L - 1)) / 2), 0, L - 1).astype(np.int64)
        g = v ^ (v >> 1)  # índice de nível -> código Gray
        return (g[:, None] >> np.arange(n - 1, -1, -1)) & 1

    bits = np.concatenate([eixo(simbolos.real), eixo(simbolos.imag)], axis=1)
    return bits.reshape(-1)
