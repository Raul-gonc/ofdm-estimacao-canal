"""Laço Monte Carlo de BER x SNR.

Cenários:
  'awgn'          : só ruído, sem equalização;
  'multi_sem_eq'  : multipercurso + ruído, sem equalização;
  'multi_zf_ideal': multipercurso + ZF com H perfeitamente conhecido (limite);
  'multi_zf_est'  : multipercurso + ZF com H estimado por pilotos (interpolação);
  'multi_lmmse_est': multipercurso + ZF com H estimado por pilotos via LMMSE.

SNR de entrada é Eb/N0 por bit de dado (não conta CP nem pilotos).
Es/N0 = Eb/N0 · log2(M). O canal é constante dentro de um "quadro" de
n_sim_quadro símbolos OFDM e independente entre quadros (block fading).
"""
import numpy as np

from . import canal, estimacao, modulacao, ofdm

CENARIOS = ("awgn", "multi_sem_eq", "multi_zf_ideal", "multi_zf_est", "multi_lmmse_est")


def simular_ber(cenario, M, ebn0_db, n_bits=2 ** 18, K=256, G=64, n_pilotos=9,
                n_sim_quadro=2, interp="linear", atrasos=(0, 1, 2), decaimento=0.5, seed=0):
    """BER de um cenário para uma lista de Eb/N0 (dB). Devolve array do mesmo tamanho."""
    if cenario not in CENARIOS:
        raise ValueError(f"cenário inválido: {cenario}")
    rng = np.random.default_rng(seed)
    k = int(np.log2(M))
    pos = ofdm.posicoes_pilotos(K, n_pilotos)
    piloto = ofdm.valor_piloto(M)
    n_dados = K - len(pos)
    bits_por_quadro = n_sim_quadro * n_dados * k
    n_quadros = max(1, n_bits // bits_por_quadro)

    bers = []
    for ebn0 in np.atleast_1d(ebn0_db):
        esn0 = ebn0 + 10 * np.log10(k)
        erros = 0
        W = None
        if cenario == "multi_lmmse_est":
            n0 = 10 ** (-esn0 / 10)
            W = estimacao.pesos_lmmse(pos, K, atrasos, decaimento, n0 / abs(piloto) ** 2)
        for _ in range(n_quadros):
            bits = rng.integers(0, 2, bits_por_quadro)
            X = ofdm.montar_simbolos(modulacao.mapear(bits, M), K, pos, piloto)
            x = ofdm.modular(X, G)
            if cenario == "awgn":
                H = np.ones(K)
                y = x
            else:
                h = canal.gerar_canal(rng, atrasos, decaimento)
                H = canal.resposta_em_frequencia(h, K)
                y = canal.multipercurso(x, h)
            y = canal.awgn(y, esn0, rng)
            Y = ofdm.demodular(y, K, G)
            if cenario == "multi_zf_ideal":
                Y = estimacao.equalizar_zf(Y, H)
            elif cenario in ("multi_zf_est", "multi_lmmse_est"):
                H_p = estimacao.estimar_nos_pilotos(Y, pos, piloto)
                if W is not None:
                    H_est = H_p @ W.T
                else:
                    H_est = estimacao.interpolar(H_p, pos, K, interp)
                Y = estimacao.equalizar_zf(Y, H_est)
            bits_rx = modulacao.demapear(ofdm.extrair_dados(Y, pos), M)
            erros += np.count_nonzero(bits_rx != bits)
        bers.append(erros / (n_quadros * bits_por_quadro))
    return np.array(bers)


def simular_ber_media(cenario, M, ebn0_db, seeds=range(5), **kw):
    """Repete simular_ber com várias sementes. Devolve (média, desvio-padrão)."""
    r = np.array([simular_ber(cenario, M, ebn0_db, seed=sd, **kw) for sd in seeds])
    return r.mean(axis=0), r.std(axis=0, ddof=1)
