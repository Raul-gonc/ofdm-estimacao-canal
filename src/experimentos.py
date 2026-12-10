"""Gera as figuras e os números do artigo. Uso: python -m src.experimentos

Cada ponto de BER é a média de N_SEEDS sementes; as barras de erro são o
desvio-padrão entre sementes (cada semente sorteia bits, ruído e canais).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import canal, estimacao, modulacao, ofdm, simulacao, teoria

FIG = Path(__file__).resolve().parent.parent / "figuras"
FIG.mkdir(exist_ok=True)
SEEDS = range(2024, 2029)
N_BITS = 2 ** 20  # por semente
EBN0 = np.arange(6, 30.5, 1.5)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
resultados = {"seeds": list(SEEDS), "n_bits_por_semente": N_BITS}


def salvar(nome):
    plt.tight_layout()
    plt.savefig(FIG / nome, dpi=200)
    plt.close()


def curva(cen, M, ebn0, n_bits=N_BITS, **kw):
    """Média e desvio-padrão da BER entre as sementes."""
    return simulacao.simular_ber_media(cen, M, ebn0, seeds=SEEDS, n_bits=n_bits, **kw)


def plotar(x, media, desvio, fmt, rotulo):
    ok = media > 0
    yerr = np.minimum(desvio, media * 0.99)[ok]
    plt.errorbar(np.asarray(x)[ok], media[ok], yerr=[yerr, desvio[ok]], fmt=fmt, ms=4,
                 capsize=2, lw=1, label=rotulo)
    plt.yscale("log")


def guardar(chave, media, desvio):
    resultados[chave] = {"media": media.tolist(), "desvio": desvio.tolist()}


def curvas_ber(M, nome):
    """AWGN, multi sem eq, multi ZF estimado (linear), H ideal e teoria."""
    plt.figure(figsize=(5.5, 4))
    ebn0_t = np.arange(EBN0[0], EBN0[-1] + 0.1, 0.1)
    plt.semilogy(ebn0_t, teoria.ber_qam(M, ebn0_t), "k-", label="Teórica (AWGN)")
    estilos = {"awgn": ("o--", "AWGN simulado"),
               "multi_sem_eq": ("s--", "Multipercurso, sem equalização"),
               "multi_zf_est": ("^--", "Multipercurso, ZF (pilotos, linear)"),
               "multi_zf_ideal": ("x--", "Multipercurso, ZF (H ideal)")}
    for cen, (fmt, rot) in estilos.items():
        m, d = curva(cen, M, EBN0)
        guardar(f"{M}qam_{cen}", m, d)
        plotar(EBN0, m, d, fmt, rot)
    plt.ylim(1e-5, 1)
    plt.xlabel("$E_b/N_0$ (dB)")
    plt.ylabel("BER")
    plt.title(f"{M}-QAM")
    plt.legend(fontsize=7)
    salvar(nome)


def estimadores(M, nome):
    """Interpolação linear, cúbica, LMMSE e H ideal."""
    plt.figure(figsize=(5.5, 4))
    casos = [("multi_zf_est", dict(interp="linear"), "^--", "Interpolação linear"),
             ("multi_zf_est", dict(interp="cubica"), "v--", "Interpolação cúbica"),
             ("multi_lmmse_est", {}, "d--", "LMMSE (perfil conhecido)"),
             ("multi_zf_ideal", {}, "kx--", "H ideal")]
    for cen, kw, fmt, rot in casos:
        m, d = curva(cen, M, EBN0, **kw)
        guardar(f"{M}qam_{rot}", m, d)
        plotar(EBN0, m, d, fmt, rot)
    plt.ylim(1e-5, 1)
    plt.xlabel("$E_b/N_0$ (dB)")
    plt.ylabel("BER")
    plt.title(f"{M}-QAM")
    plt.legend(fontsize=8)
    salvar(nome)


def ber_vs_atraso():
    """BER (Eb/N0 = 25 dB) em função do atraso máximo, para 9 e 33 pilotos."""
    atrasos_max = [1, 2, 3, 4, 6, 8, 12, 16, 24]
    plt.figure(figsize=(5.5, 4))
    for P, fmt in [(9, "o--"), (33, "s--")]:
        ms, ds = [], []
        for d in atrasos_max:
            m, s = curva("multi_zf_est", 16, [25.0], n_bits=2 ** 18, n_pilotos=P, interp="cubica",
                         atrasos=tuple(np.unique([0, d // 2, d])), decaimento=0.1)
            ms.append(m[0]); ds.append(s[0])
        ms, ds = np.array(ms), np.array(ds)
        guardar(f"atraso_P{P}", ms, ds)
        plotar(atrasos_max, ms, ds, fmt, f"{P} pilotos (cúbica)")
    plt.xlabel("Atraso máximo do canal (amostras)")
    plt.ylabel("BER em $E_b/N_0$ = 25 dB")
    plt.legend()
    salvar("ber_vs_atraso.png")


def ber_vs_cp():
    """BER (Eb/N0 = 25 dB, H ideal) em função do CP; atraso máximo = 16."""
    cps = [0, 2, 4, 8, 12, 16, 32, 64]
    ms, ds = [], []
    for g in cps:
        m, s = curva("multi_zf_ideal", 16, [25.0], n_bits=2 ** 18, G=g,
                     atrasos=(0, 6, 16), decaimento=0.05)
        ms.append(m[0]); ds.append(s[0])
    ms, ds = np.array(ms), np.array(ds)
    guardar("cp", ms, ds)
    plt.figure(figsize=(5.5, 4))
    plotar(cps, np.maximum(ms, 1e-6), ds, "o--", "simulado")
    plt.axvline(16, color="r", ls=":", label="atraso máximo (16)")
    plt.xlabel("Comprimento do CP (amostras)")
    plt.ylabel("BER em $E_b/N_0$ = 25 dB")
    plt.legend()
    salvar("ber_vs_cp.png")


def constelacoes():
    """16-QAM recebido: AWGN, multipercurso sem equalização e com ZF estimado."""
    rng = np.random.default_rng(SEEDS[0])
    K, G, M = 256, 64, 16
    pos = ofdm.posicoes_pilotos(K, 9)
    pil = ofdm.valor_piloto(M)
    bits = rng.integers(0, 2, 20 * (K - 9) * 4)
    X = ofdm.montar_simbolos(modulacao.mapear(bits, M), K, pos, pil)
    x = ofdm.modular(X, G)
    h = canal.gerar_canal(rng)
    esn0 = 25 + 10 * np.log10(4)
    Y_awgn = ofdm.demodular(canal.awgn(x, esn0, rng), K, G)
    Y_mp = ofdm.demodular(canal.awgn(canal.multipercurso(x, h), esn0, rng), K, G)
    H_est = estimacao.interpolar(estimacao.estimar_nos_pilotos(Y_mp, pos, pil), pos, K, "linear")
    Y_eq = estimacao.equalizar_zf(Y_mp, H_est)
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.9))
    for a, Y, t in zip(ax, [Y_awgn, Y_mp, Y_eq], ["AWGN", "Multipercurso sem eq.", "Multipercurso + ZF"]):
        d = ofdm.extrair_dados(Y, pos)
        a.plot(d.real, d.imag, ".", ms=1.5, alpha=0.5)
        a.set_title(t, fontsize=9)
        a.set_xlim(-2, 2); a.set_ylim(-2, 2); a.set_aspect("equal")
    salvar("constelacoes.png")

    plt.figure(figsize=(5.5, 3.2))
    H = canal.resposta_em_frequencia(h, K)
    plt.plot(20 * np.log10(np.abs(H)), label="$|H_k|$ real")
    plt.plot(20 * np.log10(np.abs(H_est[0])), "--", label="$|\\hat H_k|$ (linear)")
    plt.plot(pos, 20 * np.log10(np.abs(H[pos])), "ko", ms=4, label="pilotos")
    plt.xlabel("Subportadora k"); plt.ylabel("dB"); plt.legend(fontsize=8)
    salvar("canal_estimado.png")


if __name__ == "__main__":
    constelacoes()
    curvas_ber(16, "ber_16qam.png")
    curvas_ber(64, "ber_64qam.png")
    estimadores(16, "ber_interpolacao.png")
    ber_vs_atraso()
    ber_vs_cp()
    (FIG / "resultados.json").write_text(json.dumps(
        {"ebn0": EBN0.tolist(), **resultados}, indent=1), encoding="utf8")
    print("ok")
