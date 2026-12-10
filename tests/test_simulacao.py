import numpy as np

from src import simulacao, teoria


def test_teoria_valor_conhecido():
    # 16-QAM, Eb/N0 = 10 dB -> BER ~ 1.75e-3
    assert abs(teoria.ber_qam(16, 10.0) - 1.75e-3) < 1e-4


def test_awgn_proxima_da_teoria():
    for M, ebn0 in [(16, 8.0), (64, 12.0)]:
        sim = simulacao.simular_ber("awgn", M, [ebn0], n_bits=2 ** 19, seed=4)[0]
        assert abs(sim - teoria.ber_qam(M, ebn0)) < 0.25 * teoria.ber_qam(M, ebn0)


def test_multipercurso_sem_eq_e_ruim_e_com_eq_melhora():
    kw = dict(M=16, ebn0_db=[20.0], n_bits=2 ** 17, seed=5)
    sem = simulacao.simular_ber("multi_sem_eq", **kw)[0]
    com = simulacao.simular_ber("multi_zf_est", **kw)[0]
    assert sem > 0.1
    assert com < sem / 5


def test_cp_curto_piora():
    kw = dict(M=16, ebn0_db=[25.0], n_bits=2 ** 17, seed=6, atrasos=(0, 4, 8), decaimento=0.05)
    ok = simulacao.simular_ber("multi_zf_ideal", G=64, **kw)[0]
    curto = simulacao.simular_ber("multi_zf_ideal", G=2, **kw)[0]
    assert curto > 3 * ok


def test_lmmse_melhor_que_interpolacao_linear():
    kw = dict(M=16, ebn0_db=[25.0], n_bits=2 ** 18, seed=7)
    lin = simulacao.simular_ber("multi_zf_est", **kw)[0]
    lmmse = simulacao.simular_ber("multi_lmmse_est", **kw)[0]
    assert lmmse < lin / 3


def test_media_de_sementes_devolve_media_e_desvio():
    m, s = simulacao.simular_ber_media("awgn", 16, [8.0], seeds=range(3), n_bits=2 ** 16)
    assert m.shape == s.shape == (1,) and s[0] >= 0
