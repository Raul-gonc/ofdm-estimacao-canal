# Artigo

Artigo individual no formato SBC, da disciplina Comunicações Digitais (Prof. Márcio Lima), POLI/UPE. Arquivos: `artigo_sbc.pdf` (versão para leitura) e `artigo_sbc.odt` (editável).

## Tema

Implementação e Análise de Desempenho (BER) de um Sistema de Comunicação OFDM com Estimação de Canal por Pilotos em Canais AWGN e com Multipercurso.

## Resumo

Este trabalho implementa em Python, do zero, um sistema OFDM com M-QAM Gray, prefixo cíclico, estimação de canal por pilotos comb type e equalização zero-forcing. Parte do TCC de Medeiros (UFCG, 2021), que avaliou o OFDM só em canal AWGN, e acrescenta um canal com multipercurso, os estimadores por interpolação linear, cúbica e LMMSE, e a comparação da BER entre os cenários com a curva teórica. Em 16-QAM no multipercurso, a equalização reduz a BER de cerca de 0,44 para 1,6×10⁻³ em 30 dB (interpolação cúbica).

## Contexto

- **Trabalho-base:** MEDEIROS, W. D. *Estudo, implementação e análise do sistema de comunicação OFDM*. TCC, UFCG, 2021. Avaliou o OFDM só em canal AWGN e deixou como trabalhos futuros o canal com multipercurso, outros pilotos e outras interpolações.
- **O que este trabalho acrescenta:** canal com multipercurso (3 taps, Rayleigh, perfil exponencial), estimação de canal por pilotos (comb type) com interpolação linear, cúbica e LMMSE, equalização zero-forcing, e comparação de BER × Eb/N0 entre cenários, com a curva teórica como referência.
- **Parâmetros:** 256 subportadoras, 9 pilotos, CP de 64 amostras, 16-QAM e 64-QAM com mapeamento Gray.
- **Reprodução:** `python -m src.experimentos` gera as figuras e `figuras/resultados.json`; `pytest` roda os testes de sanidade.
