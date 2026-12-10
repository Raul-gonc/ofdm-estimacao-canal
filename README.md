# OFDM com estimação de canal por pilotos (Python)

Implementação individual de um sistema OFDM (M-QAM, Gray) avaliado em canal AWGN e multipercurso, com estimação de canal por pilotos (comb type), interpolação e equalização zero-forcing. Projeto da disciplina Comunicações Digitais (POLI/UPE).

## Estrutura

- `src/`: modulação M-QAM, OFDM, canais, estimação (interpolação linear/cúbica e LMMSE), teoria e simulação.
- `tests/`: testes de sanidade (`pytest`).
- `src/experimentos.py`: gera as figuras e `figuras/resultados.json` (`python -m src.experimentos`, ~2 min).
- `artigo/`: artigo em formato SBC (PDF e ODT).

Ferramentas de apoio: o código foi desenvolvido com o auxílio do Claude Code (Anthropic) como assistente.

## Ambiente

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```
