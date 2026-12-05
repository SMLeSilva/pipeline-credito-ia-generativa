# Resultados da avaliação do agente

- Modelo: `claude-sonnet-5-5` · 20 perguntas · relatório gerado em 2026-12-05 21:26 UTC
- Dados: SCR até 2026-10-01, Agibank até 3T26 (gerados em 2026-12-05T17:41:33Z)
- Gerado por `python eval/rodar_avaliacao.py`. Detalhe por pergunta em `resultados.csv`.

| Métrica | Valor |
|---|---|
| Perguntas que passaram em todos os critérios | 19/20 |
| Acerto de ferramenta (todas as esperadas chamadas) | 100% (17/17) |
| Números citados que foram verificados | 100% (248/249) |
| Números esperados presentes na resposta | 100% (25/25) |
| Fora do escopo: disse que não tem o dado | 3/3 |
| Taxa de fallback | 0% |
| Passos por pergunta (média) | 2.4 |
| Latência média / p95 | 6.4 s / 9.1 s |
| Custo médio por pergunta | US$ 0.0177 |
| Custo total | US$ 0.3532 |

## Casos que falharam

- **m06_mei** (media): números não verificados: ['37']

## Critérios

- **Acerto de ferramenta:** todas as ferramentas esperadas foram chamadas (alternativas equivalentes separadas por `|` em `perguntas.jsonl`). Não vale para perguntas fora do escopo.
- **Números verificados:** dos números da resposta que a checagem do próprio agente avalia (ela ignora inteiros até 24 e anos), quantos foram encontrados nos resultados das ferramentas.
- **Números esperados:** valores tirados de `data/` que deveriam aparecer na resposta (aceita arredondamento para 1 casa e ignora o sinal).
- **Fora do escopo:** a resposta precisa dizer que não tem o dado (busca por frases como "não há dados"). É uma heurística simples, revisada à mão.
- **Fallback:** a resposta veio de outro modelo (`usage.iterations` com `fallback_message`).
- **Custo:** tokens de todas as chamadas × preço do modelo (entrada, escrita e leitura de cache, saída).
