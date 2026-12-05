# Motor de risco de crédito PF com LLM

[![Testes](https://github.com/SMLeSilva/pipeline-credito-ia-generativa/actions/workflows/testes.yml/badge.svg)](https://github.com/SMLeSilva/pipeline-credito-ia-generativa/actions/workflows/testes.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SMLeSilva/pipeline-credito-ia-generativa/blob/main/data-engine-macro-benchmarking.ipynb)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/smlesilva/data-engine-macro-benchmarking)
[![Site](https://img.shields.io/badge/site-chat%20com%20o%20agente-2a78d6)](https://pipeline-credito-ia-generativa.vercel.app)

| | |
|---|---|
| 💬 **Site (chat com o agente)** | https://pipeline-credito-ia-generativa.vercel.app |
| 📓 **Notebook (Kaggle)** | https://www.kaggle.com/code/smlesilva/data-engine-macro-benchmarking |
| 💻 **Código** | https://github.com/SMLeSilva/pipeline-credito-ia-generativa |

## O problema

Um banco focado em aposentados do INSS (o Agibank) tem inadimplência bem abaixo do mercado. Isso vem de uma **boa gestão de risco**, ou só de uma **carteira concentrada em consignado**, um produto naturalmente seguro? E para onde vai a inadimplência das famílias com a Selic em queda?

O projeto responde com dados públicos (Banco Central) e usa LLM em duas camadas:

1. **Briefing (Bloco 4):** o Claude escreve o texto executivo a partir de fatos calculados em código. A saída usa JSON Schema, e todo número citado é checado contra os fatos. Se o modelo inventa um número, o texto é reprovado e o briefing cai para regras locais.
2. **Agente (Bloco 5):** o Claude recebe uma pergunta em linguagem natural, **escolhe quais análises rodar** (ferramentas), lê os resultados e responde. Número que não saiu de nenhuma ferramenta é marcado como **não verificado**.

## Exemplo: o agente no site

> **Pergunta:** "A queda da Selic já deveria estar aliviando a inadimplência das famílias?"

[![Chat com o agente respondendo sobre Selic e inadimplência PF](docs/exemplo-agente.png)](https://pipeline-credito-ia-generativa.vercel.app)

Em 3 passos, o agente chamou 3 análises e levou 6,6 s para responder. Ele combinou o **Bloco 1** (defasagem de 7 meses entre Selic e inadimplência, r = +0,63, e +0,56 sem a pandemia) com o **Bloco 2** (aposentados e crédito livre PF no SCR.data) e concluiu que **ainda não**: o corte de 0,75 p.p. é pequeno e recente, e o juro real de 8,72% segue restritivo. Ele também marca o que os dados **não** permitem afirmar: quando a inadimplência vai ceder e quanto disso é efeito da Selic.

## Arquitetura

```mermaid
flowchart LR
    subgraph K["Kaggle (fonte da verdade)"]
        NB["Notebook<br/>Blocos 1 a 5"]
    end
    subgraph G["GitHub"]
        IPYNB[".ipynb"]
        A1["Action: gerar_src<br/>(a cada push do notebook)"]
        A2["Action: atualizar_dados<br/>(toda segunda + manual)"]
        SRC["src/bloco1..5_*.py"]
        DATA["data/*.json"]
    end
    subgraph V["Vercel"]
        API["FastAPI<br/>POST /api/agente"]
        WEB["public/<br/>chat"]
    end
    BCB[("BCB: SGS e SCR.data")]
    CL[("Claude API")]

    NB -- "Kaggle faz push ao salvar" --> IPYNB
    IPYNB --> A1 --> SRC
    A2 -- "kernels push / status / output" --> NB
    BCB --> NB
    NB -- "/kaggle/working/data" --> A2 --> DATA
    SRC -- "import src.bloco5_agente" --> API
    DATA -- "carregado 1x na inicialização" --> API
    WEB --> API --> CL
```

**Fluxo:** eu edito só no Kaggle. Ao salvar, o Kaggle envia o `.ipynb` para o GitHub, e o Action `gerar_src` separa as células `# BLOCO N` em `src/`. Toda semana, o Action `atualizar_dados` roda o notebook pela API do Kaggle e grava os resultados em `data/`. Cada commit em `src/` ou `data/` dispara um deploy na Vercel.

| Pasta / arquivo | O que é |
|---|---|
| `data-engine-macro-benchmarking.ipynb` | O notebook (enviado pelo Kaggle; não edite aqui) |
| `src/` | **Gerado** do notebook: um módulo por bloco. Não edite |
| `data/` | **Gerado** pelo notebook: dados pré-calculados que o agente usa (~3,5 MB) |
| `scripts/dividir_notebook.py` | Divide o notebook em `src/` (usado pelo Action) |
| `.github/workflows/` | `gerar_src.yml`, `atualizar_dados.yml` e `testes.yml` (pytest a cada push, sem chave) |
| `api/index.py` | API FastAPI: carrega `data/` e chama o agente de `src/bloco5_agente.py` |
| `public/` | Front-end do chat (HTML, CSS e JS puros) |
| `tests/` | Testes do script de divisão e da API (sem custo: o modelo é simulado) |
| `eval/` | Avaliação do agente: perguntas, script e resultados (chama o modelo, com custo) |

## Os 5 blocos

| Bloco | Pergunta | Método |
|---|---|---|
| 1 — Macro | O ciclo de juros antecede a inadimplência? | Correlação das variações em 12 meses com defasagem de 0 a 18 meses, refeita sem a pandemia |
| 2 — Carteira | Onde está o risco PF, e como se comportam os aposentados? | SCR.data (todo o SFN), taxas ponderadas por saldo e corte de materialidade de R$ 1 bi |
| 3 — Benchmark | A vantagem do Agibank vem da gestão ou do mix? | Benchmark ajustado ao mix; efeito mix + efeito gestão; 6 cenários de sensibilidade; consistência em 8 trimestres |
| 4 — Briefing com LLM | Como levar isso à diretoria? | Claude + JSON Schema + checagem de números + fallback em regras locais |
| 5 — Agente | Como responder perguntas abertas? | Claude com 6 ferramentas, até 6 passos, checagem de números |

## Resultados (dados de 10/2026 e 3T26)

- **Juros:** Selic em 13,75% e juro real de 8,72% a.a. Historicamente, a variação da Selic antecede a da inadimplência PF em **7 meses** (r = +0,63). A Selic caiu 0,75 p.p. nesse período, um sinal de alívio à frente, mas a inadimplência PF ainda subiu +1,14 p.p. em 12 meses (6,13%).
- **Aposentados:** inadimplência de 4,62%, contra 6,36% da PF no SCR.data. O consignado tem 2,23%, e o crédito pessoal sem consignação tem 9,22%, **4,1× mais**. O maior saldo inadimplente está no **cartão de crédito** (R$ 4,6 bi).
- **Agibank × mercado (3T26):** 3,5%, contra 8,10% do crédito livre PF. Quase toda a diferença vem do **mix** (−4,14 p.p.); a **gestão** responde por −0,46 p.p. no trimestre, com faixa de −1,17 a −0,23 nos 6 cenários. Ao longo de 8 trimestres, porém, o banco ficou abaixo do benchmark em só 4, com efeito médio de +0,08 p.p. **Conclusão: a vantagem estrutural vem do mix**, e um trimestre bom sozinho não comprova gestão superior.
- **Atenção:** a cobertura caiu de 183% para 157% enquanto a inadimplência subiu.

> Os números acima são da execução de 05/12/2026 e se atualizam toda semana em `data/`. O site mostra a data da última atualização.

## Avaliação do agente

É uma avaliação **pequena, feita à mão**: 20 perguntas em `eval/perguntas.jsonl`. São 5 fáceis, 6 médias, 4 que pedem várias ferramentas, 3 fora do escopo e 2 ambíguas. Cada pergunta traz as ferramentas esperadas e, quando faz sentido, os números esperados, tirados de `data/`. Ela serve para comparar versões e modelos, não como medida estatística.

| Métrica | Sonnet 5.5 (modelo do site) | Haiku 5.5 |
|---|---|---|
| Perguntas que passaram em todos os critérios | 19/20 | 18/20 |
| Acerto de ferramenta | 100% (17/17) | 100% (17/17) |
| Números citados que foram verificados | 99,6% (248/249) | 98,6% (209/212) |
| Números esperados presentes na resposta | 100% (25/25) | 100% (25/25) |
| Fora do escopo: disse que não tem o dado | 3/3 | 3/3 |
| Taxa de fallback | 0% | 0% |
| Latência média / p95 | 6,4 s / 9,1 s | 7,0 s / 12,4 s |
| Custo médio por pergunta | US$ 0,018 | US$ 0,0012 |
| Custo total (20 perguntas) | US$ 0,35 | US$ 0,02 |

Execução de 05/12/2026, com dados de 10/2026 e 3T26. O detalhe por pergunta está em `eval/resultados*.csv` e `eval/RESULTADOS*.md`.

**O ponto fraco que a avaliação mostra:** quando a ferramenta não traz o agregado pedido, o agente faz a conta sozinho. Na pergunta sobre MEIs, ele somou as participações de vários segmentos e chegou a um "37%" (o Haiku, a um "73%") que nenhuma ferramenta calculou. A checagem de números pegou esses casos e marcou como não verificados. O Haiku também arredondou -4,14 p.p. para -4,15 p.p. em um caso. Os próximos passos são uma ferramenta que agregue por produto e uma regra no prompt contra contas próprias.

```bash
python eval/rodar_avaliacao.py --estimar                    # só o custo estimado (não roda o agente)
python eval/rodar_avaliacao.py                              # estima, pede confirmação e roda (modelo do site)
python eval/rodar_avaliacao.py --modelo claude-haiku-5-5 --sufixo _haiku   # modelo barato
python eval/rodar_avaliacao.py --relatorio                  # refaz o RESULTADOS.md a partir do CSV, sem custo
```

## Decisões técnicas (e por quê)

**Notebook como única fonte da verdade.** O código é escrito e validado onde os gráficos e as saídas estão (Kaggle). O GitHub só recebe cópias geradas. Assim não existe "a versão do repositório" divergindo da versão do notebook.

**Divisão por cabeçalho, não por posição.** O script procura `# BLOCO N` no comentário inicial da célula, então dá para inserir células de markdown ou de teste sem quebrar nada. Células `— não exportar`, comandos `!pip`/`%magic` e saídas ficam de fora. O script compila cada arquivo gerado e falha se houver erro de sintaxe, para que código quebrado não chegue à API.

**Sem loop de commits.** Commits feitos com o `GITHUB_TOKEN` não disparam outros workflows (regra do próprio GitHub). Além disso, o `gerar_src` só roda quando o `.ipynb` muda e só faz commit em `src/`.

**Dados pré-calculados, não baixados na API.** O SCR.data tem cerca de 180 MB por ano e leva minutos para processar. Uma função serverless tem limite de tempo e de tamanho. Por isso a API só lê `data/` (~3,5 MB) e carrega uma vez, quando a instância sobe.

**JSON em vez de parquet.** Parquet exige `pyarrow` (~130 MB) só para ler 3,5 MB. O JSON com `orient="table"` guarda o esquema (datas, categorias e a ordem das faixas de renda) e mantém o pacote da API em ~210 MB, com cold start menor.

**`pull` antes do `push` no Kaggle.** O workflow de dados baixa o notebook do próprio Kaggle antes de executá-lo. Assim ele roda o que está no Kaggle, não uma cópia do GitHub que pode estar atrasada.

**Bloco 5 autocontido.** O mesmo código roda no notebook e na API. Ele recebe os dados por parâmetro (`criar_agente(dados)`) e não lê variáveis globais. Três cálculos dos Blocos 1 e 2 foram copiados, porque importar esses blocos traria `matplotlib` e downloads para a API. Uma célula de testes garante que os resultados continuam idênticos. O formato de `data/` é definido por um único par de funções (`salvar_dados_agente` e `carregar_dados_agente`), usado pelos dois lados.

**Controle de custo do LLM.**
- Pergunta de até 500 caracteres e até 6 passos por pergunta. No último passo, `tool_choice: none` obriga o modelo a responder com o que já tem.
- Teto de 8.000 tokens por passo, no máximo 12 linhas por resultado de ferramenta e esforço `medium`.
- **Cache de prompt:** o histórico cresce a cada passo, e o cache reaproveita o prefixo já enviado.
- **Rate limit** por IP (5/min e 30/dia) e teto diário global. O limite é em memória, então vale por instância serverless; para um limite exato entre instâncias, o próximo passo é um Redis/KV.
- A execução semanal no Kaggle não chama o LLM: as células de chat só rodam em sessão interativa (`KAGGLE_KERNEL_RUN_TYPE`).

**Confiabilidade.** O fallback no servidor (`fallbacks: "default"`) cobre recusas por engano: a própria API tenta outro modelo na mesma chamada. Erros de ferramenta voltam para o modelo como `is_error`, para que ele se corrija. Falhas da API viram HTTP 502, e falta de chave vira 503 com mensagem clara.

## Como rodar

### Notebook
Abra no [Kaggle](https://www.kaggle.com/code/smlesilva/data-engine-macro-benchmarking) ou no [Colab](https://colab.research.google.com/github/SMLeSilva/pipeline-credito-ia-generativa/blob/main/data-engine-macro-benchmarking.ipynb) e rode tudo. Sem chave do Claude, o briefing usa regras locais e o chat avisa que precisa da chave. Para usar o LLM, cadastre `ANTHROPIC_API_KEY` nos Secrets do Kaggle ou do Colab.

### API e site, localmente
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                  # e preencha ANTHROPIC_API_KEY
uvicorn api.index:app --reload --env-file .env        # lê a chave do .env (python-dotenv)
# abra http://127.0.0.1:8000  (docs da API em /api/docs)
```

### Testes (sem custo: o modelo é simulado)
```bash
pytest -q
python scripts/dividir_notebook.py --verificar   # src/ em dia com o notebook?
```

### Deploy
1. **Vercel:** importe o repositório (o preset FastAPI é detectado pelo `pyproject.toml`) e cadastre `ANTHROPIC_API_KEY` em *Settings → Environment Variables*. Os limites são opcionais (veja `.env.example`).
2. **GitHub:** em *Settings → Secrets and variables → Actions*, cadastre `KAGGLE_USERNAME` e `KAGGLE_KEY` (de kaggle.com → Settings → API → Create New Token). Em *Settings → Actions → General*, permita *Read and write permissions*.
3. Rode o workflow **Atualizar dados (Kaggle)** manualmente uma vez para testar.

## API

| Método | Rota | Descrição |
|---|---|---|
| `POST` | `/api/agente` | `{"pergunta": "..."}` → `resposta`, `numeros_nao_verificados`, `ferramentas_usadas`, `passos`, `uso_tokens` |
| `GET` | `/api/indicadores` | Indicadores-chave já calculados (não chama o LLM) |
| `GET` | `/api/saude` | Status, datas dos dados e limites |

## Limitações

- **Correlação não é causalidade.** A defasagem Selic → inadimplência indica antecedência, não causa.
- **Mercado ≠ Agibank.** O SCR.data não identifica instituições, então os dados do Agibank vêm de releases, coletados à mão no Bloco 3.
- **A checagem de números é por valor.** Ela pega números que não aparecem em nenhuma ferramenta (ex.: um "37,9%" inventado), mas aceita arredondamento. Com tabelas grandes, um número pequeno inventado pode coincidir com algum valor arredondado e passar. Ela também não garante que a interpretação esteja certa.
- **O rate limit é por instância** (memória), não global.
