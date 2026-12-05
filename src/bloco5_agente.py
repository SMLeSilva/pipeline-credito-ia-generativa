# ARQUIVO GERADO A PARTIR DO NOTEBOOK — NÃO EDITE AQUI
# Fonte: data-engine-macro-benchmarking.ipynb, BLOCO 5. Edite o notebook no Kaggle; este arquivo é regenerado pelo GitHub Actions.

# ==============================================================================
# BLOCO 5 — AGENTE DE ANÁLISE DE CRÉDITO (tool use)
# ==============================================================================
# Diferença para o Bloco 4:
#   Bloco 4 = FLUXO FIXO: o código decide os passos e o LLM só escreve o texto.
#   Bloco 5 = AGENTE: o LLM recebe uma pergunta, ESCOLHE quais análises rodar
#             (ferramentas), lê os resultados e decide se precisa de mais
#             alguma antes de responder.
#
# Este bloco é AUTOCONTIDO, porque o mesmo código roda em dois lugares:
#   - aqui no notebook;
#   - na API publicada (o GitHub Actions copia esta célula para src/bloco5_agente.py).
# Por isso ele:
#   - tem os próprios imports e não lê nenhuma variável global dos Blocos 1 a 4;
#   - recebe os dados por parâmetro (DadosAgente), já calculados pelos outros blocos;
#   - não executa nada ao ser importado (exemplos e chat ficam nas células de TESTES).
#
# Regras que continuam valendo do Bloco 4:
#   - Todo número vem do código. As ferramentas só leem resultados já calculados
#     (nenhuma faz download, nenhuma altera dados).
#   - A resposta final passa por uma checagem: número citado que não saiu de
#     nenhuma ferramenta é marcado como NÃO VERIFICADO.
#   - Custo sob controle: limite de passos, de tokens por passo e de linhas por ferramenta.
# ==============================================================================
from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# 0. CONFIGURAÇÃO
# ------------------------------------------------------------------------------
MODELO_PADRAO = "claude-sonnet-5-5"  # pode ser trocado pela variável de ambiente MODELO_IA
ESFORCO = "medium"           # quanto o modelo "pensa" em cada passo (low/medium/high)
MAX_PASSOS_AGENTE = 6        # limite de rodadas "modelo -> ferramenta" por pergunta
MAX_TOKENS_PASSO = 8000      # teto de tokens gerados por passo (inclui o raciocínio interno)
MAX_LINHAS_FERRAMENTA = 12   # limita o tamanho do que volta para o modelo (custo/contexto)
MAX_CARACTERES_PERGUNTA = 500

# Modelos com fallback no servidor: se o modelo recusar por engano, a própria API
# tenta de novo com outro modelo na mesma chamada.
MODELOS_COM_FALLBACK = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5",
                        "claude-fable-5-1", "claude-fable-5-2"}
BETA_FALLBACK = "server-side-fallback-2026-07-01"

# Mesmos parâmetros dos Blocos 1 e 2 (copiados para o bloco não depender deles;
# a célula de TESTES confere que os resultados continuam idênticos).
PANDEMIA_AGENTE = ("2020-03-01", "2021-12-01")
JANELA_VARIACAO = 12
CARTEIRA_MINIMA = 1e9
OCUPACAO_NAO_INFORMADA = "Outros / não informado"
RENDAS_NAO_INFORMADAS = ["Sem rendimento", "Indisponível"]

SISTEMA_AGENTE = """Você é um analista de risco de crédito PF no Brasil.
Responda à pergunta do usuário usando SOMENTE os dados devolvidos pelas ferramentas.
Regras:
- Antes de concluir, chame as ferramentas necessárias. Se não souber os nomes de séries,
  ocupações ou produtos, chame primeiro `listar_dimensoes`.
- Nunca invente números. Todo número da resposta precisa ter vindo de uma ferramenta.
- Correlação não é causalidade: trate defasagens como sinal de alerta, não como prova.
- Diferencie dado de mercado (BCB/SGS e SCR.data) de dado do Agibank (releases).
- Se os dados não respondem à pergunta, diga isso claramente.
- Resposta final em português, até 2 parágrafos curtos, citando mês/trimestre de referência."""


# ------------------------------------------------------------------------------
# 1. DADOS DO AGENTE: o formato que o notebook salva e a API carrega
# ------------------------------------------------------------------------------
VERSAO_FORMATO = 1
ARQUIVOS = {"macro": "macro.json", "scr": "scr_resumo.json", "comparativo": "comparativo.json",
            "sensibilidade": "sensibilidade.json", "fatos": "fatos.json", "meta": "meta.json"}
CHAVES_SCR = ["data_base", "ocupacao", "renda", "produto"]
METRICAS_SCR = ["carteira_ativa", "carteira_inadimplencia", "vencido_15_90", "ativo_problematico"]


@dataclass
class DadosAgente:
    """Tudo o que o agente consulta. Nenhum download: só resultados já calculados."""
    macro: pd.DataFrame                    # séries mensais do Bloco 1 (df_macro)
    scr: pd.DataFrame                      # SCR.data agregado (mês × ocupação × renda × produto)
    comparativo: pd.DataFrame              # Agibank × mercado por trimestre (Bloco 3)
    sensibilidade: dict[str, pd.DataFrame] # benchmark com aproximações alternativas, por trimestre
    fatos: dict[str, dict]                 # indicadores-chave do briefing (Bloco 4), já formatados
    meta: dict = field(default_factory=dict)


def resumir_scr(df_scr: pd.DataFrame) -> pd.DataFrame:
    """Tira o segmento da instituição: as ferramentas não usam e o arquivo fica bem menor."""
    return (df_scr.groupby(CHAVES_SCR, observed=True)[METRICAS_SCR]
                  .sum(min_count=1).reset_index())


def fatos_para_dict(fatos: dict) -> dict[str, dict]:
    """Converte os objetos Fato do Bloco 4 em dicionários simples (aceita dicts prontos)."""
    saida = {}
    for chave, f in fatos.items():
        if isinstance(f, dict):
            saida[chave] = dict(f)
            continue
        saida[chave] = {"chave": f.chave, "descricao": f.descricao, "valor": float(f.valor),
                        "unidade": f.unidade, "valor_formatado": f.formatado(),
                        "referencia": f.referencia, "fonte": f.fonte}
    return saida


def preparar_dados_agente(df_macro: pd.DataFrame, df_scr: pd.DataFrame,
                          comparativo: pd.DataFrame, sensibilidade: dict[str, pd.DataFrame],
                          fatos: dict) -> DadosAgente:
    """Monta o DadosAgente a partir dos resultados dos Blocos 1 a 4."""
    scr = df_scr if list(df_scr.columns) == CHAVES_SCR + METRICAS_SCR else resumir_scr(df_scr)
    validos = comparativo.dropna(subset=["benchmark_mix_%"])
    meta = {
        "versao_formato": VERSAO_FORMATO,
        "gerado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ultimo_mes_macro": str(pd.to_datetime(df_macro["data"]).max().date()),
        "ultimo_mes_scr": str(pd.to_datetime(scr["data_base"]).max().date()),
        "ultimo_trimestre_agibank": str(validos.index[-1]) if not validos.empty else None,
    }
    return DadosAgente(df_macro.copy(), scr.copy(), comparativo.copy(),
                       {str(k): v.copy() for k, v in sensibilidade.items()},
                       fatos_para_dict(fatos), meta)


def _tabela_para_json(df: pd.DataFrame, indice: bool = False) -> dict:
    # orient="table" guarda o esquema junto: datas, categorias e a ordem das faixas de renda
    return json.loads(df.to_json(orient="table", index=indice, date_format="iso"))


def _json_para_tabela(dados: dict) -> pd.DataFrame:
    return pd.read_json(io.StringIO(json.dumps(dados)), orient="table")


def salvar_dados_agente(dados: DadosAgente, pasta: str | Path) -> dict[str, int]:
    """Salva os arquivos em `pasta` e devolve o tamanho de cada um (bytes)."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    conteudo = {
        "macro": _tabela_para_json(dados.macro),
        "scr": _tabela_para_json(dados.scr),
        "comparativo": _tabela_para_json(dados.comparativo, indice=True),
        "sensibilidade": {t: _tabela_para_json(df) for t, df in dados.sensibilidade.items()},
        "fatos": dados.fatos,
        "meta": dados.meta,
    }
    tamanhos = {}
    for nome, arquivo in ARQUIVOS.items():
        caminho = pasta / arquivo
        caminho.write_text(json.dumps(conteudo[nome], ensure_ascii=False, separators=(",", ":")),
                           encoding="utf-8")
        tamanhos[arquivo] = caminho.stat().st_size
    return tamanhos


def carregar_dados_agente(pasta: str | Path) -> DadosAgente:
    """Lê os arquivos salvos por `salvar_dados_agente` (é o que a API faz ao iniciar)."""
    pasta = Path(pasta)
    faltando = [a for a in ARQUIVOS.values() if not (pasta / a).exists()]
    if faltando:
        raise FileNotFoundError(f"arquivos ausentes em '{pasta}': {faltando}")
    bruto = {n: json.loads((pasta / a).read_text(encoding="utf-8")) for n, a in ARQUIVOS.items()}
    if bruto["meta"].get("versao_formato") != VERSAO_FORMATO:
        raise ValueError(f"formato dos dados {bruto['meta'].get('versao_formato')} "
                         f"incompatível com este código ({VERSAO_FORMATO}).")
    return DadosAgente(
        macro=_json_para_tabela(bruto["macro"]),
        scr=_json_para_tabela(bruto["scr"]),
        comparativo=_json_para_tabela(bruto["comparativo"]),
        sensibilidade={t: _json_para_tabela(d) for t, d in bruto["sensibilidade"].items()},
        fatos=bruto["fatos"],
        meta=bruto["meta"],
    )


# ------------------------------------------------------------------------------
# 2. CÁLCULOS (mesma lógica dos Blocos 1 e 2, em pandas puro)
# ------------------------------------------------------------------------------
def _meses_da_pandemia(datas: pd.DatetimeIndex, janela: int) -> np.ndarray:
    ini = pd.Timestamp(PANDEMIA_AGENTE[0])
    fim = pd.Timestamp(PANDEMIA_AGENTE[1]) + pd.DateOffset(months=janela)
    return (datas >= ini) & (datas <= fim)


def _correlacao_defasagem(df: pd.DataFrame, x: str, y: str, max_lag: int = 18,
                             janela: int = JANELA_VARIACAO) -> pd.DataFrame:
    """Correlação entre x defasado (t − lag) e y (t), para lag = 0..max_lag (igual ao Bloco 1)."""
    s = df.set_index("data")[[x, y]].dropna().asfreq("MS")
    dx, dy = s[x].diff(janela), s[y].diff(janela)
    fora_pandemia = ~_meses_da_pandemia(s.index, janela)
    linhas = []
    for lag in range(max_lag + 1):
        nivel = pd.concat([s[x].shift(lag), s[y]], axis=1).dropna()
        var = pd.concat([dx.shift(lag), dy], axis=1).dropna()
        var_sp = var[fora_pandemia[s.index.get_indexer(var.index)]]
        linhas.append({
            "defasagem_meses": lag,
            "corr_nivel": nivel.iloc[:, 0].corr(nivel.iloc[:, 1]),
            "corr_variacao": var.iloc[:, 0].corr(var.iloc[:, 1]),
            "corr_variacao_sem_pandemia": var_sp.iloc[:, 0].corr(var_sp.iloc[:, 1]),
            "n_obs_variacao": len(var),
            "n_obs_sem_pandemia": len(var_sp),
        })
    return pd.DataFrame(linhas).set_index("defasagem_meses")


def _melhor_defasagem_lag(tabela: pd.DataFrame, coluna: str) -> tuple[int, float]:
    serie = tabela[coluna].dropna()
    lag = int(serie.idxmax())
    return lag, float(serie.loc[lag])


def _indicadores_scr(df: pd.DataFrame, por: list[str] | None = None) -> pd.DataFrame:
    """Taxas ponderadas por saldo (igual ao Bloco 2)."""
    if por:
        g = df.groupby(por, observed=True)[METRICAS_SCR].sum(min_count=1)
    else:
        g = df[METRICAS_SCR].sum(min_count=1).to_frame().T
    total = g["carteira_ativa"].sum()
    out = pd.DataFrame(index=g.index)
    out["carteira_R$_bi"] = g["carteira_ativa"] / 1e9
    out["participacao_%"] = g["carteira_ativa"] / total * 100
    out["inadimplencia_%"] = g["carteira_inadimplencia"] / g["carteira_ativa"] * 100
    out["atraso_15_90_%"] = g["vencido_15_90"] / g["carteira_ativa"] * 100
    out["ativo_problematico_%"] = g["ativo_problematico"] / g["carteira_ativa"] * 100
    out["inadimplente_R$_bi"] = g["carteira_inadimplencia"] / 1e9
    return out


def _segmentos_risco_scr(df: pd.DataFrame, mes: pd.Timestamp, topo: int = 10,
                       ordenar_por: str = "inadimplencia_%",
                       so_informados: bool = True) -> pd.DataFrame:
    """Ocupação × produto × renda com carteira relevante (igual ao Bloco 2)."""
    t = _indicadores_scr(df[df["data_base"] == mes], ["ocupacao", "produto", "renda"])
    t["participacao_no_inadimplente_%"] = (t["inadimplente_R$_bi"]
                                           / t["inadimplente_R$_bi"].sum() * 100)
    t = t[t["carteira_R$_bi"] * 1e9 >= CARTEIRA_MINIMA]
    if so_informados:
        renda = t.index.get_level_values("renda")
        ocupacao = t.index.get_level_values("ocupacao")
        t = t[~renda.isin(RENDAS_NAO_INFORMADAS) & (ocupacao != OCUPACAO_NAO_INFORMADA)]
    return t.sort_values(ordenar_por, ascending=False).head(topo).reset_index()


def _evolucao_scr(df: pd.DataFrame, ocupacao: str, produtos: list[str]) -> pd.DataFrame:
    sel = df[(df["ocupacao"] == ocupacao) & (df["produto"].isin(produtos))]
    return _indicadores_scr(sel, ["data_base", "produto"])["inadimplencia_%"].unstack("produto")


def _tabela(df: pd.DataFrame, linhas: int = MAX_LINHAS_FERRAMENTA) -> list[dict]:
    """DataFrame -> lista de dicts serializável, arredondada e curta."""
    df = df.copy()
    numericas = df.select_dtypes("number").columns
    df[numericas] = df[numericas].round(3)
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    texto = df.head(linhas).to_json(orient="records", date_format="iso", force_ascii=False)
    return json.loads(texto)


# ------------------------------------------------------------------------------
# 3. DESCRIÇÃO DAS FERRAMENTAS PARA O MODELO
# ------------------------------------------------------------------------------
# A descrição é o que o modelo usa para decidir QUAL ferramenta chamar: escreva com cuidado.
ORDENACOES = ["inadimplencia_%", "inadimplente_R$_bi", "atraso_15_90_%"]
DEFINICOES_FERRAMENTAS = [
    {"name": "listar_dimensoes",
     "description": "Lista séries macro, ocupações, produtos, mês mais recente, indicadores e "
                    "trimestres disponíveis. Use quando não souber os nomes exatos.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "consultar_indicadores",
     "description": "Devolve os indicadores-chave já calculados (Selic, juro real, inadimplência "
                    "PF, aposentados, Agibank), com referência e fonte.",
     "input_schema": {"type": "object", "properties": {
         "chaves": {"type": "array", "items": {"type": "string"},
                    "description": "Chaves dos indicadores; vazio = todos."}}}},
    {"name": "correlacao_defasagem",
     "description": "Correlação entre a variação em 12 meses da série x defasada e a da série y, "
                    "de 0 a max_lag meses. Use para saber se uma variável (ex.: selic_meta) "
                    "antecede outra (ex.: inad_total_pf).",
     "input_schema": {"type": "object", "properties": {
         "x": {"type": "string"}, "y": {"type": "string"},
         "max_lag": {"type": "integer", "minimum": 1, "maximum": 24}},
         "required": ["x", "y"]}},
    {"name": "segmentos_risco",
     "description": "Segmentos (ocupação × produto × renda) com maior risco no mês mais recente "
                    "do SCR.data. Pode filtrar por ocupação.",
     "input_schema": {"type": "object", "properties": {
         "ocupacao": {"type": "string"},
         "topo": {"type": "integer", "minimum": 1, "maximum": MAX_LINHAS_FERRAMENTA},
         "ordenar_por": {"type": "string", "enum": ORDENACOES}}}},
    {"name": "evolucao_inadimplencia",
     "description": "Série mensal da inadimplência de produtos de uma ocupação (tendência).",
     "input_schema": {"type": "object", "properties": {
         "ocupacao": {"type": "string"},
         "produtos": {"type": "array", "items": {"type": "string"}},
         "ultimos_meses": {"type": "integer", "minimum": 3, "maximum": 24}},
         "required": ["ocupacao", "produtos"]}},
    {"name": "benchmark_agibank",
     "description": "Inadimplência do Agibank × mercado e benchmark ajustado ao mix. Informe um "
                    "trimestre (ex.: 3T26) para ver a sensibilidade às aproximações.",
     "input_schema": {"type": "object", "properties": {"trimestre": {"type": "string"}}}},
]


# ------------------------------------------------------------------------------
# 4. CHECAGEM DA RESPOSTA: todo número precisa ter saído de alguma ferramenta
# ------------------------------------------------------------------------------
_NUMERO_RESPOSTA = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?")


def _interpretacoes(token: str) -> set[float]:
    """Um token pode ser BR ("1.234,5" / "3,46") ou JSON ("3.456"): guarda as duas leituras."""
    leituras = set()
    for texto in (token.replace(".", "").replace(",", "."),  # leitura brasileira
                  token.replace(",", "")):                    # leitura com ponto decimal
        try:
            leituras.add(round(float(texto), 2))
        except ValueError:
            pass
    return leituras


def numeros_sem_origem(resposta: str, fontes: list[str]) -> list[str]:
    """Números da resposta que não aparecem em nenhuma fonte (resultados das ferramentas e a
    própria pergunta). Aceita arredondamento e ignora inteiros pequenos (meses, contagens, anos)."""
    permitidos = set()
    for texto in fontes:
        for token in _NUMERO_RESPOSTA.findall(texto):
            for v in _interpretacoes(token):
                permitidos.update({v, round(v, 1), round(v)})
    suspeitos = []
    for token in _NUMERO_RESPOSTA.findall(resposta):
        leituras = _interpretacoes(token)
        if any(v in permitidos or round(v, 1) in permitidos for v in leituras):
            continue
        if any(float(v).is_integer() and (v <= 24 or 1990 <= v <= 2100) for v in leituras):
            continue
        suspeitos.append(token)
    return suspeitos


# ------------------------------------------------------------------------------
# 5. O AGENTE
# ------------------------------------------------------------------------------
class AgenteCredito:
    """Agente com ferramentas sobre um DadosAgente. Use `criar_agente` para montar."""

    def __init__(self, dados: DadosAgente, cliente, modelo: str = MODELO_PADRAO,
                 max_passos: int = MAX_PASSOS_AGENTE, esforco: str = ESFORCO,
                 usar_fallback: bool | None = None):
        self.dados = dados
        self.cliente = cliente
        self.modelo = modelo
        self.max_passos = max(1, int(max_passos))
        self.esforco = esforco
        self.usar_fallback = (modelo in MODELOS_COM_FALLBACK if usar_fallback is None
                              else usar_fallback)
        self.ferramentas = {
            "listar_dimensoes": self.listar_dimensoes,
            "consultar_indicadores": self.consultar_indicadores,
            "correlacao_defasagem": self.correlacao_defasagem,
            "segmentos_risco": self.segmentos_risco,
            "evolucao_inadimplencia": self.evolucao_inadimplencia,
            "benchmark_agibank": self.benchmark_agibank,
        }

    # --- ferramentas (só leem self.dados) ---------------------------------------
    def listar_dimensoes(self) -> dict:
        scr = self.dados.scr
        return {
            "series_macro": [c for c in self.dados.macro.columns if c != "data"],
            "ocupacoes": sorted(scr["ocupacao"].dropna().astype(str).unique().tolist()),
            "produtos": sorted(scr["produto"].dropna().astype(str).unique().tolist()),
            "mes_mais_recente_scr": str(pd.Timestamp(scr["data_base"].max()).date()),
            "indicadores_disponiveis": list(self.dados.fatos),
            "trimestres_agibank": self.dados.comparativo.index.astype(str).tolist(),
        }

    def consultar_indicadores(self, chaves: list[str] | None = None) -> list[dict]:
        fatos = self.dados.fatos
        escolhidos = chaves or list(fatos)
        desconhecidas = [c for c in escolhidos if c not in fatos]
        if desconhecidas:
            raise ValueError(f"indicadores inexistentes: {desconhecidas}. Use listar_dimensoes.")
        return [{"chave": c, "descricao": fatos[c]["descricao"],
                 "valor": fatos[c]["valor_formatado"], "referencia": fatos[c]["referencia"],
                 "fonte": fatos[c]["fonte"]} for c in escolhidos]

    def correlacao_defasagem(self, x: str, y: str, max_lag: int = 12) -> dict:
        macro = self.dados.macro
        for coluna in (x, y):
            if coluna not in macro.columns or coluna == "data":
                opcoes = [c for c in macro.columns if c != "data"]
                raise ValueError(f"série '{coluna}' não existe. Opções: {opcoes}")
        max_lag = min(max(int(max_lag), 1), 24)
        tabela = _correlacao_defasagem(macro, x=x, y=y, max_lag=max_lag)
        lag, r = _melhor_defasagem_lag(tabela, "corr_variacao")
        return {"melhor_defasagem_meses": lag, "correlacao": round(r, 3),
                "tabela": _tabela(tabela, linhas=max_lag + 1)}

    def segmentos_risco(self, ocupacao: str | None = None, topo: int = 8,
                        ordenar_por: str = "inadimplencia_%") -> dict:
        if ordenar_por not in ORDENACOES:
            raise ValueError(f"ordenar_por deve ser um de {ORDENACOES}")
        topo = min(max(int(topo), 1), MAX_LINHAS_FERRAMENTA)
        scr = self.dados.scr
        mes = scr["data_base"].max()
        base = scr[scr["ocupacao"] == ocupacao] if ocupacao else scr
        if base.empty:
            raise ValueError(f"ocupação '{ocupacao}' sem dados. Use listar_dimensoes.")
        tabela = _segmentos_risco_scr(base, mes, topo=topo, ordenar_por=ordenar_por)
        return {"mes_referencia": str(pd.Timestamp(mes).date()), "segmentos": _tabela(tabela, topo)}

    def evolucao_inadimplencia(self, ocupacao: str, produtos: list[str],
                               ultimos_meses: int = 12) -> dict:
        ultimos_meses = min(max(int(ultimos_meses), 3), 24)
        tabela = _evolucao_scr(self.dados.scr, ocupacao, list(produtos)).tail(ultimos_meses)
        if tabela.empty:
            raise ValueError("combinação ocupação/produtos sem dados. Use listar_dimensoes.")
        return {"unidade": "% da carteira inadimplente", "serie": _tabela(tabela, ultimos_meses)}

    def benchmark_agibank(self, trimestre: str | None = None) -> dict:
        resultado = {"comparativo": _tabela(self.dados.comparativo)}
        if trimestre:
            if trimestre not in self.dados.sensibilidade:
                raise ValueError(f"trimestre '{trimestre}' sem sensibilidade. "
                                 f"Opções: {list(self.dados.sensibilidade)}")
            resultado["sensibilidade"] = _tabela(self.dados.sensibilidade[trimestre])
        return resultado

    # --- loop do agente ---------------------------------------------------------
    def _chamar_modelo(self, mensagens: list, ultimo_passo: bool):
        parametros = dict(
            model=self.modelo, max_tokens=MAX_TOKENS_PASSO, system=SISTEMA_AGENTE,
            tools=DEFINICOES_FERRAMENTAS, messages=mensagens,
            output_config={"effort": self.esforco},
            cache_control={"type": "ephemeral"},  # reaproveita o prefixo entre os passos
        )
        if ultimo_passo:  # no último passo o modelo precisa responder com o que já tem
            parametros["tool_choice"] = {"type": "none"}
        if self.usar_fallback:
            return self.cliente.beta.messages.create(**parametros, betas=[BETA_FALLBACK],
                                                     fallbacks="default")
        return self.cliente.messages.create(**parametros)

    def perguntar(self, pergunta: str, verbose: bool = False) -> dict:
        """Roda o ciclo: modelo pede ferramenta -> código executa -> devolve resultado -> ...
        até o modelo responder em texto ou atingir o limite de passos."""
        pergunta = (pergunta or "").strip()
        if not pergunta:
            raise ValueError("pergunta vazia")
        if len(pergunta) > MAX_CARACTERES_PERGUNTA:
            raise ValueError(f"pergunta acima de {MAX_CARACTERES_PERGUNTA} caracteres")

        mensagens = [{"role": "user", "content": pergunta}]
        trilha, resultados_brutos = [], []
        uso = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}

        for passo in range(1, self.max_passos + 1):
            resposta = self._chamar_modelo(mensagens, ultimo_passo=passo == self.max_passos)
            for chave in uso:
                uso[chave] += getattr(resposta.usage, chave, 0) or 0

            if resposta.stop_reason in ("refusal", "max_tokens"):
                aviso = ("O modelo recusou a pergunta." if resposta.stop_reason == "refusal"
                         else "A resposta passou do limite de tokens por passo.")
                return {"resposta": None, "numeros_nao_verificados": [], "aviso": aviso,
                        "trilha": trilha, "passos": passo, "uso": uso}

            if resposta.stop_reason != "tool_use":          # o modelo decidiu responder
                texto = "".join(b.text for b in resposta.content if b.type == "text").strip()
                suspeitos = numeros_sem_origem(texto, resultados_brutos + [pergunta])
                return {"resposta": texto, "numeros_nao_verificados": suspeitos,
                        "aviso": None if not suspeitos else
                                 "Há números que não saíram de nenhuma ferramenta: revise antes de usar.",
                        "trilha": trilha, "passos": passo, "uso": uso}

            # O modelo pediu uma ou mais ferramentas: executa todas e devolve numa mensagem só.
            mensagens.append({"role": "assistant", "content": resposta.content})
            blocos_resultado = []
            for bloco in resposta.content:
                if bloco.type != "tool_use":
                    continue
                funcao = self.ferramentas.get(bloco.name)
                try:
                    if funcao is None:
                        raise ValueError(f"ferramenta desconhecida: {bloco.name}")
                    saida = json.dumps(funcao(**(bloco.input or {})), ensure_ascii=False)
                    erro = False
                except Exception as e:                       # o erro volta para o modelo corrigir
                    saida, erro = f"ERRO: {type(e).__name__}: {e}", True
                resultados_brutos.append(saida)
                trilha.append({"passo": passo, "ferramenta": bloco.name,
                               "argumentos": bloco.input, "erro": erro})
                if verbose:
                    print(f"  passo {passo}: {bloco.name}({bloco.input}){'  ⚠️ erro' if erro else ''}")
                blocos_resultado.append({"type": "tool_result", "tool_use_id": bloco.id,
                                         "content": saida, "is_error": erro})
            mensagens.append({"role": "user", "content": blocos_resultado})

        return {"resposta": None, "numeros_nao_verificados": [], "trilha": trilha,
                "passos": self.max_passos, "uso": uso,
                "aviso": f"O agente não concluiu em {self.max_passos} passos."}


def criar_agente(dados: DadosAgente, *, chave: str | None = None, cliente=None,
                 modelo: str | None = None, max_passos: int = MAX_PASSOS_AGENTE,
                 esforco: str = ESFORCO) -> AgenteCredito:
    """Monta o agente. Sem `cliente`, cria um com a chave informada ou ANTHROPIC_API_KEY."""
    if cliente is None:
        chave = chave or os.environ.get("ANTHROPIC_API_KEY")
        if not chave:
            raise RuntimeError("sem chave de API: defina ANTHROPIC_API_KEY ou passe `chave=`.")
        import anthropic  # importado só aqui: carregar os dados não exige o SDK
        cliente = anthropic.Anthropic(api_key=chave, max_retries=2, timeout=60)
    return AgenteCredito(dados, cliente, modelo=modelo or os.environ.get("MODELO_IA", MODELO_PADRAO),
                         max_passos=max_passos, esforco=esforco)
