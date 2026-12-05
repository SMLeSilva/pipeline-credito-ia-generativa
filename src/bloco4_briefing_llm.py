# ARQUIVO GERADO A PARTIR DO NOTEBOOK — NÃO EDITE AQUI
# Fonte: data-engine-macro-benchmarking.ipynb, BLOCO 4. Edite o notebook no Kaggle; este arquivo é regenerado pelo GitHub Actions.

# ==============================================================================
# BLOCO 4 — CAMADA DE IA: BRIEFING EXECUTIVO E RÉGUA DE COBRANÇA
# ------------------------------------------------------------------------------
# Rode DEPOIS dos Blocos 1, 2 e 3. Este bloco não busca dados: ele lê os
# resultados dos outros blocos e os transforma em texto.
#   • Números: sempre calculados em código (nunca pela IA).
#   • Texto: escrito pela IA (Claude) ou, sem chave de API, por regras locais.
#   • Toda saída da IA passa por checagens antes de ser usada.
# ==============================================================================
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

try:
    from IPython.display import Markdown, display
except ImportError:  # fora do Jupyter
    Markdown, display = str, print


# ------------------------------------------------------------------------------
# 0. CONFIGURAÇÃO
# ------------------------------------------------------------------------------
MODELO_IA = "claude-sonnet-5-5"
USAR_IA = True                 # tenta a API se houver chave; senão usa regras locais
MAX_TOKENS_IA = 4000           # inclui o raciocínio interno do modelo
ARQUIVO_JSON = "briefing_risco.json"
SEMENTE = 42
OCUPACAO_FOCO = "Aposentado/pensionista"

# Limiares das regras locais (parâmetros de negócio, ajustáveis)
LIMIAR_ATRASO_PP = 0.10       # alta do atraso 15–90 que torna a cobrança preventiva prioridade Alta
LIMIAR_ATRASO_REL = 0.10      # ...ou alta relativa de 10%
JURO_REAL_RESTRITIVO = 5.0    # juro real acima disso (% a.a.) = política monetária restritiva

# Indicadores da tabela principal do briefing (o resto vai para o anexo)
PRINCIPAIS = ["selic", "juro_real", "inad_pf_sgs", "inad_pf_var12", "npl_aposentados",
              "npl_consignado_aposentados", "inadimplente_produto_risco", "agi_npl_total",
              "benchmark_mix", "cobertura"]

# Política de cobrança: a mensagem só oferece condição especial se ela existir
POLITICA_COBRANCA = {
    "condicao_especial_disponivel": False,
    "texto_condicao_especial": "",  # ex.: "Temos condições especiais para quitação à vista."
}

# Probabilidade de a dívida virar perda, por estágio de atraso.
# PREMISSAS ILUSTRATIVAS: calibrar com dados internos de rolagem da carteira.
PROB_PERDA_POR_ESTAGIO = {1: 0.05, 2: 0.25, 3: 0.60}

ESTAGIOS = {
    1: {"nome": "Lembrete (1–30 dias)", "tom": "Informativo e acolhedor", "canal": "WhatsApp"},
    2: {"nome": "Renegociação (31–90 dias)", "tom": "Parceria", "canal": "WhatsApp"},
    3: {"nome": "Recuperação (90+ dias)", "tom": "Apoio, com atendimento humano",
        "canal": "Telefone + WhatsApp"},
}


# ------------------------------------------------------------------------------
# 1. UTILITÁRIOS
# ------------------------------------------------------------------------------
def _br(valor: float, casas: int = 2, sinal: bool = False) -> str:
    texto = f"{valor:+,.{casas}f}" if sinal else f"{valor:,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def _reais(valor: float) -> str:
    if abs(valor) >= 1e12:
        return f"R$ {_br(valor / 1e12, 2)} tri"
    if abs(valor) >= 1e9:
        return f"R$ {_br(valor / 1e9, 1)} bi"
    if abs(valor) >= 1e6:
        return f"R$ {_br(valor / 1e6, 1)} mi"
    return f"R$ {_br(valor, 2)}"


def _sem_acento(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in texto if not unicodedata.combining(c)).lower()


def obter_chave_api() -> str | None:
    """Lê a chave da variável de ambiente ou dos Secrets do Colab. Nunca no código."""
    chave = os.environ.get("ANTHROPIC_API_KEY")
    if not chave:
        try:
            from google.colab import userdata  # type: ignore
            chave = userdata.get("ANTHROPIC_API_KEY")
        except Exception:
            chave = None
    return chave or None


# ------------------------------------------------------------------------------
# 2. FATOS: OS NÚMEROS QUE O BRIEFING PODE CITAR (todos vindos dos blocos)
# ------------------------------------------------------------------------------
@dataclass
class Fato:
    chave: str
    descricao: str
    valor: float
    unidade: Literal["%", "p.p.", "R$", "meses", "×", "r", "n"]
    referencia: str
    fonte: str
    casas: int = 2  # casas decimais na exibição

    def formatado(self) -> str:
        if self.unidade == "%":
            return f"{_br(self.valor, self.casas)}%"
        if self.unidade == "p.p.":
            return f"{_br(self.valor, 2, sinal=True)} p.p."
        if self.unidade == "R$":
            return _reais(self.valor)
        if self.unidade == "meses":
            return f"{int(round(self.valor))} meses"
        if self.unidade == "×":
            return f"{_br(self.valor, 1)}×"
        if self.unidade == "n":
            return f"{int(round(self.valor))}"
        return _br(self.valor, 2, sinal=True)  # correlação


def _ultimo(df: pd.DataFrame, coluna: str) -> tuple[float, pd.Timestamp]:
    s = df.set_index("data")[coluna].dropna()
    return float(s.iloc[-1]), s.index[-1]


def _fatos_bloco1(ns: dict, fatos: list[Fato]) -> None:
    df = ns.get("df_macro")
    if df is None:
        print("⚠️  Bloco 1 (df_macro) não encontrado: briefing sem a parte macro.")
        return
    fonte = "BCB/SGS (Bloco 1)"
    selic, d_selic = _ultimo(df, "selic_meta")
    fatos.append(Fato("selic", "Selic meta", selic, "%", d_selic.strftime("%m/%Y"), fonte))
    if "juro_real" in df:
        real, d_real = _ultimo(df, "juro_real")
        fatos.append(Fato("juro_real", "Juro real ex-post", real, "%", d_real.strftime("%m/%Y"), fonte))
    inad, d_inad = _ultimo(df, "inad_total_pf")
    fatos.append(Fato("inad_pf_sgs", "Inadimplência PF total do mercado (BCB, série 21084)", inad, "%",
                      d_inad.strftime("%m/%Y"), fonte))
    serie = df.set_index("data")["inad_total_pf"].dropna()
    if len(serie) > 12:
        fatos.append(Fato("inad_pf_var12", "Variação da inadimplência PF em 12 meses",
                          float(serie.iloc[-1] - serie.iloc[-13]), "p.p.",
                          d_inad.strftime("%m/%Y"), fonte))

    tabela = ns.get("tabela_defasagem")
    if tabela is not None:
        corr = tabela["corr_variacao"].dropna()
        lag = int(corr.idxmax())
        fatos.append(Fato("defasagem", "Defasagem histórica Selic → inadimplência",
                          lag, "meses", "histórico", fonte))
        fatos.append(Fato("corr_defasagem", "Correlação nessa defasagem", float(corr.loc[lag]),
                          "r", "histórico", fonte))
        selic_s = df.set_index("data")["selic_meta"].dropna()
        if len(selic_s) > lag:
            fatos.append(Fato("selic_var_defasagem", f"Variação da Selic nos últimos {lag} meses",
                              float(selic_s.iloc[-1] - selic_s.iloc[-1 - lag]), "p.p.",
                              d_selic.strftime("%m/%Y"), fonte))


def _taxa_scr(base: pd.DataFrame, numerador: str = "carteira_inadimplencia") -> float:
    return float(base[numerador].sum() / base["carteira_ativa"].sum() * 100)


def _fatos_bloco2(ns: dict, fatos: list[Fato], contexto: dict) -> None:
    kpis = ns.get("kpis_carteira")
    if kpis is None:
        print("⚠️  Bloco 2 (kpis_carteira) não encontrado: briefing sem a parte da carteira.")
        return
    ref, fonte = kpis["mes_referencia"], "SCR.data/BCB (Bloco 2)"
    fatos += [
        Fato("npl_pf_scr", "Inadimplência PF total do mercado (base SCR.data, cálculo próprio)",
             kpis["npl_pf_mercado_pct"], "%", ref, fonte),
        Fato("npl_aposentados", "Inadimplência dos aposentados (mercado)",
             kpis["npl_aposentados_pct"], "%", ref, fonte),
        Fato("carteira_aposentados", "Carteira dos aposentados (mercado)",
             kpis["carteira_aposentados_reais"], "R$", ref, fonte),
        Fato("inadimplente_aposentados", "Saldo inadimplente dos aposentados",
             kpis["carteira_inadimplente_aposentados_reais"], "R$", ref, fonte),
        Fato("npl_produto_risco", f"Inadimplência em {kpis['produto_maior_risco']} (aposentados)",
             kpis["npl_produto_maior_risco_pct"], "%", ref, fonte),
        Fato("inadimplente_produto_risco",
             f"Saldo inadimplente em {kpis['produto_maior_risco']} (aposentados)",
             kpis["inadimplente_produto_maior_risco_reais"], "R$", ref, fonte),
    ]
    if kpis["produto_maior_taxa"] != kpis["produto_maior_risco"]:  # evita linha repetida
        fatos.append(Fato("npl_produto_taxa",
                          f"Inadimplência em {kpis['produto_maior_taxa']} (aposentados)",
                          kpis["npl_produto_maior_taxa_pct"], "%", ref, fonte))
    contexto.update({
        "produto_maior_risco": kpis["produto_maior_risco"],
        "produto_maior_taxa": kpis["produto_maior_taxa"],
        "faixa_renda_critica": kpis["faixa_renda_critica"],
        "mes_referencia_carteira": ref,
    })

    df = ns.get("df_scr")
    if df is None:
        return
    mes = df["data_base"].max()
    ap = df[(df["data_base"] == mes) & (df["ocupacao"] == OCUPACAO_FOCO)]
    consig = ap[ap["produto"] == "Consignado"]
    if not consig.empty:
        npl_consig = _taxa_scr(consig)
        fatos.append(Fato("npl_consignado_aposentados", "Inadimplência no consignado (aposentados)",
                          npl_consig, "%", ref, fonte))
        fatos.append(Fato("razao_taxa_consignado",
                          f"Risco de {kpis['produto_maior_taxa']} em relação ao consignado",
                          kpis["npl_produto_maior_taxa_pct"] / npl_consig, "×", ref, fonte))
        contexto["mix_aposentados"] = (ap.groupby("produto", observed=True)["carteira_ativa"].sum()
                                       / ap["carteira_ativa"].sum()).to_dict()
    mes_12 = mes - pd.DateOffset(months=12)
    ap_12 = df[(df["data_base"] == mes_12) & (df["ocupacao"] == OCUPACAO_FOCO)]
    if not ap.empty and not ap_12.empty and ap["vencido_15_90"].notna().any():
        fatos.append(Fato("atraso_inicial", "Atraso 15–90 dias dos aposentados",
                          _taxa_scr(ap, "vencido_15_90"), "%", ref, fonte))
        fatos.append(Fato("atraso_inicial_12m", "Atraso 15–90 dias dos aposentados há 12 meses",
                          _taxa_scr(ap_12, "vencido_15_90"), "%", mes_12.strftime("%m/%Y"), fonte))


def _fatos_bloco3(ns: dict, fatos: list[Fato], contexto: dict) -> None:
    """Lê `kpis_agibank`, gerado pelo Bloco 3 (benchmark Agibank × mercado)."""
    agi = ns.get("kpis_agibank")
    if agi is None:
        print("ℹ️  Bloco 3 (kpis_agibank) não encontrado: briefing sem a comparação Agibank × mercado.")
        return
    per, fonte = agi["periodo"], agi.get("fonte", "Bloco 3")
    fatos += [
        Fato("agi_npl_total", "Inadimplência total do Agibank", agi["npl_total_pct"], "%", per, fonte,
             casas=1),
        Fato("mercado_npl_total_mesmo_periodo",
             "Inadimplência PF crédito livre do mercado (BCB, série 21112), mesmo trimestre",
             agi["npl_mercado_pf_pct"], "%", per, fonte),
    ]
    if agi.get("referencia_do_banco_pct") is not None:
        fatos.append(Fato("referencia_do_banco", "Referência de mercado citada pelo Agibank",
                          agi["referencia_do_banco_pct"], "%", per, "Teleconferência do Agibank",
                          casas=1))
    if agi.get("benchmark_mix_pct") is not None:
        fatos += [
            Fato("benchmark_mix", "Inadimplência esperada para o mix do Agibank (mercado)",
                 agi["benchmark_mix_pct"], "%", per, fonte),
            Fato("efeito_mix", "Diferença explicada pelo mix de produtos",
                 agi["efeito_mix_pp"], "p.p.", per, fonte),
            Fato("efeito_gestao", "Diferença explicada pela gestão de risco (cenário base)",
                 agi["efeito_gestao_pp"], "p.p.", per, fonte),
        ]
        if agi.get("efeito_gestao_min_pp") is not None:
            fatos += [
                Fato("efeito_gestao_min", "Efeito gestão — menor valor na sensibilidade",
                     agi["efeito_gestao_min_pp"], "p.p.", per, fonte),
                Fato("efeito_gestao_max", "Efeito gestão — maior valor na sensibilidade",
                     agi["efeito_gestao_max_pp"], "p.p.", per, fonte),
            ]
            contexto["conclusao_gestao"] = agi.get("conclusao_gestao")
        if agi.get("efeito_gestao_medio_pp") is not None:
            n = agi["trimestres_analisados"]
            fatos += [
                Fato("efeito_gestao_medio", f"Efeito gestão médio em {n} trimestres",
                     agi["efeito_gestao_medio_pp"], "p.p.", f"últimos {n} trimestres", fonte),
                Fato("trimestres_abaixo", f"Trimestres abaixo do benchmark (de {n})",
                     agi["trimestres_abaixo_benchmark"], "n", f"últimos {n} trimestres", fonte),
                Fato("trimestres_analisados", "Trimestres analisados no benchmark",
                     n, "n", f"últimos {n} trimestres", fonte),
            ]
            contexto["conclusao_gestao_tempo"] = agi.get("conclusao_gestao_tempo")
    if agi.get("var_12m_agibank_pp") is not None:
        fatos += [
            Fato("agi_var12_pp", "Variação da inadimplência do Agibank em 12 meses",
                 agi["var_12m_agibank_pp"], "p.p.", per, fonte),
            Fato("agi_var12_rel", "Variação relativa da inadimplência do Agibank em 12 meses",
                 agi["var_12m_agibank_rel_pct"], "%", per, fonte, casas=0),
        ]
        if agi.get("var_12m_mercado_pp") is not None:
            fatos += [
                Fato("merc_var12_pp", "Variação do crédito livre PF em 12 meses",
                     agi["var_12m_mercado_pp"], "p.p.", per, fonte),
                Fato("merc_var12_rel", "Variação relativa do crédito livre PF em 12 meses",
                     agi["var_12m_mercado_rel_pct"], "%", per, fonte, casas=0),
            ]
    if agi.get("cobertura_pct") is not None:
        fatos.append(Fato("cobertura", "Cobertura do Agibank (provisões ÷ carteira 90+)",
                          agi["cobertura_pct"], "%", per, fonte, casas=0))
        if agi.get("cobertura_anterior_pct") is not None:
            fatos.append(Fato("cobertura_anterior", "Cobertura do Agibank no trimestre anterior",
                              agi["cobertura_anterior_pct"], "%",
                              agi.get("periodo_cobertura_anterior") or "trimestre anterior", fonte,
                              casas=0))
    if agi.get("npl_consignado_inss_pct") is not None:  # só se o banco divulgar
        fatos += [
            Fato("agi_npl_consignado", "Inadimplência do Agibank no consignado INSS",
                 agi["npl_consignado_inss_pct"], "%", per, fonte),
            Fato("mercado_npl_consignado_mesmo_periodo",
                 "Inadimplência do mercado no consignado INSS no mesmo período",
                 agi["npl_mercado_consignado_inss_pct"], "%", per, fonte),
        ]
    contexto["periodo_agibank"] = per


def montar_kpis(ns: dict) -> tuple[dict[str, Fato], dict]:
    fatos: list[Fato] = []
    contexto: dict = {}
    _fatos_bloco1(ns, fatos)
    _fatos_bloco2(ns, fatos, contexto)
    _fatos_bloco3(ns, fatos, contexto)
    if not fatos:
        raise RuntimeError("Nenhum resultado dos Blocos 1, 2 ou 3 foi encontrado. Rode-os antes.")
    return {f.chave: f for f in fatos}, contexto


# ------------------------------------------------------------------------------
# 3. CONTRATO DO TEXTO (o que a IA ou as regras locais devem devolver)
# ------------------------------------------------------------------------------
class Recomendacao(BaseModel):
    titulo: str = Field(min_length=3, max_length=90)
    descricao: str = Field(min_length=10, max_length=450)
    prioridade: Literal["Alta", "Média", "Baixa"]
    evidencia: str = Field(min_length=3, max_length=250)


class TextoBriefing(BaseModel):
    leitura_geral: str = Field(min_length=20, max_length=800)
    ponto_de_atencao: str = Field(min_length=20, max_length=600)
    perspectiva: str = Field(min_length=20, max_length=600)
    recomendacoes: list[Recomendacao] = Field(min_length=2, max_length=4)


# JSON Schema enviado à API (saída estruturada nativa: output_config.format)
SCHEMA_TEXTO_BRIEFING = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "leitura_geral": {"type": "string"},
        "ponto_de_atencao": {"type": "string"},
        "perspectiva": {"type": "string"},
        "recomendacoes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "titulo": {"type": "string"},
                    "descricao": {"type": "string"},
                    "prioridade": {"type": "string", "enum": ["Alta", "Média", "Baixa"]},
                    "evidencia": {"type": "string"},
                },
                "required": ["titulo", "descricao", "prioridade", "evidencia"],
            },
        },
    },
    "required": ["leitura_geral", "ponto_de_atencao", "perspectiva", "recomendacoes"],
}

SCHEMA_MENSAGEM = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"corpo_mensagem": {"type": "string"}},
    "required": ["corpo_mensagem"],
}


# ------------------------------------------------------------------------------
# 4. CHECAGEM DE NÚMEROS: a IA só pode citar números que estão nos fatos
# ------------------------------------------------------------------------------
_NUMERO = re.compile(r"(?<![\w/])(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(?![\w/])")
CONSTANTES_PERMITIDAS = {1, 2, 3, 4, 12, 15, 30, 31, 90}  # faixas de atraso, contagens, "12 meses"


def _para_float(token: str) -> float:
    if "," in token:
        return float(token.replace(".", "").replace(",", "."))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        return float(token.replace(".", ""))
    return float(token)


def numeros_nao_autorizados(texto: str, fatos: dict[str, Fato]) -> list[str]:
    """Devolve os números do texto que não vêm dos fatos.

    Números seguidos de '%' ou 'p.p.' precisam bater com um fato percentual
    (assim "reduzir em 15%" é barrado mesmo que 15 apareça em "15–90 dias").
    """
    de_fatos: list[float] = []
    for f in fatos.values():
        v = f.valor
        de_fatos += [v / 1e12, v / 1e9, v / 1e6] if f.unidade == "R$" else [v, abs(v)]
    ano = datetime.now().year
    gerais = de_fatos + list(CONSTANTES_PERMITIDAS) + [ano - 1, ano, ano + 1]
    invalidos = []
    for m in _NUMERO.finditer(texto):
        n = _para_float(m.group(1))
        unidade = re.match(r"\s*(%|p\.\s?p\.)", texto[m.end():])
        permitidos = de_fatos if unidade else gerais
        if not any(abs(n - p) <= max(0.051, abs(p) * 0.005) for p in permitidos):
            invalidos.append(m.group(1) + (unidade.group(0) if unidade else ""))
    return invalidos


# ------------------------------------------------------------------------------
# 5. CHAMADA À API (SDK oficial + saída estruturada)
# ------------------------------------------------------------------------------
def chamar_claude(sistema: str, usuario: str, schema: dict, chave: str,
                  max_tokens: int = MAX_TOKENS_IA) -> dict:
    """Chama o Claude exigindo JSON no schema. Levanta exceção com o motivo se falhar."""
    import anthropic  # pip install -U anthropic

    cliente = anthropic.Anthropic(api_key=chave, max_retries=2, timeout=90)
    parametros = dict(model=MODELO_IA, max_tokens=max_tokens, system=sistema,
                      messages=[{"role": "user", "content": usuario}])
    formato = {"format": {"type": "json_schema", "schema": schema}}
    try:
        resposta = cliente.messages.create(**parametros, output_config=formato)
    except TypeError:  # SDK antigo, sem o argumento output_config
        resposta = cliente.messages.create(**parametros, extra_body={"output_config": formato})

    if resposta.stop_reason == "refusal":
        raise RuntimeError("o modelo recusou a solicitação")
    if resposta.stop_reason == "max_tokens":
        raise RuntimeError(f"resposta cortada pelo limite de {max_tokens} tokens")
    texto = next((b.text for b in resposta.content if b.type == "text"), None)
    if texto is None:
        raise RuntimeError("resposta sem bloco de texto")
    return json.loads(texto)


# ------------------------------------------------------------------------------
# 6. BRIEFING EXECUTIVO
# ------------------------------------------------------------------------------
@dataclass
class Briefing:
    fatos: list[dict]
    contexto: dict
    texto: dict
    origem: str
    motivo_regras_locais: str | None = None
    gerado_em: str = field(default_factory=lambda: datetime.now().strftime("%d/%m/%Y %H:%M"))


def _txt(fatos: dict[str, Fato], chave: str) -> str:
    return fatos[chave].formatado()


def texto_briefing_local(fatos: dict[str, Fato], contexto: dict) -> TextoBriefing:
    """Texto montado por regras a partir dos fatos. Sem números inventados."""
    f = fatos
    partes = []
    if "inad_pf_sgs" in f:
        trecho = (f"A inadimplência PF total do mercado está em {_txt(f, 'inad_pf_sgs')} "
                  f"({f['inad_pf_sgs'].referencia})")
        if "inad_pf_var12" in f:
            trecho += f", {_txt(f, 'inad_pf_var12')} em 12 meses"
        partes.append(trecho + ".")
    if "npl_aposentados" in f:
        trecho = (f"Entre aposentados e pensionistas, a taxa é {_txt(f, 'npl_aposentados')}")
        if "npl_consignado_aposentados" in f:
            trecho += (f", sustentada pelo consignado ({_txt(f, 'npl_consignado_aposentados')})")
        partes.append(trecho + ".")
    if "agi_npl_total" in f:
        trecho = (f"No {f['agi_npl_total'].referencia}, o Agibank reportou "
                  f"{_txt(f, 'agi_npl_total')} de inadimplência, contra "
                  f"{_txt(f, 'mercado_npl_total_mesmo_periodo')} do crédito livre PF")
        if "benchmark_mix" in f:
            trecho += (f" e {_txt(f, 'benchmark_mix')} esperados para um banco com o mesmo mix "
                       f"de produtos")
        trecho += "."
        if "referencia_do_banco" in f:
            trecho += (f" (O banco cita {_txt(f, 'referencia_do_banco')} como média do crédito ao "
                       f"consumidor, medida próxima da PF total.)")
        conclusao = contexto.get("conclusao_gestao") or ""
        tempo = contexto.get("conclusao_gestao_tempo") or ""
        if "efeito_gestao_min" in f and conclusao:
            faixa = f"de {_txt(f, 'efeito_gestao_min')} a {_txt(f, 'efeito_gestao_max')}"
            per = f["agi_npl_total"].referencia
            if conclusao.startswith("robusta (melhor"):
                trecho += (f" No {per}, o banco ficou abaixo do esperado para o seu mix em todas as "
                           f"aproximações testadas ({faixa}).")
            elif conclusao.startswith("robusta (pior"):
                trecho += (f" No {per}, o banco ficou acima do esperado para o seu mix em todas as "
                           f"aproximações testadas ({faixa}).")
            else:
                trecho += (f" No {per}, o efeito da gestão vai {faixa} conforme as aproximações: não dá "
                           f"para afirmar que ela é melhor ou pior que a média.")
        if "efeito_gestao_medio" in f and tempo:
            n, k = int(f["trimestres_analisados"].valor), int(f["trimestres_abaixo"].valor)
            if tempo == "oscila em torno da média":
                trecho += (f" Ao longo de {n} trimestres, porém, o desempenho oscila em torno da média "
                           f"(abaixo do benchmark em {k} de {n}; efeito médio de "
                           f"{_txt(f, 'efeito_gestao_medio')}): a vantagem estrutural vem do mix.")
            else:
                trecho += (f" Ao longo de {n} trimestres, o desempenho é {tempo.replace('que a média ', '')} "
                           f"(abaixo do benchmark em {k} de {n}; efeito médio de "
                           f"{_txt(f, 'efeito_gestao_medio')}).")
        partes.append(trecho)
    leitura = " ".join(partes) or "Dados insuficientes para a leitura geral."

    if "inadimplente_produto_risco" in f:
        atencao = (f"O maior saldo inadimplente dos aposentados está em "
                   f"{contexto['produto_maior_risco']}: {_txt(f, 'inadimplente_produto_risco')}, "
                   f"com taxa de {_txt(f, 'npl_produto_risco')}.")
        if "razao_taxa_consignado" in f:
            alvo = ("Nesse produto" if contexto["produto_maior_taxa"] == contexto["produto_maior_risco"]
                    else f"Em {contexto['produto_maior_taxa']}")
            atencao += f" {alvo}, o risco é {_txt(f, 'razao_taxa_consignado')} o do consignado."
    else:
        atencao = "Sem dados de carteira para apontar o ponto de atenção."

    persp, alivio, pressao = [], [], []
    if "selic_var_defasagem" in f:
        var = f["selic_var_defasagem"].valor
        lag = int(f["defasagem"].valor)
        if abs(var) < 0.005:
            persp.append(f"A Selic ficou estável nos últimos {lag} meses.")
        elif var < 0:
            persp.append(f"A Selic caiu {_br(abs(var))} p.p. nos últimos {lag} meses, o que costuma "
                         f"aliviar a inadimplência PF cerca de {lag} meses depois "
                         f"(r = {_txt(f, 'corr_defasagem')}).")
            alivio.append("juros em queda")
        else:
            persp.append(f"A Selic subiu {_br(var)} p.p. nos últimos {lag} meses, o que costuma "
                         f"pressionar a inadimplência PF cerca de {lag} meses depois "
                         f"(r = {_txt(f, 'corr_defasagem')}).")
            pressao.append("juros em alta")
    freios = []
    if "juro_real" in f and f["juro_real"].valor > JURO_REAL_RESTRITIVO:
        freios.append(f"o juro real segue em {_txt(f, 'juro_real')}")
        pressao.append("juro real alto")
    if "inad_pf_var12" in f and f["inad_pf_var12"].valor > 0:
        freios.append(f"a inadimplência PF ainda subiu {_txt(f, 'inad_pf_var12')} em 12 meses")
        pressao.append("inadimplência em alta")
    if "atraso_inicial" in f:
        hoje, antes = f["atraso_inicial"].valor, f["atraso_inicial_12m"].valor
        sentido = "subiu" if hoje > antes else "caiu"
        freios.append(f"o atraso de 15–90 dias dos aposentados {sentido} de "
                      f"{_txt(f, 'atraso_inicial_12m')} para {_txt(f, 'atraso_inicial')}")
        (pressao if hoje > antes else alivio).append("atraso inicial")
    if freios:
        persp.append(("Mas " if alivio else "Além disso, ") + "; ".join(freios) + ".")
    if alivio and pressao:
        persp.append("Leitura: sinais mistos — alívio gradual à frente, com pressão ainda presente.")
    elif pressao:
        persp.append("Leitura: pressão predominante nos próximos meses.")
    elif alivio:
        persp.append("Leitura: tendência de alívio nos próximos meses.")
    perspectiva = " ".join(persp) or "Sem dados para a perspectiva."

    recs = recomendacoes_locais(f, contexto)
    return TextoBriefing(leitura_geral=leitura, ponto_de_atencao=atencao,
                         perspectiva=perspectiva, recomendacoes=recs)


def recomendacoes_locais(f: dict[str, Fato], contexto: dict) -> list[Recomendacao]:
    recs: list[Recomendacao] = []
    if "atraso_inicial" in f and f["atraso_inicial"].valor > f["atraso_inicial_12m"].valor:
        hoje, antes = f["atraso_inicial"].valor, f["atraso_inicial_12m"].valor
        relevante = (hoje - antes) >= LIMIAR_ATRASO_PP or (hoje / antes - 1) >= LIMIAR_ATRASO_REL
        evidencia = (f"Atraso 15–90 dias dos aposentados: {_txt(f, 'atraso_inicial_12m')} → "
                     f"{_txt(f, 'atraso_inicial')} em 12 meses.")
        if relevante:
            recs.append(Recomendacao(
                titulo="Reforçar a cobrança preventiva",
                descricao="Antecipar o contato com clientes de 1 a 30 dias de atraso, antes que "
                          "o atraso vire inadimplência de 90+ dias.",
                prioridade="Alta", evidencia=evidencia))
        else:
            recs.append(Recomendacao(
                titulo="Monitorar o atraso inicial",
                descricao="A alta do atraso de 15–90 dias ainda é pequena: manter a régua preventiva "
                          "atual e reforçá-la se a alta ganhar força nos próximos meses.",
                prioridade="Média", evidencia=evidencia))
    if "inadimplente_produto_risco" in f:
        produto = contexto["produto_maior_risco"]
        recs.append(Recomendacao(
            titulo=f"Revisar a concessão de {produto.lower()}",
            descricao=f"Rever critérios de concessão (e limites, quando houver) de {produto.lower()} "
                      f"para aposentados, produto que concentra o maior saldo inadimplente do "
                      f"público no mercado (dado do SCR.data, não da carteira do banco).",
            prioridade="Alta",
            evidencia=f"{_txt(f, 'inadimplente_produto_risco')} inadimplentes, taxa de "
                      f"{_txt(f, 'npl_produto_risco')}."))
    gestao_ruim_agora = ("efeito_gestao" in f and f["efeito_gestao"].valor >= 0.25 and
                         ("efeito_gestao_min" not in f or f["efeito_gestao_min"].valor > 0))
    gestao_ruim_tempo = "efeito_gestao_medio" in f and f["efeito_gestao_medio"].valor >= 0.25
    if gestao_ruim_agora or gestao_ruim_tempo:
        recs.append(Recomendacao(
            titulo="Investigar inadimplência acima do esperado para o mix",
            descricao="Entender por que a inadimplência do banco supera a de um banco médio com a "
                      "mesma composição de carteira (safras recentes, consignado privado, canais).",
            prioridade="Alta",
            evidencia=f"Agibank {_txt(f, 'agi_npl_total')} × esperado para o mix "
                      f"{_txt(f, 'benchmark_mix')}."))
    if "cobertura_anterior" in f and f["cobertura"].valor < f["cobertura_anterior"].valor:
        recs.append(Recomendacao(
            titulo="Acompanhar a cobertura de provisões",
            descricao="Monitorar a relação entre provisões e carteira 90+, que reduz o colchão "
                      "para perdas se a inadimplência continuar subindo.",
            prioridade="Média",
            evidencia=f"Cobertura {_txt(f, 'cobertura_anterior')} → {_txt(f, 'cobertura')}."))
    if "agi_npl_consignado" in f and \
            f["agi_npl_consignado"].valor > f["mercado_npl_consignado_mesmo_periodo"].valor:
        recs.append(Recomendacao(
            titulo="Investigar o consignado acima do mercado",
            descricao="Entender por que a inadimplência do consignado INSS do banco está acima "
                      "da média do mercado (mix de safras, regiões ou perfil de margem).",
            prioridade="Alta",
            evidencia=f"Agibank {_txt(f, 'agi_npl_consignado')} × mercado "
                      f"{_txt(f, 'mercado_npl_consignado_mesmo_periodo')} ({f['agi_npl_consignado'].referencia})."))
    if "razao_taxa_consignado" in f and contexto.get("produto_maior_taxa") != "Consignado":
        recs.append(Recomendacao(
            titulo="Avaliar troca de dívida cara por consignado",
            descricao=f"Para clientes com {contexto['produto_maior_taxa'].lower()}, avaliar oferta "
                      f"de refinanciamento via consignado, respeitando a margem consignável.",
            prioridade="Média",
            evidencia=f"{contexto['produto_maior_taxa']}: "
                      f"{_txt(f, 'npl_produto_taxa' if 'npl_produto_taxa' in f else 'npl_produto_risco')}, "
                      f"{_txt(f, 'razao_taxa_consignado')} o consignado."))
    if "selic_var_defasagem" in f and f["selic_var_defasagem"].valor > 0:
        recs.append(Recomendacao(
            titulo="Preparar cenário de estresse",
            descricao="Simular o impacto de alta adicional da inadimplência nas provisões dos "
                      "próximos meses, considerando a defasagem histórica dos juros.",
            prioridade="Média",
            evidencia=f"Selic {_txt(f, 'selic_var_defasagem')} em {int(f['defasagem'].valor)} meses."))
    if not recs or len(recs) < 2:
        recs.append(Recomendacao(
            titulo="Monitorar indicadores mensalmente",
            descricao="Acompanhar inadimplência e atraso inicial por produto a cada divulgação do BCB.",
            prioridade="Baixa",
            evidencia="Rotina de acompanhamento."))
    ordem = {"Alta": 0, "Média": 1, "Baixa": 2}
    return sorted(recs, key=lambda r: ordem[r.prioridade])[:4]


SISTEMA_BRIEFING = """Você é analista sênior de risco de crédito de um banco brasileiro focado em \
aposentados e pensionistas do INSS. Escreva o texto de um briefing executivo mensal em português \
do Brasil, claro e objetivo, para a diretoria.

REGRAS OBRIGATÓRIAS
1. Use SOMENTE os números da lista FATOS, escritos exatamente como aparecem (mesma formatação). \
Não calcule, não arredonde de outro jeito e não crie números, percentuais, prazos ou metas novos.
2. Não invente políticas, produtos, eventos ou causas que não estejam nos FATOS ou no CONTEXTO. \
Quando sugerir uma causa, deixe claro que é hipótese.
3. Diferencie dado de mercado (SCR/SGS) de dado do Agibank. Só fale do Agibank se houver fatos dele.
4. Correlação não é causalidade: use "costuma anteceder", nunca "causa".
5. Há medidas diferentes de inadimplência de mercado (PF total, PF crédito livre, base SCR); \
sempre diga qual está usando. A comparação principal do Agibank é com o benchmark ajustado ao mix; \
se a sensibilidade mostrar que o sinal muda, não afirme que a gestão é melhor ou pior. Se o \
efeito gestão oscilar ao longo dos trimestres, diga que a vantagem estrutural vem do mix e que o \
último trimestre sozinho não comprova gestão superior.
6. leitura_geral: até 4 frases. ponto_de_atencao: até 2 frases. perspectiva: até 2 frases, olhando \
para os próximos meses. recomendacoes: de 2 a 4 ações concretas, sem números novos; em "evidencia", \
cite os fatos que sustentam a ação."""


def gerar_briefing(fatos: dict[str, Fato], contexto: dict) -> Briefing:
    motivo = None
    chave = obter_chave_api() if USAR_IA else None
    if not USAR_IA:
        motivo = "USAR_IA = False"
    elif not chave:
        motivo = "sem chave de API (defina ANTHROPIC_API_KEY ou o Secret do Colab)"
    else:
        lista = "\n".join(f"- {f.descricao}: {f.formatado()} ({f.referencia}; {f.fonte})"
                          for f in fatos.values())
        ctx = {k: v for k, v in contexto.items() if k != "mix_aposentados"}
        usuario = f"FATOS:\n{lista}\n\nCONTEXTO:\n{json.dumps(ctx, ensure_ascii=False)}"
        try:
            dados = chamar_claude(SISTEMA_BRIEFING, usuario, SCHEMA_TEXTO_BRIEFING, chave)
            texto = TextoBriefing.model_validate(dados)
            corpo = " ".join([texto.leitura_geral, texto.ponto_de_atencao, texto.perspectiva] +
                             [f"{r.titulo} {r.descricao} {r.evidencia}" for r in texto.recomendacoes])
            invalidos = numeros_nao_autorizados(corpo, fatos)
            if invalidos:
                raise ValueError(f"a IA citou números que não estão nos fatos: {invalidos}")
            return Briefing([asdict(f) for f in fatos.values()], contexto, texto.model_dump(),
                            origem=f"IA ({MODELO_IA})")
        except ValidationError as erro:
            motivo = f"texto da IA fora do contrato ({erro.error_count()} erro(s) de validação)"
        except Exception as erro:  # API, JSON, números inventados
            motivo = f"{type(erro).__name__}: {erro}"
    print(f"ℹ️  Briefing com regras locais — motivo: {motivo}")
    texto = texto_briefing_local(fatos, contexto)
    return Briefing([asdict(f) for f in fatos.values()], contexto, texto.model_dump(),
                    origem="Regras locais", motivo_regras_locais=motivo)


def _md(texto: str) -> str:
    """Escapa '$' para o Jupyter não ler 'R$ ... R$' como fórmula matemática."""
    return str(texto).replace("$", r"\$")


def renderizar_briefing(b: Briefing) -> str:
    icone = {"Alta": "🔴", "Média": "🟡", "Baixa": "🟢"}

    def linhas(fatos):
        return "\n".join(f"| {_md(f['descricao'])} | **{_md(Fato(**f).formatado())}** | "
                         f"{f['referencia']} | {_md(f['fonte'])} |" for f in fatos)

    principais = [f for f in b.fatos if f["chave"] in PRINCIPAIS]
    anexo = [f for f in b.fatos if f["chave"] not in PRINCIPAIS]
    linhas_rec = "\n".join(
        f"| {icone[r['prioridade']]} {r['prioridade']} | **{_md(r['titulo'])}** | "
        f"{_md(r['descricao'])} | {_md(r['evidencia'])} |"
        for r in b.texto["recomendacoes"])
    origem = b.origem + (f" — motivo: {b.motivo_regras_locais}" if b.motivo_regras_locais else "")
    t = b.texto
    return f"""
### 📊 Briefing executivo de risco de crédito — visão mensal

*Gerado em {b.gerado_em} · Texto: {_md(origem)}*

#### 1. Indicadores principais

| Indicador | Valor | Referência | Fonte |
|---|---|---|---|
{linhas(principais)}

#### 2. Leitura geral
{_md(t['leitura_geral'])}

#### 3. Ponto de atenção
> {_md(t['ponto_de_atencao'])}

#### 4. Perspectiva
{_md(t['perspectiva'])}

#### 5. Recomendações

| Prioridade | Ação | Detalhe | Evidência |
|---|---|---|---|
{linhas_rec}

<details><summary><b>Anexo: demais indicadores ({len(anexo)})</b></summary>

*As três medidas de inadimplência PF de mercado diferem por base e escopo: a série 21084 do BCB \
(PF total), o cálculo próprio sobre o SCR.data (PF total) e a série 21112 (só crédito livre, \
mesmo tipo de crédito do Agibank).*

| Indicador | Valor | Referência | Fonte |
|---|---|---|---|
{linhas(anexo)}

</details>
""".strip()


# ------------------------------------------------------------------------------
# 7. RÉGUA DE COBRANÇA
# ------------------------------------------------------------------------------
@dataclass
class CasoCobranca:
    id_demo: str
    nome: str
    produto: str
    dias_atraso: int
    valor_parcela: float

    @property
    def estagio(self) -> int:
        return 1 if self.dias_atraso <= 30 else 2 if self.dias_atraso <= 90 else 3

    @property
    def parcelas_em_atraso(self) -> int:
        return max(1, math.ceil(self.dias_atraso / 30))

    @property
    def valor_em_atraso(self) -> float:
        return self.valor_parcela * self.parcelas_em_atraso

    @property
    def perda_esperada(self) -> float:
        return self.valor_em_atraso * PROB_PERDA_POR_ESTAGIO[self.estagio]


def gerar_fila_demo(contexto: dict, n: int = 6, semente: int = SEMENTE) -> list[CasoCobranca]:
    """Fila FICTÍCIA para demonstrar o gerador de mensagens.

    Não existe base pública de clientes individuais. A fila é coerente (atraso
    compatível com cada estágio) e usa o mix de produtos dos aposentados do Bloco 2.
    """
    rng = np.random.default_rng(semente)
    produtos = ["Consignado", "Cartão de crédito", "Pessoal sem consignação"]
    mix = contexto.get("mix_aposentados", {})
    pesos = np.array([mix.get(p, 1.0) for p in produtos], dtype=float)
    pesos = pesos / pesos.sum()
    faixas_dias = {1: (5, 30), 2: (31, 90), 3: (91, 240)}
    faixas_valor = {"Consignado": (150, 900), "Cartão de crédito": (200, 1500),
                    "Pessoal sem consignação": (300, 1200)}
    nomes = ["Maria Aparecida", "José Carlos", "Antônia Silva", "Francisco Lima",
             "Rita de Cássia", "Sebastião Rocha", "Lúcia Ferreira", "Raimundo Alves"]
    fila = []
    for i in range(n):
        estagio = i % 3 + 1  # garante os três estágios na demonstração
        produto = str(rng.choice(produtos, p=pesos))
        lo, hi = faixas_valor[produto]
        fila.append(CasoCobranca(
            id_demo=f"DEMO-{i + 1:03d}", nome=nomes[i % len(nomes)], produto=produto,
            dias_atraso=int(rng.integers(*faixas_dias[estagio], endpoint=True)),
            valor_parcela=round(float(rng.uniform(lo, hi)), 2)))
    return fila


NOME_PRODUTO_MENSAGEM = {"Consignado": "consignado", "Cartão de crédito": "cartão de crédito",
                         "Pessoal sem consignação": "crédito pessoal"}


def mensagem_local(caso: CasoCobranca) -> str:
    valor, total = f"R$ {_br(caso.valor_parcela)}", f"R$ {_br(caso.valor_em_atraso)}"
    consignado = caso.produto == "Consignado"
    produto = NOME_PRODUTO_MENSAGEM.get(caso.produto, caso.produto.lower())
    if caso.estagio == 1:
        if consignado:
            return (f"Olá, {{NOME}}. A parcela de {valor} do seu consignado não foi descontada do "
                    f"benefício neste mês. Isso pode acontecer por mudança no benefício ou na margem. "
                    f"Responda esta mensagem para verificarmos juntos.")
        return (f"Olá, {{NOME}}! A parcela de {valor} do seu {produto} está em aberto há "
                f"{caso.dias_atraso} dias. Se já pagou, desconsidere. Para a 2ª via, acesse o app "
                f"ou responda esta mensagem. 💙")
    if caso.estagio == 2:
        if consignado:
            return (f"Olá, {{NOME}}. Há {caso.dias_atraso} dias as parcelas de {valor} do seu "
                    f"consignado não são descontadas do benefício. Queremos entender o que aconteceu "
                    f"e encontrar uma solução com você. Podemos conversar por aqui ou por telefone?")
        return (f"Olá, {{NOME}}. A parcela de {valor} do seu {produto} está em aberto há "
                f"{caso.dias_atraso} dias. Podemos montar um parcelamento que caiba no seu "
                f"orçamento. Vamos conversar por aqui? 🤝")
    condicao = (f" {POLITICA_COBRANCA['texto_condicao_especial']}"
                if POLITICA_COBRANCA["condicao_especial_disponivel"] else "")
    return (f"Olá, {{NOME}}. Seu {produto} tem {total} em atraso há {caso.dias_atraso} dias, e "
            f"queremos ajudar você a regularizar.{condicao} Um atendente pode ligar para "
            f"encontrar a melhor solução. Qual o melhor horário para você?")


TERMOS_PROIBIDOS = ["negativ", "spc", "serasa", "protesto", "processo", "judicial", "justica",
                    "advogad", "senha", "cpf", "http", "www", "bit.ly", "link", "ultimo aviso",
                    "bloque", "penhora"]
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def checar_mensagem(texto: str, caso: CasoCobranca) -> list[str]:
    """Checagens obrigatórias antes de enviar (CDC art. 42, LGPD e boas práticas)."""
    falhas = []
    t = _sem_acento(texto)
    achados = [p for p in TERMOS_PROIBIDOS if p in t]
    if achados:
        falhas.append(f"termos proibidos: {achados}")
    if not POLITICA_COBRANCA["condicao_especial_disponivel"] and \
            any(p in t for p in ["desconto", "abatimento", "condicao especial", "condicoes especiais"]):
        falhas.append("oferece condição especial sem política definida")
    if len(_EMOJI.findall(texto)) > 2:
        falhas.append("mais de 2 emojis")
    frases = [s for s in re.split(r"(?<=[.!?])\s+", texto.strip())
              if re.search(r"[A-Za-zÀ-ÿ]", s)]  # ignora pedaços só com emoji
    if len(frases) > 4:
        falhas.append(f"{len(frases)} frases (máximo 4)")
    if "{NOME}" not in texto:
        falhas.append("sem o marcador {NOME}")
    valores = {f"R$ {_br(caso.valor_parcela)}", f"R$ {_br(caso.valor_em_atraso)}"}
    if not any(v in texto for v in valores):
        falhas.append("valor ausente ou fora do formato R$ 1.234,56")
    return falhas


SISTEMA_COBRANCA = """Você escreve mensagens de cobrança de um banco brasileiro para aposentados \
e pensionistas do INSS. Escreva UMA mensagem em português do Brasil, simples e respeitosa.

REGRAS
- No máximo 4 frases curtas e no máximo 2 emojis.
- Use exatamente o marcador {NOME} onde vai o nome do cliente.
- Cite o valor exatamente como informado nos dados (formato R$ 1.234,56).
- Siga o estágio, o tom e o canal informados.
- Consignado: a parcela é descontada do benefício; atraso costuma indicar suspensão do benefício \
ou margem insuficiente. Convide a verificar juntos, sem tom de culpa.
- PROIBIDO (CDC, art. 42): ameaçar, constranger ou culpar; citar negativação, SPC, Serasa, protesto, \
processo ou justiça; pedir senha, CPF ou dados bancários; enviar links; inventar valores, prazos, \
taxas ou descontos. Só mencione condição especial se os dados disserem que ela existe."""


@dataclass
class MensagemCobranca:
    id_demo: str
    nome: str
    produto: str
    dias_atraso: int
    estagio: str
    tom: str
    canal: str
    valor_parcela: float
    valor_em_atraso: float
    perda_esperada: float
    corpo_mensagem: str
    origem: str
    observacao: str = ""


def gerar_mensagem(caso: CasoCobranca, chave: str | None) -> MensagemCobranca:
    est = ESTAGIOS[caso.estagio]
    origem, observacao, corpo = "Regras locais", "", None
    if USAR_IA and chave:
        # LGPD: nome e identificador NÃO vão para a API; entram depois, no código.
        dados = {
            "produto": caso.produto, "dias_atraso": caso.dias_atraso,
            "estagio": est["nome"], "tom": est["tom"], "canal": est["canal"],
            "valor_parcela": f"R$ {_br(caso.valor_parcela)}",
            "valor_total_em_atraso": f"R$ {_br(caso.valor_em_atraso)}",
            "condicao_especial": (POLITICA_COBRANCA["texto_condicao_especial"]
                                  if POLITICA_COBRANCA["condicao_especial_disponivel"] else "nenhuma"),
        }
        try:
            r = chamar_claude(SISTEMA_COBRANCA, json.dumps(dados, ensure_ascii=False),
                              SCHEMA_MENSAGEM, chave, max_tokens=2000)
            candidato = str(r["corpo_mensagem"]).strip()
            falhas = checar_mensagem(candidato, caso)
            if falhas:
                observacao = f"texto da IA reprovado nas checagens: {'; '.join(falhas)}"
            else:
                corpo, origem = candidato, f"IA ({MODELO_IA})"
        except Exception as erro:
            observacao = f"falha na IA — {type(erro).__name__}: {erro}"
    if corpo is None:
        corpo = mensagem_local(caso)
        falhas_local = checar_mensagem(corpo, caso)
        if falhas_local:  # nunca deveria acontecer; sinaliza para revisão
            observacao += f" | modelo local reprovado: {'; '.join(falhas_local)}"
    return MensagemCobranca(
        id_demo=caso.id_demo, nome=caso.nome, produto=caso.produto,
        dias_atraso=caso.dias_atraso, estagio=est["nome"], tom=est["tom"], canal=est["canal"],
        valor_parcela=caso.valor_parcela, valor_em_atraso=caso.valor_em_atraso,
        perda_esperada=caso.perda_esperada,
        corpo_mensagem=corpo.replace("{NOME}", caso.nome.split()[0]),
        origem=origem, observacao=observacao.strip(" |"))


def renderizar_mensagem(m: MensagemCobranca) -> str:
    obs = f"\n\n*Observação: {_md(m.observacao)}*" if m.observacao else ""
    corpo = _md(m.corpo_mensagem).replace("\n", "\n> ")
    return f"""
**📱 {m.id_demo} · {m.nome} · {m.produto}** — {m.estagio} · {m.canal} · texto: {m.origem}

| Dias em atraso | Parcela | Total em atraso | Perda esperada (premissa) |
|---|---|---|---|
| {m.dias_atraso} | R\\$ {_br(m.valor_parcela)} | R\\$ {_br(m.valor_em_atraso)} | R\\$ {_br(m.perda_esperada)} |

> {corpo}{obs}
""".strip()


# ------------------------------------------------------------------------------
# 8. EXECUÇÃO
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    chave_api = obter_chave_api() if USAR_IA else None
    print(f"Modo do texto: {'IA (' + MODELO_IA + ')' if chave_api else 'regras locais (sem chave de API)'}")

    fatos_briefing, contexto_briefing = montar_kpis(globals())
    briefing = gerar_briefing(fatos_briefing, contexto_briefing)
    display(Markdown(renderizar_briefing(briefing)))

    with open(ARQUIVO_JSON, "w", encoding="utf-8") as arquivo:
        json.dump(asdict(briefing), arquivo, ensure_ascii=False, indent=2, default=str)
    print(f"\n💾 Briefing salvo em '{ARQUIVO_JSON}' (para dashboard ou outros sistemas).")

    print("\n" + "=" * 80)
    print("RÉGUA DE COBRANÇA — FILA DE DEMONSTRAÇÃO (casos fictícios)")
    print("=" * 80)
    fila = gerar_fila_demo(contexto_briefing)
    mensagens = [gerar_mensagem(caso, chave_api) for caso in fila]
    mensagens.sort(key=lambda m: m.perda_esperada, reverse=True)

    resumo = pd.DataFrame([{
        "caso": m.id_demo, "produto": m.produto, "dias": m.dias_atraso, "estágio": m.estagio,
        "total em atraso": f"R$ {_br(m.valor_em_atraso)}",
        "perda esperada": f"R$ {_br(m.perda_esperada)}", "texto": m.origem,
    } for m in mensagens])
    print("Fila ordenada por perda esperada (total em atraso × probabilidade de perda do estágio):")
    display(resumo)
    print("Premissas de probabilidade de perda por estágio (ilustrativas): "
          + ", ".join(f"estágio {k}: {int(v * 100)}%" for k, v in PROB_PERDA_POR_ESTAGIO.items()))

    for m in mensagens:
        display(Markdown(renderizar_mensagem(m)))
