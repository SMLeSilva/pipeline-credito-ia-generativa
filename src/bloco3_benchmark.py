# ARQUIVO GERADO A PARTIR DO NOTEBOOK — NÃO EDITE AQUI
# Fonte: data-engine-macro-benchmarking.ipynb, BLOCO 3. Edite o notebook no Kaggle; este arquivo é regenerado pelo GitHub Actions.

# ==============================================================================
# BLOCO 3 — BENCHMARK: AGIBANK × MERCADO (INADIMPLÊNCIA 90+)
# ==============================================================================
from __future__ import annotations

import time

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.ticker import FuncFormatter

try:
    from IPython.display import display
except ImportError:  # fora do Jupyter
    display = print


# ------------------------------------------------------------------------------
# 0. DADOS DO AGIBANK (releases e teleconferências, com fonte)
# ------------------------------------------------------------------------------
# NPL 90+ = carteira com atraso acima de 90 dias ÷ carteira total, no FIM do trimestre.
# Cobertura = provisões ÷ carteira 90+. None = não encontrado nas fontes consultadas.
# Para atualizar: acrescente uma linha a cada novo release.
AGIBANK_TRIMESTRAL = pd.DataFrame([
    ("4T24", "2024-12-31", 3.0, 236.9, "Release 4T25 (comparação anual)",
     "https://finsee.ai/earnings/agbk/2025/q4/en/"),
    ("1T25", "2025-03-31", 2.9, None, "Release 1T26 (comparação anual)",
     "https://bpmoney.com.br/?p=400229"),
    ("2T25", "2025-06-30", 2.8, None, "Apresentação institucional 2T25",
     "https://api.mziq.com/mzfilemanager/v2/d/80ccf8c0-9d6f-4172-bdb5-6e7a88962d6a/00605223-f79b-cfe6-8a15-463008264051?origin=2"),
    ("3T25", "2025-09-30", 2.6, 234.6, "Relatório da administração 9M25 (BR GAAP)",
     "https://api.mziq.com/mzfilemanager/v2/d/80ccf8c0-9d6f-4172-bdb5-6e7a88962d6a/a7b3cd9d-2bee-20f0-8f26-e9a4df95dc78?origin=1"),
    ("4T25", "2025-12-31", 3.7, 189.4, "Teleconferência 4T25",
     "https://www.marketbeat.com/instant-alerts/agi-q4-earnings-call-highlights-2026-03-23/"),
    ("1T26", "2026-03-31", 3.6, 165.0, "Teleconferência 1T26",
     "https://api.mziq.com/mzfilemanager/v2/d/80ccf8c0-9d6f-4172-bdb5-6e7a88962d6a/d6be5e50-cfe2-dc82-3120-2ed35cb09352?origin=2"),
    ("2T26", "2026-06-30", 3.3, 183.0, "Release 2T26; cobertura citada na teleconferência 3T26",
     "https://www.marketbeat.com/instant-alerts/agi-nyseagbk-issues-earnings-results-hits-expectations-2026-08-05/"),
    ("3T26", "2026-09-30", 3.5, 157.0, "Teleconferência 3T26",
     "https://www.benzinga.com/news/26/11/63170808/agi-q3-2026-earnings-call-transcript"),
], columns=["trimestre", "data_ref", "npl_90_pct", "cobertura_pct", "fonte", "url"])
AGIBANK_TRIMESTRAL["data_ref"] = pd.to_datetime(AGIBANK_TRIMESTRAL["data_ref"])

# Mix da carteira do Agibank (% do saldo). Entre os pontos conhecidos, o mix é
# interpolado; fora deles, repete-se o ponto mais próximo.
MIX_AGIBANK = {
    "3T25": {"consignado_inss": 72.3, "consignado_privado": 2.8, "outros_com_garantia": 11.1,
             "sem_garantia": 13.8,
             "origem": "Estimado: privado 2,8% e com garantia 86,2% (citados para 3T25); "
                       "INSS 'estável' em 72,3%; outros = diferença"},
    "3T26": {"consignado_inss": 72.3, "consignado_privado": 5.8, "outros_com_garantia": 10.2,
             "sem_garantia": 11.6, "origem": "Teleconferência 3T26 (divulgado)"},
}

# Cada fatia do mix recebe a inadimplência de mercado do produto equivalente (SGS/BCB)
PRODUTO_PARA_SERIE = {
    "consignado_inss": "inad_consignado_inss",        # 21118
    "consignado_privado": "inad_consignado_privado",  # 21116
    "outros_com_garantia": "inad_consignado_total",   # 21119 (aproximação)
    "sem_garantia": "inad_credito_pessoal",           # 21114
}
SERIES_MERCADO = {
    21112: ("inad_pf_livre", "PF — crédito livre (comparável ao Agibank)"),
    21084: ("inad_total_pf", "PF — total (inclui imobiliário e rural)"),
    21118: ("inad_consignado_inss", "Consignado INSS"),
    21116: ("inad_consignado_privado", "Consignado privado"),
    21119: ("inad_consignado_total", "Consignado total"),
    21114: ("inad_credito_pessoal", "Crédito pessoal não consignado"),
    21117: ("inad_consignado_publico", "Consignado setor público"),
    21129: ("inad_cartao_total", "Cartão de crédito total"),
}

# Sensibilidade: aproximações alternativas para as duas fatias sem série exata
ALTERNATIVAS = {
    "outros_com_garantia": ["inad_consignado_total", "inad_consignado_publico", "inad_consignado_privado"],
    "sem_garantia": ["inad_credito_pessoal", "inad_cartao_total"],
}

# Referência de mercado citada pelo próprio Agibank (para conciliar com o release)
REFERENCIA_DO_BANCO = {
    "3T26": (6.2, "média do crédito ao consumidor citada na teleconferência 3T26",
             "https://www.fool.com/earnings/call-transcripts/2026/11/12/agi-agbk-q3-2026-earnings-call-transcript/"),
}
SERIES_MERCADO_NOME = {col: nome for col, nome in SERIES_MERCADO.values()}
SUSPENSAO_INSS = ("2025-12-01", "2026-01-15")  # originação de consignado INSS suspensa
LIMIAR_EM_LINHA_PP = 0.25  # |efeito gestão| abaixo disso = "em linha com a média"

COR = {"s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "s4": "#eda100",
       "texto": "#0b0b0b", "texto_sec": "#52514e", "grade": "#e4e3df", "faixa": "#f0efec"}


# ------------------------------------------------------------------------------
# 1. UTILITÁRIOS
# ------------------------------------------------------------------------------
def _br(valor: float, casas: int = 2, sinal: bool = False) -> str:
    if valor is None or pd.isna(valor):
        return "n/d"
    texto = f"{valor:+,.{casas}f}" if sinal else f"{valor:,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def baixar_sgs(codigo: int, inicio: str = "01/01/2024", tentativas: int = 3) -> pd.Series:
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
    params = {"formato": "json", "dataInicial": inicio,
              "dataFinal": pd.Timestamp.today().strftime("%d/%m/%Y")}
    for t in range(1, tentativas + 1):
        try:
            r = requests.get(url, params=params, timeout=30,
                             headers={"User-Agent": "Mozilla/5.0 (analise-credito)"})
            r.raise_for_status()
            df = pd.DataFrame(r.json())
            return pd.Series(pd.to_numeric(df["valor"], errors="coerce").to_numpy(),
                             index=pd.to_datetime(df["data"], format="%d/%m/%Y"))
        except (requests.RequestException, ValueError, KeyError) as erro:
            if t == tentativas:
                raise RuntimeError(f"Série {codigo} falhou: {erro}") from erro
            time.sleep(2 * t)


# ------------------------------------------------------------------------------
# 2. MERCADO NO FIM DE CADA TRIMESTRE
# ------------------------------------------------------------------------------
def carregar_mercado(ns: dict | None = None) -> pd.DataFrame:
    """Reaproveita o df_macro do Bloco 1 e baixa só as séries que faltarem."""
    ns = ns or {}
    base = ns.get("df_macro")
    base = base.set_index("data") if base is not None else pd.DataFrame()
    colunas = {}
    for codigo, (coluna, _) in SERIES_MERCADO.items():
        if coluna in base and base[coluna].notna().any():
            colunas[coluna] = base[coluna]
        else:
            colunas[coluna] = baixar_sgs(codigo)
    return pd.DataFrame(colunas).sort_index()


def mercado_no_trimestre(mercado: pd.DataFrame, data_ref: pd.Timestamp) -> pd.Series:
    """Valor do ÚLTIMO mês do trimestre (o Agibank divulga a foto de fim de período)."""
    mes = pd.Timestamp(data_ref.year, data_ref.month, 1)
    return mercado.loc[mes] if mes in mercado.index else pd.Series(np.nan, index=mercado.columns)


# ------------------------------------------------------------------------------
# 3. MIX E BENCHMARK AJUSTADO
# ------------------------------------------------------------------------------
_FATIAS = list(PRODUTO_PARA_SERIE)


def mix_do_trimestre(trimestre: str) -> tuple[dict, str]:
    ordem = list(AGIBANK_TRIMESTRAL["trimestre"])
    conhecidos = sorted(MIX_AGIBANK, key=ordem.index)
    i = ordem.index(trimestre)
    pos = [ordem.index(t) for t in conhecidos]
    if trimestre in MIX_AGIBANK:
        return {k: MIX_AGIBANK[trimestre][k] for k in _FATIAS}, MIX_AGIBANK[trimestre]["origem"]
    if i <= pos[0]:
        return {k: MIX_AGIBANK[conhecidos[0]][k] for k in _FATIAS}, f"igual ao {conhecidos[0]}"
    if i >= pos[-1]:
        return {k: MIX_AGIBANK[conhecidos[-1]][k] for k in _FATIAS}, f"igual ao {conhecidos[-1]}"
    for (ta, pa), (tb, pb) in zip(zip(conhecidos, pos), zip(conhecidos[1:], pos[1:])):
        if pa < i < pb:
            peso = (i - pa) / (pb - pa)
            mix = {k: MIX_AGIBANK[ta][k] * (1 - peso) + MIX_AGIBANK[tb][k] * peso for k in _FATIAS}
            return mix, f"interpolado entre {ta} e {tb}"
    raise ValueError(trimestre)


def benchmark_mix(mix: dict, mercado_tri: pd.Series) -> float:
    """Inadimplência que um banco 'médio' teria com o mesmo mix do Agibank."""
    total = sum(mix.values())
    valores = [mix[k] / total * mercado_tri[PRODUTO_PARA_SERIE[k]] for k in _FATIAS]
    return float(np.sum(valores)) if not any(pd.isna(valores)) else np.nan


def sensibilidade_benchmark(mercado: pd.DataFrame, trimestre: str) -> pd.DataFrame:
    """Recalcula o benchmark com todas as combinações de aproximações alternativas."""
    linha = AGIBANK_TRIMESTRAL.set_index("trimestre").loc[trimestre]
    m = mercado_no_trimestre(mercado, linha["data_ref"])
    mix, _ = mix_do_trimestre(trimestre)
    total = sum(mix.values())
    cenarios = []
    for outros in ALTERNATIVAS["outros_com_garantia"]:
        for sem in ALTERNATIVAS["sem_garantia"]:
            series = {**PRODUTO_PARA_SERIE, "outros_com_garantia": outros, "sem_garantia": sem}
            valores = [mix[k] / total * m[series[k]] for k in _FATIAS]
            bench = float(np.sum(valores)) if not any(pd.isna(valores)) else np.nan
            cenarios.append({
                "outros com garantia ≈": SERIES_MERCADO_NOME[outros],
                "sem garantia ≈": SERIES_MERCADO_NOME[sem],
                "benchmark_%": bench,
                "efeito_gestao_pp": linha["npl_90_pct"] - bench,
                "cenário base": outros == PRODUTO_PARA_SERIE["outros_com_garantia"]
                                and sem == PRODUTO_PARA_SERIE["sem_garantia"],
            })
    return pd.DataFrame(cenarios)


def conclusao_sensibilidade(sens: pd.DataFrame) -> str:
    efeitos = sens["efeito_gestao_pp"].dropna()
    if efeitos.empty:
        return "sem dados"
    if efeitos.max() < 0:
        return "robusta (melhor que a média em todos os cenários)"
    if efeitos.min() > 0:
        return "robusta (pior que a média em todos os cenários)"
    return "depende das aproximações (o sinal muda entre os cenários)"


def consistencia_no_tempo(comp: pd.DataFrame) -> dict:
    """Quantos trimestres o Agibank ficou abaixo do benchmark e qual o efeito gestão médio."""
    efeitos = comp["efeito_gestao_pp"].dropna()
    if efeitos.empty:
        return {}
    abaixo = int((efeitos < 0).sum())
    media = float(efeitos.mean())
    if abaixo / len(efeitos) >= 0.75 and media <= -LIMIAR_EM_LINHA_PP:
        conclusao = "melhor que a média de forma consistente"
    elif abaixo / len(efeitos) <= 0.25 and media >= LIMIAR_EM_LINHA_PP:
        conclusao = "pior que a média de forma consistente"
    else:
        conclusao = "oscila em torno da média"
    return {"trimestres": len(efeitos), "abaixo": abaixo, "media_pp": media,
            "primeiro": efeitos.index[0], "ultimo": efeitos.index[-1], "conclusao": conclusao}


def montar_comparativo(mercado: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for _, agi in AGIBANK_TRIMESTRAL.iterrows():
        m = mercado_no_trimestre(mercado, agi["data_ref"])
        mix, origem_mix = mix_do_trimestre(agi["trimestre"])
        bench = benchmark_mix(mix, m)
        linhas.append({
            "trimestre": agi["trimestre"],
            "data_ref": agi["data_ref"],
            "agibank_%": agi["npl_90_pct"],
            "mercado_pf_livre_%": m["inad_pf_livre"],
            "mercado_pf_total_%": m["inad_total_pf"],
            "mercado_consig_inss_%": m["inad_consignado_inss"],
            "benchmark_mix_%": bench,
            "efeito_mix_pp": bench - m["inad_pf_livre"],
            "efeito_gestao_pp": agi["npl_90_pct"] - bench,
            "cobertura_%": agi["cobertura_pct"],
            "mix_usado": origem_mix,
        })
    return pd.DataFrame(linhas).set_index("trimestre")


# ------------------------------------------------------------------------------
# 4. VISUALIZAÇÃO
# ------------------------------------------------------------------------------
def _estilo(ax, titulo: str, grade: str = "y"):
    ax.set_title(titulo, loc="left", fontsize=11, fontweight="bold", color=COR["texto"], pad=10)
    ax.grid(axis=grade, color=COR["grade"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(COR["texto_sec"])
    ax.tick_params(colors=COR["texto_sec"], labelsize=9, length=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%".replace(".", ",")))


def plot_benchmark(comp: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1.6, 1]})
    x = comp["data_ref"]

    # --- 1. Agibank × mercado ---
    series = [("agibank_%", "Agibank", COR["s1"], 2.8),
              ("mercado_pf_livre_%", "Mercado PF (crédito livre)", COR["s2"], 2),
              ("benchmark_mix_%", "Mercado ajustado ao mix do Agibank", COR["s3"], 2),
              ("mercado_consig_inss_%", "Mercado consignado INSS", COR["s4"], 2)]
    finais = []
    for coluna, nome, cor, largura in series:
        s = comp.set_index("data_ref")[coluna].dropna()
        ax1.plot(s.index, s, color=cor, linewidth=largura, marker="o", markersize=6,
                 markeredgecolor="white", markeredgewidth=1.2, label=nome)
        if not s.empty:
            finais.append((s.iloc[-1], s.index[-1], nome))
    finais.sort()
    anterior = None
    for valor, data, nome in finais:
        desloc = 9 if anterior is not None and valor - anterior < 0.35 else 0
        ax1.annotate(f"{_br(valor, 1)}%", xy=(data, valor), xytext=(8, desloc),
                     textcoords="offset points", fontsize=9, color=COR["texto"], va="center")
        anterior = valor
    ini, fim = pd.Timestamp(SUSPENSAO_INSS[0]), pd.Timestamp(SUSPENSAO_INSS[1])
    ax1.axvspan(ini, fim, color=COR["faixa"], zorder=0)
    ax1.text(ini, 0.98, " Suspensão\n consignado INSS", transform=ax1.get_xaxis_transform(),
             fontsize=8, color=COR["texto_sec"], va="top")
    ax1.set_xticks(x, comp.index)
    ax1.set_ylim(bottom=0)
    ax1.set_xlim(x.min() - pd.Timedelta(days=30), x.max() + pd.Timedelta(days=70))
    _estilo(ax1, "1. Inadimplência 90+: Agibank × mercado (fim de trimestre)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=9, ncol=2)

    # --- 2. Cobertura ---
    cob = comp["cobertura_%"]
    y = np.arange(len(cob))
    ax2.bar(y, cob.fillna(0), color=COR["s1"], width=0.6)
    for i, v in enumerate(cob):
        ax2.text(i, (0 if pd.isna(v) else v) + 4, "n/d" if pd.isna(v) else f"{_br(v, 0)}%",
                 ha="center", fontsize=9, color=COR["texto_sec"] if pd.isna(v) else COR["texto"])
    ax2.set_xticks(y, cob.index)
    ax2.set_ylim(0, np.nanmax(cob) * 1.18)
    _estilo(ax2, "2. Cobertura do Agibank (provisões ÷ carteira 90+)")

    fig.suptitle("Benchmark de inadimplência: Agibank × mercado", fontsize=14,
                 fontweight="bold", color=COR["texto"], x=0.01, ha="left")
    fig.text(0.01, -0.02, "Fontes: releases e teleconferências do Agibank; BCB/SGS (séries 21112, "
             "21084, 21118, 21116, 21119, 21114). Mercado = último mês de cada trimestre. "
             "'n/d' = não encontrado nas fontes consultadas.", fontsize=8, color=COR["texto_sec"])
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    plt.show()


# ------------------------------------------------------------------------------
# 5. INSIGHTS E SAÍDA PARA O BLOCO 4
# ------------------------------------------------------------------------------
def gerar_insights(comp: pd.DataFrame, sens: pd.DataFrame | None = None) -> tuple[list[str], dict]:
    validos = comp.dropna(subset=["mercado_pf_livre_%", "benchmark_mix_%"])
    if validos.empty:
        raise RuntimeError("Sem dados de mercado para os trimestres do Agibank.")
    tri = validos.index[-1]
    u = validos.loc[tri]
    itens = []
    if tri != comp.index[-1]:
        itens.append(f"Aviso: o BCB ainda não divulgou o mercado do {comp.index[-1]}; "
                     f"a comparação usa o {tri}.")

    # 1. Duas referências de mercado + a citada pelo banco
    texto = (f"No {tri}, o Agibank teve inadimplência de {_br(u['agibank_%'], 1)}%, contra "
             f"{_br(u['mercado_pf_livre_%'])}% do crédito livre PF (mesmo tipo de crédito do banco) "
             f"e {_br(u['mercado_pf_total_%'])}% da PF total (inclui imobiliário e rural, de risco menor).")
    if tri in REFERENCIA_DO_BANCO:
        valor, descricao, _ = REFERENCIA_DO_BANCO[tri]
        texto += (f" O próprio banco usa como referência {_br(valor, 1)}% ({descricao}), "
                  f"próximo da PF total.")
    itens.append(texto)

    # 2. Benchmark ajustado + decomposição + sensibilidade
    if abs(u["efeito_gestao_pp"]) < LIMIAR_EM_LINHA_PP:
        leitura = "em linha com a média para o mesmo tipo de carteira"
    elif u["efeito_gestao_pp"] < 0:
        leitura = "melhor que a média para o mesmo tipo de carteira"
    else:
        leitura = "pior que a média para o mesmo tipo de carteira"
    texto = (f"A comparação mais justa é com um banco médio com o mesmo mix de produtos: "
             f"{_br(u['benchmark_mix_%'])}%. Da diferença para o crédito livre PF, "
             f"{_br(u['efeito_mix_pp'], 2, True)} p.p. vêm do mix (carteira concentrada em consignado) "
             f"e {_br(u['efeito_gestao_pp'], 2, True)} p.p. da gestão de risco: no {tri}, "
             f"desempenho {leitura}.")
    conclusao, faixa = None, (None, None)
    if sens is not None and sens["efeito_gestao_pp"].notna().any():
        faixa = (float(sens["efeito_gestao_pp"].min()), float(sens["efeito_gestao_pp"].max()))
        conclusao = conclusao_sensibilidade(sens)
        texto += (f" Testando {len(sens)} combinações de aproximações, o efeito gestão do {tri} vai "
                  f"de {_br(faixa[0], 2, True)} a {_br(faixa[1], 2, True)} p.p.: conclusão {conclusao}.")
    itens.append(texto)

    # 2b. O resultado se repete ao longo do tempo?
    tempo = consistencia_no_tempo(comp)
    if tempo:
        texto = (f"Ao longo de {tempo['trimestres']} trimestres ({tempo['primeiro']} a "
                 f"{tempo['ultimo']}), o Agibank ficou abaixo do benchmark em {tempo['abaixo']} e "
                 f"acima em {tempo['trimestres'] - tempo['abaixo']}, com efeito gestão médio de "
                 f"{_br(tempo['media_pp'], 2, True)} p.p.: o desempenho {tempo['conclusao']}.")
        if tempo["conclusao"] == "oscila em torno da média":
            texto += (" A vantagem estrutural do banco vem do mix; o resultado do último trimestre, "
                      "sozinho, não comprova uma gestão de risco superior.")
        texto += (" Ressalvas: 4T25 e 1T26 foram afetados pela suspensão do INSS, e o mix antes "
                  "do 3T26 é estimado.")
        itens.append(texto)

    # 3. Tendência em 12 meses: em pontos percentuais e em termos relativos
    var12 = {}
    if len(comp) >= 5:
        tri_ant, tri_ult = comp.index[-5], comp.index[-1]
        ant, ultimo = comp.iloc[-5], comp.iloc[-1]
        agi_pp = ultimo["agibank_%"] - ant["agibank_%"]
        agi_rel = (ultimo["agibank_%"] / ant["agibank_%"] - 1) * 100
        var12 = {"agi_pp": agi_pp, "agi_rel": agi_rel, "de": tri_ant, "ate": tri_ult}
        texto = (f"Em 12 meses ({tri_ant} → {tri_ult}), a inadimplência do Agibank variou "
                 f"{_br(agi_pp, 1, True)} p.p. ({_br(agi_rel, 0, True)}%)")
        if pd.notna(ultimo["mercado_pf_livre_%"]) and pd.notna(ant["mercado_pf_livre_%"]):
            merc_pp = ultimo["mercado_pf_livre_%"] - ant["mercado_pf_livre_%"]
            merc_rel = (ultimo["mercado_pf_livre_%"] / ant["mercado_pf_livre_%"] - 1) * 100
            var12.update({"merc_pp": merc_pp, "merc_rel": merc_rel})
            texto += (f", contra {_br(merc_pp, 2, True)} p.p. ({_br(merc_rel, 0, True)}%) do crédito "
                      f"livre PF do mercado.")
            menos_pp, menos_rel = agi_pp < merc_pp, agi_rel < merc_rel
            if menos_pp and not menos_rel:
                texto += (" Em pontos percentuais o banco piorou menos que o mercado; em termos "
                          "relativos, piorou mais, porque parte de uma base menor.")
            elif menos_pp and menos_rel:
                texto += " O banco piorou menos que o mercado nas duas leituras."
            elif not menos_pp and not menos_rel:
                texto += " O banco piorou mais que o mercado nas duas leituras."
        else:
            texto += "."
        fonte_base = AGIBANK_TRIMESTRAL.set_index("trimestre").loc[tri_ant, "fonte"]
        if "BR GAAP" in fonte_base:
            texto += (f" Ressalva: o dado do {tri_ant} vem do relatório em BR GAAP; os demais, dos "
                      f"releases do Agi Inc.")
        itens.append(texto)

    # 4. Cobertura
    cob = comp["cobertura_%"].dropna()
    if len(cob) >= 2:
        direcao = "caiu" if cob.iloc[-1] < cob.iloc[-2] else "subiu"
        alerta = (" Inadimplência subindo com cobertura caindo reduz o colchão para perdas."
                  if direcao == "caiu" and comp["agibank_%"].iloc[-1] > comp["agibank_%"].iloc[-2]
                  else "")
        itens.append(f"A cobertura {direcao} de {_br(cob.iloc[-2], 0)}% ({cob.index[-2]}) para "
                     f"{_br(cob.iloc[-1], 0)}% ({cob.index[-1]}).{alerta}")

    # 5. Contexto
    itens.append("O salto do 4T25 coincide com a suspensão da originação de consignado INSS "
                 "(dez/25 a jan/26): com menos carteira nova, o denominador do indicador cresce "
                 "menos, e o mix ganhou peso de consignado privado.")

    ref_banco = REFERENCIA_DO_BANCO.get(tri)
    kpis = {
        "periodo": tri,
        "npl_total_pct": float(u["agibank_%"]),
        "npl_mercado_pf_pct": round(float(u["mercado_pf_livre_%"]), 2),
        "npl_mercado_pf_total_pct": round(float(u["mercado_pf_total_%"]), 2),
        "referencia_do_banco_pct": ref_banco[0] if ref_banco else None,
        "npl_mercado_consignado_inss_pct": round(float(u["mercado_consig_inss_%"]), 2),
        "benchmark_mix_pct": round(float(u["benchmark_mix_%"]), 2),
        "efeito_mix_pp": round(float(u["efeito_mix_pp"]), 2),
        "efeito_gestao_pp": round(float(u["efeito_gestao_pp"]), 2),
        "efeito_gestao_min_pp": None if faixa[0] is None else round(faixa[0], 2),
        "efeito_gestao_max_pp": None if faixa[1] is None else round(faixa[1], 2),
        "conclusao_gestao": conclusao,
        "efeito_gestao_medio_pp": round(tempo["media_pp"], 2) if tempo else None,
        "trimestres_abaixo_benchmark": tempo.get("abaixo") if tempo else None,
        "trimestres_analisados": tempo.get("trimestres") if tempo else None,
        "conclusao_gestao_tempo": tempo.get("conclusao") if tempo else None,
        "var_12m_agibank_pp": round(float(var12["agi_pp"]), 2) if var12 else None,
        "var_12m_agibank_rel_pct": round(float(var12["agi_rel"]), 1) if var12 else None,
        "var_12m_mercado_pp": round(float(var12["merc_pp"]), 2) if "merc_pp" in var12 else None,
        "var_12m_mercado_rel_pct": round(float(var12["merc_rel"]), 1) if "merc_rel" in var12 else None,
        "cobertura_pct": None if pd.isna(u["cobertura_%"]) else float(u["cobertura_%"]),
        "cobertura_anterior_pct": float(cob.iloc[-2]) if len(cob) >= 2 else None,
        "periodo_cobertura_anterior": cob.index[-2] if len(cob) >= 2 else None,
        "npl_consignado_inss_pct": None,  # o Agibank não divulga a inadimplência do consignado INSS
        "fonte": "Releases do Agibank e BCB/SGS (Bloco 3)",
    }
    return itens, kpis


# ------------------------------------------------------------------------------
# 6. EXECUÇÃO
# ------------------------------------------------------------------------------
def _mostrar(tabela: pd.DataFrame, formatos: dict | None = None):
    """Tabela com vírgula decimal; formatos específicos valem só para a própria coluna."""
    try:
        estilo = tabela.style.hide(axis="index").format(precision=2, decimal=",",
                                                        thousands=".", na_rep="n/d")
        for coluna, funcao in (formatos or {}).items():
            estilo = estilo.format(funcao, subset=[coluna], na_rep="n/d")
        display(estilo)
    except Exception:
        display(tabela.round(2))


if __name__ == "__main__":
    mercado = carregar_mercado(globals())
    comparativo = montar_comparativo(mercado)

    print("=" * 80)
    print("BENCHMARK DE INADIMPLÊNCIA 90+ (%): AGIBANK × MERCADO")
    print("=" * 80)
    _mostrar(comparativo.drop(columns=["data_ref", "mix_usado"]).reset_index())

    plot_benchmark(comparativo)

    tri_ref = comparativo.dropna(subset=["benchmark_mix_%"]).index[-1]
    sensibilidade = sensibilidade_benchmark(mercado, tri_ref)
    print("=" * 80)
    print(f"SENSIBILIDADE DO BENCHMARK ({tri_ref}): aproximações alternativas")
    print("=" * 80)
    _mostrar(sensibilidade, {"cenário base": lambda v: "✔" if v else ""})

    print("=" * 80)
    print("INSIGHTS (gerados a partir dos números)")
    print("=" * 80)
    insights, kpis_agibank = gerar_insights(comparativo, sensibilidade)
    for i, item in enumerate(insights, 1):
        print(f"{i}. {item}")

    print("\n" + "=" * 80)
    print("FONTES DOS DADOS DO AGIBANK E MIX USADO EM CADA TRIMESTRE")
    print("=" * 80)
    fontes = (AGIBANK_TRIMESTRAL[["trimestre", "npl_90_pct", "cobertura_pct", "fonte", "url"]]
              .merge(comparativo["mix_usado"].reset_index(), on="trimestre")
              .rename(columns={"npl_90_pct": "NPL 90+ (%)", "cobertura_pct": "cobertura (%)",
                               "url": "link", "mix_usado": "mix usado"}))
    _mostrar(fontes, {"NPL 90+ (%)": lambda v: _br(v, 1), "cobertura (%)": lambda v: _br(v, 1),
                      "link": lambda u: f'<a href="{u}" target="_blank">abrir fonte</a>'})
    print("\n✅ Benchmark concluído. KPIs disponíveis em `kpis_agibank` para o Bloco 4.")
