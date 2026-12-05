# ARQUIVO GERADO A PARTIR DO NOTEBOOK — NÃO EDITE AQUI
# Fonte: data-engine-macro-benchmarking.ipynb, BLOCO 1. Edite o notebook no Kaggle; este arquivo é regenerado pelo GitHub Actions.

# ==============================================================================
# BLOCO 1 — DIAGNÓSTICO MACRO: JUROS, RENDA E INADIMPLÊNCIA (BCB / SGS)
# ==============================================================================
from __future__ import annotations

import time
from dataclasses import dataclass

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import requests

try:
    from IPython.display import display
except ImportError:  # fora do Jupyter
    display = print


# ------------------------------------------------------------------------------
# 0. CONFIGURAÇÃO
# ------------------------------------------------------------------------------
DATA_INICIO_DOWNLOAD = "2012-01-01"  # histórico longo: inclui mais de um ciclo de juros
DATA_INICIO_GRAFICOS = "2019-01-01"  # recorte mostrado nos gráficos
MAX_DEFASAGEM = 18                   # meses testados na análise de antecedência
JANELA_VARIACAO = 12                 # variação em 12 meses (remove sazonalidade)
PANDEMIA = ("2020-03-01", "2021-12-01")  # moratórias e renegociações distorcem a série

# Paleta categórica (ordem fixa) e cores de texto/apoio
COR = {
    "s1": "#2a78d6",  # azul
    "s2": "#eb6834",  # laranja
    "s3": "#1baf7a",  # verde-água
    "s4": "#eda100",  # amarelo
    "texto": "#0b0b0b",
    "texto_sec": "#52514e",
    "grade": "#e4e3df",
    "faixa": "#f0efec",
}


def _br(valor: float, casas: int = 2, sinal: bool = False) -> str:
    """Formata número no padrão brasileiro (vírgula decimal)."""
    texto = f"{valor:+.{casas}f}" if sinal else f"{valor:.{casas}f}"
    return texto.replace(".", ",")


@dataclass(frozen=True)
class SerieSGS:
    codigo: int
    coluna: str
    descricao: str
    obrigatoria: bool = True
    diaria: bool = False


SERIES = [
    SerieSGS(432, "selic_meta", "Selic meta (% a.a.)", diaria=True),
    SerieSGS(433, "ipca_mensal", "IPCA mensal (%)", obrigatoria=False),
    SerieSGS(29265, "comprometimento_renda",
             "Comprometimento de renda com o serviço da dívida (% da renda)"),
    SerieSGS(21084, "inad_total_pf", "Inadimplência 90+ — PF total"),
    SerieSGS(21114, "inad_credito_pessoal",
             "Inadimplência 90+ — crédito pessoal não consignado"),
    SerieSGS(21119, "inad_consignado_total",
             "Inadimplência 90+ — consignado total", obrigatoria=False),
    SerieSGS(21118, "inad_consignado_inss",
             "Inadimplência 90+ — consignado INSS"),
]

URL_SGS = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
HEADERS = {"User-Agent": "Mozilla/5.0 (analise-credito)"}


# ------------------------------------------------------------------------------
# 1. COLETA DOS DADOS (SGS / BANCO CENTRAL)
# ------------------------------------------------------------------------------
def _janelas(inicio: pd.Timestamp, fim: pd.Timestamp, anos: int = 5):
    """Divide o período em janelas: o SGS limita consultas de séries diárias a 10 anos."""
    atual = inicio
    while atual <= fim:
        prox = min(atual + pd.DateOffset(years=anos) - pd.Timedelta(days=1), fim)
        yield atual, prox
        atual = prox + pd.Timedelta(days=1)


def baixar_serie_sgs(serie: SerieSGS, inicio: pd.Timestamp, fim: pd.Timestamp,
                     tentativas: int = 3, pausa: float = 2.0) -> pd.Series:
    """Baixa uma série do SGS e devolve uma Series mensal (datas no 1º dia do mês)."""
    partes = []
    for ini, fi in _janelas(inicio, fim):
        params = {
            "formato": "json",
            "dataInicial": ini.strftime("%d/%m/%Y"),
            "dataFinal": fi.strftime("%d/%m/%Y"),
        }
        dados = []
        for tentativa in range(1, tentativas + 1):
            try:
                resp = requests.get(URL_SGS.format(codigo=serie.codigo),
                                    params=params, headers=HEADERS, timeout=30)
                if resp.status_code == 404:  # janela sem dados
                    break
                resp.raise_for_status()
                dados = resp.json()
                break
            except (requests.RequestException, ValueError) as erro:
                if tentativa == tentativas:
                    raise RuntimeError(
                        f"Série {serie.codigo} ({serie.coluna}) falhou após "
                        f"{tentativas} tentativas: {erro}"
                    ) from erro
                time.sleep(pausa * tentativa)
        if dados:
            partes.append(pd.DataFrame(dados))

    if not partes:
        return pd.Series(dtype=float, name=serie.coluna)

    df = pd.concat(partes, ignore_index=True)
    s = pd.Series(
        pd.to_numeric(df["valor"], errors="coerce").to_numpy(),
        index=pd.to_datetime(df["data"], format="%d/%m/%Y"),
        name=serie.coluna,
    )
    s = s[~s.index.duplicated(keep="last")].sort_index()

    if serie.diaria:
        s = s.resample("MS").last()  # meta vigente no fim de cada mês
    return s


def ipca_12_meses(ipca_mensal: pd.Series) -> pd.Series:
    """Acumula o IPCA mensal em 12 meses: produto de (1 + i/100) − 1."""
    fator = (1 + ipca_mensal / 100).rolling(12).apply(np.prod, raw=True)
    return (fator - 1) * 100


def carregar_dados_macro(data_inicio: str = DATA_INICIO_DOWNLOAD) -> pd.DataFrame:
    """Baixa todas as séries e junta por data, SEM preencher valores faltantes.

    Cada série termina na sua própria data de divulgação; as análises usam só
    os meses em que as séries necessárias existem (dropna local).
    """
    inicio = pd.Timestamp(data_inicio)
    fim = pd.Timestamp.today().normalize()
    colunas, avisos = {}, []

    for serie in SERIES:
        try:
            s = baixar_serie_sgs(serie, inicio, fim)
        except RuntimeError as erro:
            if serie.obrigatoria:
                raise
            avisos.append(str(erro))
            continue
        if s.dropna().empty:
            msg = f"Série {serie.codigo} ({serie.coluna}) veio vazia."
            if serie.obrigatoria:
                raise RuntimeError(msg)
            avisos.append(msg)
            continue
        colunas[serie.coluna] = s

    df = pd.DataFrame(colunas)  # alinhamento pela união das datas
    df.index.name = "data"

    if "ipca_mensal" in df:
        df["ipca_12m"] = ipca_12_meses(df["ipca_mensal"])
        # Juro real ex-post: Selic deflacionada pelo IPCA dos últimos 12 meses
        df["juro_real"] = ((1 + df["selic_meta"] / 100)
                           / (1 + df["ipca_12m"] / 100) - 1) * 100

    for aviso in avisos:
        print(f"⚠️  {aviso} (série opcional, análise segue sem ela)")

    return df.reset_index()


def tabela_datas_referencia(df: pd.DataFrame) -> pd.DataFrame:
    """Último mês disponível de cada série: mostra a defasagem de divulgação."""
    base = df.set_index("data")
    linhas = []
    for serie in SERIES:
        if serie.coluna not in base or serie.coluna == "ipca_mensal":
            continue
        s = base[serie.coluna].dropna()
        linhas.append({
            "Série": serie.descricao,
            "Código SGS": serie.codigo,
            "Último dado": s.index.max().strftime("%m/%Y"),
            "Valor": round(float(s.iloc[-1]), 2),
        })
    return pd.DataFrame(linhas)


# ------------------------------------------------------------------------------
# 2. ANÁLISE DE ANTECEDÊNCIA (SELIC → INADIMPLÊNCIA)
# ------------------------------------------------------------------------------
def _mascara_pandemia(datas: pd.DatetimeIndex, janela: int) -> np.ndarray:
    """Marca os meses cuja variação em 12 meses encosta no período da pandemia."""
    ini = pd.Timestamp(PANDEMIA[0])
    fim = pd.Timestamp(PANDEMIA[1]) + pd.DateOffset(months=janela)
    return (datas >= ini) & (datas <= fim)


def correlacao_por_defasagem(df: pd.DataFrame, x: str = "selic_meta",
                             y: str = "inad_total_pf",
                             max_lag: int = MAX_DEFASAGEM,
                             janela: int = JANELA_VARIACAO) -> pd.DataFrame:
    """Correlação entre x defasado (t − lag) e y (t), para lag = 0..max_lag.

    Três versões:
      • nível            — séries brutas (tende a superestimar: ambas têm tendência)
      • variação         — variação em `janela` meses (a versão principal)
      • variação s/ pand. — idem, excluindo meses afetados pela pandemia
    """
    s = df.set_index("data")[[x, y]].dropna().asfreq("MS")
    dx, dy = s[x].diff(janela), s[y].diff(janela)
    fora_pandemia = ~_mascara_pandemia(s.index, janela)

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


def melhor_defasagem(tabela: pd.DataFrame, coluna: str) -> tuple[int, float]:
    """Defasagem com maior correlação positiva (juro maior → inadimplência maior)."""
    serie = tabela[coluna].dropna()
    lag = int(serie.idxmax())
    return lag, float(serie.loc[lag])


def _forca(r: float) -> str:
    r = abs(r)
    if r >= 0.7:
        return "forte"
    if r >= 0.4:
        return "moderada"
    if r >= 0.2:
        return "fraca"
    return "praticamente nula"


# ------------------------------------------------------------------------------
# 3. VISUALIZAÇÃO (PAINEL 2×2)
# ------------------------------------------------------------------------------
def _estilo_eixo(ax, titulo: str, ylabel: str | None = None):
    ax.set_title(titulo, loc="left", fontsize=11, fontweight="bold",
                 color=COR["texto"], pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=COR["texto_sec"], fontsize=9)
    ax.grid(axis="y", color=COR["grade"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(COR["texto_sec"])
    ax.tick_params(colors=COR["texto_sec"], labelsize=9, length=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def _faixa_pandemia(ax, rotulo: bool = False):
    ax.axvspan(pd.Timestamp(PANDEMIA[0]), pd.Timestamp(PANDEMIA[1]),
               color=COR["faixa"], zorder=0)
    if rotulo:
        ax.text(pd.Timestamp(PANDEMIA[0]) + pd.Timedelta(days=20), 0.98,
                "Pandemia", transform=ax.get_xaxis_transform(),
                fontsize=8, color=COR["texto_sec"], va="top")


def _formatar_datas(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _rotulo_final(ax, serie: pd.Series, texto: str, deslocamento: float = 0.0):
    """Rótulo direto no fim da linha (texto em tinta neutra, não na cor da série)."""
    s = serie.dropna()
    ax.annotate(f"{texto}  {_br(s.iloc[-1], 1)}%",
                xy=(s.index[-1], s.iloc[-1]),
                xytext=(6, deslocamento), textcoords="offset points",
                fontsize=8.5, color=COR["texto"], va="center")


def plot_painel_macro(df: pd.DataFrame, tabela_lag: pd.DataFrame,
                      inicio: str = DATA_INICIO_GRAFICOS):
    base = df.set_index("data").loc[inicio:]
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    (ax1, ax2), (ax3, ax4) = axs

    # --- 1. Juros: nominal x real (mesma unidade, um só eixo) ---
    ax1.plot(base.index, base["selic_meta"], color=COR["s1"], linewidth=2,
             label="Selic meta")
    _rotulo_final(ax1, base["selic_meta"], "Selic")
    if "juro_real" in base:
        ax1.plot(base.index, base["juro_real"], color=COR["s2"], linewidth=2,
                 label="Juro real ex-post (Selic − IPCA 12m)")
        _rotulo_final(ax1, base["juro_real"], "Real")
    if "ipca_12m" in base:
        ax1.plot(base.index, base["ipca_12m"], color=COR["s3"], linewidth=2,
                 label="IPCA 12 meses")
        _rotulo_final(ax1, base["ipca_12m"], "IPCA")
    ax1.axhline(0, color=COR["texto_sec"], linewidth=0.8)
    _faixa_pandemia(ax1, rotulo=True)
    _estilo_eixo(ax1, "1. Custo do dinheiro: juro nominal e juro real", "% a.a.")
    ax1.legend(loc="lower right", frameon=False, fontsize=9)
    _formatar_datas(ax1)

    # --- 2. Pressão no orçamento ---
    cr = base["comprometimento_renda"].dropna()
    ax2.plot(cr.index, cr, color=COR["s1"], linewidth=2)
    _rotulo_final(ax2, cr, cr.index[-1].strftime("%m/%Y"))
    _faixa_pandemia(ax2)
    _estilo_eixo(ax2, "2. Comprometimento de renda das famílias com dívidas",
                 "% da renda mensal")
    _formatar_datas(ax2)
        
    # --- 3. Inadimplência por modalidade ---
    linhas = [
        ("inad_credito_pessoal", "Pessoal não consignado", COR["s1"]),
        ("inad_total_pf", "PF total", COR["s2"]),
        ("inad_consignado_total", "Consignado total", COR["s3"]),
        ("inad_consignado_inss", "Consignado INSS", COR["s4"]),
    ]
    finais = []
    for coluna, nome, cor in linhas:
        if coluna in base:
            ax3.plot(base.index, base[coluna], color=cor, linewidth=2, label=nome)
            finais.append((base[coluna].dropna().iloc[-1], coluna, nome))
    # afasta rótulos que ficariam sobrepostos
    finais.sort()
    ultimo_y, desloc = None, {}
    for valor, coluna, _ in finais:
        d = 0.0
        if ultimo_y is not None and valor - ultimo_y < 0.6:
            d = 8.0
        desloc[coluna], ultimo_y = d, valor
    for valor, coluna, nome in finais:
        _rotulo_final(ax3, base[coluna], nome, desloc[coluna])
    _faixa_pandemia(ax3)
    _estilo_eixo(ax3, "3. Inadimplência 90+ por modalidade (mercado, SFN)",
                 "% da carteira")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False,
               fontsize=9, ncol=4)
    _formatar_datas(ax3)

    # --- 4. Correlação por defasagem ---
    lags = tabela_lag.index.to_numpy()
    ax4.bar(lags, tabela_lag["corr_variacao"], width=0.7, color=COR["s1"],
            label="Período completo")
    ax4.plot(lags, tabela_lag["corr_variacao_sem_pandemia"], "o",
             color=COR["s2"], markersize=7, markeredgecolor="white",
             markeredgewidth=1.5, label="Sem pandemia")
    lag_top, r_top = melhor_defasagem(tabela_lag, "corr_variacao")
    ax4.annotate(f"máx.: {lag_top} meses (r = {_br(r_top, 2, True)})",
                 xy=(lag_top, r_top), xytext=(0, 10), textcoords="offset points",
                 ha="center", fontsize=8.5, color=COR["texto"])
    ax4.axhline(0, color=COR["texto_sec"], linewidth=0.8)
    ax4.set_xticks(lags)
    ax4.set_xlabel("Defasagem da Selic (meses)", color=COR["texto_sec"], fontsize=9)
    _estilo_eixo(ax4, f"4. Selic × inadimplência PF: correlação das variações "
                      f"em {JANELA_VARIACAO} meses", "Correlação (r)")
    topo = np.nanmax(tabela_lag[["corr_variacao", "corr_variacao_sem_pandemia"]].to_numpy())
    ax4.set_ylim(top=max(topo, 0) * 1.15 + 0.02)
    ax4.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False,
               fontsize=9, ncol=2)

    fig.suptitle("Diagnóstico macroeconômico do risco de crédito PF no Brasil",
                 fontsize=14, fontweight="bold", color=COR["texto"],
                 x=0.01, ha="left")
    fig.text(0.01, 0.005, "Fonte: Banco Central do Brasil (SGS). Faixa cinza: "
             "período de pandemia (moratórias e renegociações).",
             fontsize=8, color=COR["texto_sec"])
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    plt.show()


# ------------------------------------------------------------------------------
# 4. RESUMO EXECUTIVO (TEXTO GERADO A PARTIR DOS NÚMEROS)
# ------------------------------------------------------------------------------
def _ultimo(df: pd.DataFrame, coluna: str) -> tuple[float, str]:
    s = df.set_index("data")[coluna].dropna()
    return float(s.iloc[-1]), s.index[-1].strftime("%m/%Y")


def _variacao_12m(df: pd.DataFrame, coluna: str) -> float:
    s = df.set_index("data")[coluna].dropna()
    return float(s.iloc[-1] - s.iloc[-13]) if len(s) > 12 else float("nan")


def resumo_executivo(df: pd.DataFrame, tabela_lag: pd.DataFrame) -> list[str]:
    itens = []

    selic, d_selic = _ultimo(df, "selic_meta")
    texto = f"Selic meta em {_br(selic)}% a.a. ({d_selic})"
    if "juro_real" in df:
        real, d_real = _ultimo(df, "juro_real")
        texto += f"; juro real ex-post de {_br(real, 1)}% a.a. ({d_real})"
    itens.append(texto + ".")

    cr, d_cr = _ultimo(df, "comprometimento_renda")
    itens.append(
        f"As famílias comprometem {_br(cr, 1)}% da renda com o serviço de dívidas "
        f"({d_cr}; {_br(_variacao_12m(df, 'comprometimento_renda'), 1, True)} p.p. em 12 meses)."
    )

    inad, d_inad = _ultimo(df, "inad_total_pf")
    itens.append(
        f"A inadimplência PF do mercado está em {_br(inad)}% ({d_inad}; "
        f"{_br(_variacao_12m(df, 'inad_total_pf'), 2, True)} p.p. em 12 meses)."
    )

    lag, r = melhor_defasagem(tabela_lag, "corr_variacao")
    r0 = float(tabela_lag.loc[0, "corr_variacao"])
    lag_sp, r_sp = melhor_defasagem(tabela_lag, "corr_variacao_sem_pandemia")
    if lag == 0:
        texto = (f"A relação entre Selic e inadimplência é {_forca(r)} (r = {_br(r, 2, True)}) "
                 f"e mais intensa sem defasagem: não há sinal claro de antecedência.")
    else:
        texto = (f"A variação da Selic tem a maior correlação com a variação da "
                 f"inadimplência {lag} meses depois (r = {_br(r, 2, True)}, relação {_forca(r)}), "
                 f"contra r = {_br(r0, 2, True)} sem defasagem.")
    texto += f" Excluindo a pandemia, o pico fica em {lag_sp} meses (r = {_br(r_sp, 2, True)})"
    texto += (". O resultado é sensível ao período analisado." if abs(lag_sp - lag) > 3
              else ", o que reforça o resultado.")
    texto += " Isso indica antecedência, não prova causalidade."
    itens.append(texto)

    pessoal, d_p = _ultimo(df, "inad_credito_pessoal")
    inss, _ = _ultimo(df, "inad_consignado_inss")
    texto = (f"Por modalidade ({d_p}): crédito pessoal não consignado com "
             f"{_br(pessoal)}% de inadimplência contra {_br(inss)}% no consignado INSS "
             f"(cerca de {_br(pessoal / inss, 1)}× menor)")
    if "inad_consignado_total" in df:
        consig, _ = _ultimo(df, "inad_consignado_total")
        texto += f"; consignado total: {_br(consig)}%"
    itens.append(texto + ". A comparação com a carteira do Agibank fica no Bloco 3.")

    return itens


# ------------------------------------------------------------------------------
# 5. EXECUÇÃO
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    df_macro = carregar_dados_macro()

    print("=" * 80)
    print("DATAS DE REFERÊNCIA (último dado divulgado de cada série)")
    print("=" * 80)
    display(tabela_datas_referencia(df_macro))

    tabela_defasagem = correlacao_por_defasagem(df_macro)
    plot_painel_macro(df_macro, tabela_defasagem)

    print("=" * 80)
    print("CORRELAÇÃO SELIC (t − defasagem) × INADIMPLÊNCIA PF (t)")
    print("=" * 80)
    display(tabela_defasagem.round(3))

    tabela_juro_real = correlacao_por_defasagem(df_macro, x="juro_real")
    lag_real, r_real = melhor_defasagem(tabela_juro_real, "corr_variacao")
    print(f"\nRobustez: com juro real, o pico fica em {lag_real} meses (r = {_br(r_real, 2, True)}).")
    display(tabela_juro_real.round(3))

    print("\n" + "=" * 80)
    print("RESUMO EXECUTIVO (gerado a partir dos números acima)")
    print("=" * 80)
    for i, item in enumerate(resumo_executivo(df_macro, tabela_defasagem), 1):
        print(f"{i}. {item}")
    print("=" * 80)
