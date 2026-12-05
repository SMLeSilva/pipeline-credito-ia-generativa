# ARQUIVO GERADO A PARTIR DO NOTEBOOK — NÃO EDITE AQUI
# Fonte: data-engine-macro-benchmarking.ipynb, BLOCO 2. Edite o notebook no Kaggle; este arquivo é regenerado pelo GitHub Actions.

# ==============================================================================
# BLOCO 2 — DIAGNÓSTICO DE RISCO DA CARTEIRA PF COM DADOS REAIS (SCR.data / BCB)
# ==============================================================================
from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

try:
    from IPython.display import display
except ImportError:  # fora do Jupyter
    display = print


# ------------------------------------------------------------------------------
# 0. CONFIGURAÇÃO
# ------------------------------------------------------------------------------
PASTA_DADOS = Path("dados_scr")      # cache local dos ZIPs anuais (~180 MB cada)
MESES_HISTORICO = 24                 # meses carregados para a série temporal
CARTEIRA_MINIMA = 1e9                # segmentos com carteira < R$ 1 bi ficam fora dos rankings
PARTICIPACAO_MINIMA_PRODUTO = 5.0    # % da carteira do público para disputar "produto mais arriscado"
LIMIAR_ATRASO_PP = 0.10              # alta do atraso 15–90 considerada relevante (mesmo critério do Bloco 4)
LIMIAR_ATRASO_REL = 0.10             # ...ou alta relativa de 10%
URL_SCR = "https://www.bcb.gov.br/pda/desig/scrdata_{ano}.zip"
OCUPACAO_FOCO = "Aposentado/pensionista"  # público central do Agibank
OCUPACAO_NAO_INFORMADA = "Outros / não informado"
RENDAS_NAO_INFORMADAS = ["Sem rendimento", "Indisponível"]  # falha de cadastro, não perfil

ORDEM_RENDA = ["Sem rendimento", "Até 1 SM", "1 a 2 SM", "2 a 3 SM", "3 a 5 SM",
               "5 a 10 SM", "10 a 20 SM", "Acima de 20 SM", "Indisponível"]

COR = {
    "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "s4": "#eda100",
    "texto": "#0b0b0b", "texto_sec": "#52514e", "grade": "#e4e3df",
    "vazio": "#f0efec",
}
RAMPA_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# Aliases: aceita pequenas variações de nome entre versões do arquivo
ALIASES = {
    "data_base": ["data_base", "database"],
    "cliente": ["cliente", "tipo_de_cliente"],
    "ocupacao": ["cnae_ocupacao", "ocupacao"],
    "porte": ["porte"],
    "modalidade": ["modalidade"],
    "submodalidade": ["submodalidade"],
    "segmento": ["segmento"],
    "numero_de_operacoes": ["numero_de_operacoes"],
    "carteira_ativa": ["carteira_ativa"],
    "carteira_inadimplencia": ["carteira_inadimplencia", "carteira_inadimplida_arrastada"],
    "vencido_15_90": ["vencido_de_15_ate_90_dias", "vencido_acima_de_15_dias"],
    "ativo_problematico": ["ativo_problematico"],
}
OBRIGATORIAS = ["data_base", "cliente", "ocupacao", "porte", "modalidade",
                "carteira_ativa", "carteira_inadimplencia"]
METRICAS = ["carteira_ativa", "carteira_inadimplencia", "vencido_15_90",
            "ativo_problematico", "numero_de_operacoes"]


# ------------------------------------------------------------------------------
# 1. UTILITÁRIOS DE TEXTO E NÚMERO
# ------------------------------------------------------------------------------
def _br(valor: float, casas: int = 2, sinal: bool = False) -> str:
    texto = f"{valor:+,.{casas}f}" if sinal else f"{valor:,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def _reais(valor: float) -> str:
    if abs(valor) >= 1e12:
        return f"R$ {_br(valor / 1e12, 2)} tri"
    if abs(valor) >= 1e9:
        return f"R$ {_br(valor / 1e9, 1)} bi"
    return f"R$ {_br(valor / 1e6, 0)} mi"


def _sem_acento(texto) -> str:
    texto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in texto if not unicodedata.combining(c)).lower().strip()


def _nome_coluna(nome: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _sem_acento(nome)).strip("_")


def _para_numero(serie: pd.Series) -> pd.Series:
    """Converte texto em número aceitando '1.234,56' (padrão BR) ou '1234.56'."""
    s = serie.astype("string").str.strip()
    if s.str.contains(",", regex=False).any():
        s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def mostrar(tabela: pd.DataFrame, nome_indice: str = "recorte"):
    """Exibe a tabela com rótulos repetidos em todas as linhas e números no padrão BR."""
    t = tabela.copy()
    if not isinstance(t.index, pd.RangeIndex):
        if t.index.nlevels == 1 and t.index.name is None:
            t.index.name = nome_indice
        t = t.reset_index()
    try:
        display(t.style.hide(axis="index").format(precision=2, decimal=",", thousands="."))
    except Exception:  # sem jinja2 / fora do Jupyter
        display(t.round(2).to_string(index=False))


def _mapear_unicos(serie: pd.Series, funcao) -> pd.Series:
    """Aplica a classificação só nos valores distintos (rápido em arquivos grandes)."""
    unicos = serie.dropna().unique()
    return serie.map({v: funcao(v) for v in unicos})


# ------------------------------------------------------------------------------
# 2. CLASSIFICAÇÕES (TEXTO DO BCB → CATEGORIAS DA ANÁLISE)
# ------------------------------------------------------------------------------
def classificar_ocupacao(valor) -> str:
    v = _sem_acento(valor)
    if "aposentad" in v or "pensionista" in v:
        return "Aposentado/pensionista"
    if "servidor" in v or "empregado publico" in v:
        return "Servidor/empregado público"
    if "empresa privada" in v:
        return "Empregado setor privado"
    if "sem fins" in v:
        return "Empregado de entidade sem fins lucrativos"
    if "autonomo" in v:
        return "Autônomo"
    if "empresario" in v:
        return "Empresário"
    if re.search(r"\bmei\b", v):
        return "MEI"
    return "Outros / não informado"


def classificar_renda(valor) -> str:
    v = _sem_acento(valor)
    regras = [("sem rendimento", "Sem rendimento"), ("ate 1", "Até 1 SM"),
              ("mais de 1 a 2", "1 a 2 SM"), ("mais de 2 a 3", "2 a 3 SM"),
              ("mais de 3 a 5", "3 a 5 SM"), ("mais de 5 a 10", "5 a 10 SM"),
              ("mais de 10 a 20", "10 a 20 SM"), ("acima de 20", "Acima de 20 SM")]
    for chave, rotulo in regras:
        if chave in v:
            return rotulo
    return "Indisponível"


def classificar_produto(texto) -> str:
    """Agrupa submodalidade (ou modalidade) em produtos comparáveis.

    A ordem das regras importa: 'sem consignação' precisa ser testado antes
    de 'consignação', e cartão consignado antes de consignado.
    """
    v = _sem_acento(texto)
    if "sem consign" in v:
        return "Pessoal sem consignação"
    if "cartao" in v and "consign" in v:
        return "Cartão consignado"
    if "consign" in v:
        return "Consignado"
    if "cartao" in v:
        return "Cartão de crédito"
    if "cheque especial" in v or "adiantamento" in v:
        return "Cheque especial"
    if "veiculo" in v:
        return "Veículos"
    if "imobiliari" in v or "habitac" in v:
        return "Imobiliário"
    if "rural" in v or "agroindustri" in v:
        return "Rural"
    return "Outros"


# ------------------------------------------------------------------------------
# 3. COLETA E LEITURA DO SCR.data
# ------------------------------------------------------------------------------
def baixar_zip_ano(ano: int, pasta: Path = PASTA_DADOS) -> Path | None:
    """Baixa o ZIP anual (uma vez só; depois usa o cache local)."""
    pasta.mkdir(parents=True, exist_ok=True)
    destino = pasta / f"scrdata_{ano}.zip"
    if destino.exists() and zipfile.is_zipfile(destino):
        return destino
    url = URL_SCR.format(ano=ano)
    try:
        with requests.get(url, stream=True, timeout=120,
                          headers={"User-Agent": "Mozilla/5.0 (analise-credito)"}) as r:
            if r.status_code == 404:
                print(f"ℹ️  {ano}: arquivo ainda não publicado pelo BCB.")
                return None
            r.raise_for_status()
            temporario = destino.with_suffix(".part")
            with open(temporario, "wb") as f:
                for bloco in r.iter_content(chunk_size=1 << 20):
                    f.write(bloco)
            temporario.rename(destino)
        print(f"✅ {ano}: {destino.stat().st_size / 1e6:.0f} MB baixados.")
        return destino
    except requests.RequestException as erro:
        print(f"⚠️  {ano}: falha no download ({erro}).")
        return None


def _ler_csv(conteudo: bytes) -> pd.DataFrame:
    """Lê o CSV detectando codificação e separador."""
    for codificacao in ("utf-8-sig", "latin-1"):
        try:
            texto = conteudo.decode(codificacao)
            break
        except UnicodeDecodeError:
            continue
    primeira_linha = texto.split("\n", 1)[0]
    separador = ";" if primeira_linha.count(";") >= primeira_linha.count(",") else ","
    df = pd.read_csv(io.StringIO(texto), sep=separador, dtype=str)
    df.columns = [_nome_coluna(c) for c in df.columns]
    return df


def _padronizar_colunas(df: pd.DataFrame, origem: str) -> pd.DataFrame:
    renomear = {}
    for padrao, opcoes in ALIASES.items():
        achada = next((c for c in opcoes if c in df.columns), None)
        if achada:
            renomear[achada] = padrao
    df = df.rename(columns=renomear)
    faltando = [c for c in OBRIGATORIAS if c not in df.columns]
    if faltando:
        raise ValueError(f"{origem}: colunas ausentes {faltando}. "
                         f"Colunas encontradas: {list(df.columns)}")
    return df


def _data_base(serie: pd.Series) -> pd.Series:
    s = serie.astype("string").str.strip()
    if s.str.fullmatch(r"\d{6}").all():
        datas = pd.to_datetime(s, format="%Y%m")
    elif s.str.contains("/", regex=False).any():
        datas = pd.to_datetime(s, dayfirst=True)
    else:
        datas = pd.to_datetime(s)
    return datas.dt.to_period("M").dt.to_timestamp()


def processar_csv(bruto: pd.DataFrame, origem: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filtra PF, classifica e agrega. Devolve (agregado, mapa de produtos)."""
    df = _padronizar_colunas(bruto, origem)
    pf = _mapear_unicos(df["cliente"], lambda v: _sem_acento(v).startswith("pf")
                        or "fisica" in _sem_acento(v))
    df = df[pf.fillna(False).astype(bool)].copy()

    df["data_base"] = _data_base(df["data_base"])
    df["ocupacao"] = _mapear_unicos(df["ocupacao"], classificar_ocupacao)
    df["renda"] = _mapear_unicos(df["porte"], classificar_renda)
    # Classifica com modalidade + submodalidade juntas (ex.: "Financiamentos rurais | Custeio")
    if "submodalidade" in df:
        df["texto_produto"] = df["submodalidade"].fillna(df["modalidade"])
        chave_produto = df["modalidade"].fillna("") + " | " + df["submodalidade"].fillna("")
    else:
        df["texto_produto"] = df["modalidade"]
        chave_produto = df["modalidade"]
    df["produto"] = _mapear_unicos(chave_produto, classificar_produto)
    df["segmento"] = df["segmento"].fillna("Não informado") if "segmento" in df else "Não informado"

    for col in METRICAS:
        df[col] = _para_numero(df[col]) if col in df else np.nan
    # numero_de_operacoes: -1 (ou texto como "<= 15") = sigilo do BCB
    df["operacoes_suprimidas"] = (df["numero_de_operacoes"].isna()
                                  | (df["numero_de_operacoes"] < 0)).astype(int)
    df.loc[df["numero_de_operacoes"] < 0, "numero_de_operacoes"] = np.nan

    chaves = ["data_base", "ocupacao", "renda", "produto", "segmento"]
    agregado = (df.groupby(chaves, observed=True)[METRICAS + ["operacoes_suprimidas"]]
                  .sum(min_count=1).reset_index())
    mapa = (df.groupby(["texto_produto", "produto"], observed=True)["carteira_ativa"]
              .sum().reset_index())
    return agregado, mapa


def carregar_scr_pf(meses: int = MESES_HISTORICO) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega os últimos `meses` meses do SCR.data, só pessoa física, já agregados."""
    hoje = pd.Timestamp.today()
    inicio = (hoje - pd.DateOffset(months=meses + 3)).to_period("M").to_timestamp()
    agregados, mapas = [], []

    for ano in range(inicio.year, hoje.year + 1):
        caminho = baixar_zip_ano(ano)
        if caminho is None:
            continue
        with zipfile.ZipFile(caminho) as zf:
            for nome in sorted(n for n in zf.namelist() if n.lower().endswith(".csv")):
                achado = re.search(r"(20\d{2})(\d{2})", Path(nome).stem)
                if achado and pd.Timestamp(f"{achado[1]}-{achado[2]}-01") < inicio:
                    continue  # mês fora da janela: nem lê
                agregado, mapa = processar_csv(_ler_csv(zf.read(nome)), nome)
                agregados.append(agregado)
                mapas.append(mapa)
                print(f"   • {nome}: {agregado['carteira_ativa'].sum() / 1e12:.2f} tri (PF)")

    if not agregados:
        raise RuntimeError("Nenhum arquivo do SCR.data foi carregado. Verifique a conexão "
                           f"ou coloque os ZIPs manualmente em '{PASTA_DADOS}/'.")

    df = pd.concat(agregados, ignore_index=True)
    ultimos = sorted(df["data_base"].unique())[-meses:]
    df = df[df["data_base"].isin(ultimos)].reset_index(drop=True)
    df["renda"] = pd.Categorical(df["renda"], categories=ORDEM_RENDA, ordered=True)

    mapa = mapas[-1].sort_values("carteira_ativa", ascending=False)  # mês mais recente
    return df, mapa


# ------------------------------------------------------------------------------
# 4. INDICADORES
# ------------------------------------------------------------------------------
def indicadores(df: pd.DataFrame, por: list[str] | None = None) -> pd.DataFrame:
    """Taxas ponderadas por saldo (como BCB e bancos calculam), não por cliente."""
    if por:
        g = df.groupby(por, observed=True)[METRICAS].sum(min_count=1)
    else:
        g = df[METRICAS].sum(min_count=1).to_frame().T
    total = g["carteira_ativa"].sum()
    out = pd.DataFrame(index=g.index)
    out["carteira_R$_bi"] = g["carteira_ativa"] / 1e9
    out["participacao_%"] = g["carteira_ativa"] / total * 100
    out["inadimplencia_%"] = g["carteira_inadimplencia"] / g["carteira_ativa"] * 100
    out["atraso_15_90_%"] = g["vencido_15_90"] / g["carteira_ativa"] * 100
    out["ativo_problematico_%"] = g["ativo_problematico"] / g["carteira_ativa"] * 100
    out["inadimplente_R$_bi"] = g["carteira_inadimplencia"] / 1e9
    return out


def recorte(df: pd.DataFrame, mes: pd.Timestamp, ocupacao: str | None = None) -> pd.DataFrame:
    sel = df[df["data_base"] == mes]
    return sel[sel["ocupacao"] == ocupacao] if ocupacao else sel


def mes_anterior(df: pd.DataFrame, mes: pd.Timestamp, meses: int = 12) -> pd.Timestamp | None:
    alvo = mes - pd.DateOffset(months=meses)
    return alvo if alvo in set(df["data_base"]) else None


def visao_geral(df: pd.DataFrame, mes: pd.Timestamp) -> pd.DataFrame:
    linhas = {"PF total": recorte(df, mes), OCUPACAO_FOCO: recorte(df, mes, OCUPACAO_FOCO)}
    tabela = pd.concat({k: indicadores(v) for k, v in linhas.items()}).droplevel(1)
    tabela["participacao_%"] = tabela["carteira_R$_bi"] / tabela.loc["PF total", "carteira_R$_bi"] * 100
    return tabela


def segmentos_de_risco(df: pd.DataFrame, mes: pd.Timestamp, topo: int = 10,
                       ordenar_por: str = "inadimplencia_%",
                       so_informados: bool = True) -> pd.DataFrame:
    """Ocupação × produto × renda, só segmentos com carteira relevante.

    ordenar_por="inadimplencia_%"     → onde a TAXA é maior (risco por real emprestado)
    ordenar_por="inadimplente_R$_bi"  → onde está o DINHEIRO inadimplente (impacto)
    so_informados=True                → exclui renda e ocupação não informadas
                                        (problema de cadastro, não perfil de cliente)
    """
    t = indicadores(recorte(df, mes), ["ocupacao", "produto", "renda"])
    t["participacao_no_inadimplente_%"] = (t["inadimplente_R$_bi"]
                                           / t["inadimplente_R$_bi"].sum() * 100)
    t = t[t["carteira_R$_bi"] * 1e9 >= CARTEIRA_MINIMA]
    if so_informados:
        renda = t.index.get_level_values("renda")
        ocupacao = t.index.get_level_values("ocupacao")
        t = t[~renda.isin(RENDAS_NAO_INFORMADAS) & (ocupacao != OCUPACAO_NAO_INFORMADA)]
    return t.sort_values(ordenar_por, ascending=False).head(topo).reset_index()


def qualidade_cadastro(df: pd.DataFrame, mes: pd.Timestamp) -> pd.DataFrame:
    """Quanto da carteira não tem ocupação ou renda informada, e quão arriscada ela é."""
    pf, ap = recorte(df, mes), recorte(df, mes, OCUPACAO_FOCO)

    def linha(base: pd.DataFrame, mascara: pd.Series, nome: str) -> dict:
        sel, resto = base[mascara], base[~mascara]
        taxa = lambda d: d["carteira_inadimplencia"].sum() / d["carteira_ativa"].sum() * 100
        return {
            "recorte": nome,
            "carteira_R$_bi": sel["carteira_ativa"].sum() / 1e9,
            "%_da_carteira": sel["carteira_ativa"].sum() / base["carteira_ativa"].sum() * 100,
            "inadimplencia_no_recorte_%": taxa(sel),
            "inadimplencia_no_restante_%": taxa(resto),
        }

    return pd.DataFrame([
        linha(pf, pf["ocupacao"] == OCUPACAO_NAO_INFORMADA, "PF sem ocupação informada"),
        linha(pf, pf["renda"].isin(RENDAS_NAO_INFORMADAS), "PF sem renda informada"),
        linha(ap, ap["renda"].isin(RENDAS_NAO_INFORMADAS), "Aposentados sem renda informada"),
    ])


def conferir_cartao_consignado(mapa: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Lista todas as submodalidades de cartão ou consignado e diz onde está o cartão consignado."""
    chave = mapa["texto_produto"].map(_sem_acento)
    sel = mapa[chave.str.contains("cartao|consign|benefic", regex=True)].copy()
    sel["carteira_R$_bi"] = sel["carteira_ativa"] / 1e9
    if (sel["produto"] == "Cartão consignado").any():
        msg = ("O BCB separa o cartão consignado em submodalidade própria: "
               "ele aparece como 'Cartão consignado' nas análises.")
    else:
        msg = ("O SCR.data não tem submodalidade própria para cartão consignado ou cartão "
               "benefício. Pela base, não dá para saber se essas operações estão em 'Cartão de "
               "crédito' ou em 'Crédito pessoal com consignação'. Para esse produto, use os "
               "números divulgados pelo próprio Agibank (Bloco 3).")
    return sel[["texto_produto", "produto", "carteira_R$_bi"]], msg


def evolucao_mensal(df: pd.DataFrame, ocupacao: str, produtos: list[str]) -> pd.DataFrame:
    sel = df[(df["ocupacao"] == ocupacao) & (df["produto"].isin(produtos))]
    return indicadores(sel, ["data_base", "produto"])["inadimplencia_%"].unstack("produto")


# ------------------------------------------------------------------------------
# 5. VISUALIZAÇÃO (PAINEL 2×2)
# ------------------------------------------------------------------------------
def _estilo(ax, titulo: str, eixo_x: str | None = None, grade: str = "x"):
    ax.set_title(titulo, loc="left", fontsize=11, fontweight="bold", color=COR["texto"], pad=10)
    if eixo_x:
        ax.set_xlabel(eixo_x, color=COR["texto_sec"], fontsize=9)
    if grade != "none":
        ax.grid(axis=grade, color=COR["grade"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(COR["texto_sec"])
    ax.tick_params(colors=COR["texto_sec"], labelsize=9, length=0)


def _fmt_pct(ax, eixo: str = "x"):
    f = FuncFormatter(lambda v, _: f"{v:g}%".replace(".", ","))
    (ax.xaxis if eixo == "x" else ax.yaxis).set_major_formatter(f)


def plot_painel(df: pd.DataFrame, mes: pd.Timestamp):
    rotulo_mes = mes.strftime("%m/%Y")
    fig, axs = plt.subplots(2, 2, figsize=(17, 11))
    (ax1, ax2), (ax3, ax4) = axs

    # --- 1. Inadimplência por ocupação ---
    t1 = indicadores(recorte(df, mes), ["ocupacao"])
    t1 = t1[t1["carteira_R$_bi"] * 1e9 >= CARTEIRA_MINIMA].sort_values("inadimplencia_%")
    ax1.barh(t1.index, t1["inadimplencia_%"], color=COR["s1"], height=0.6)
    for i, (ocup, linha) in enumerate(t1.iterrows()):
        ax1.text(linha["inadimplencia_%"], i, f"  {_br(linha['inadimplencia_%'])}%  "
                 f"({_reais(linha['carteira_R$_bi'] * 1e9)})",
                 va="center", fontsize=8.5, color=COR["texto"])
    for rotulo in ax1.get_yticklabels():
        if rotulo.get_text() == OCUPACAO_FOCO:
            rotulo.set_fontweight("bold")
            rotulo.set_color(COR["texto"])
    ax1.set_xlim(0, t1["inadimplencia_%"].max() * 1.45)
    _fmt_pct(ax1)
    _estilo(ax1, f"1. Inadimplência 90+ por ocupação — PF ({rotulo_mes})",
            "% da carteira (entre parênteses: tamanho da carteira)")

    # --- 2. Produto: aposentados x PF total ---
    ap = indicadores(recorte(df, mes, OCUPACAO_FOCO), ["produto"])
    pf = indicadores(recorte(df, mes), ["produto"])
    ap = ap[ap["carteira_R$_bi"] * 1e9 >= CARTEIRA_MINIMA].sort_values("inadimplencia_%")
    pf = pf.reindex(ap.index)
    y = np.arange(len(ap))
    ax2.barh(y, ap["inadimplencia_%"], color=COR["s1"], height=0.6, label=OCUPACAO_FOCO)
    ax2.plot(pf["inadimplencia_%"], y, "o", color=COR["s2"], markersize=8,
             markeredgecolor="white", markeredgewidth=1.5, label="PF total")
    for i, (v, v_pf) in enumerate(zip(ap["inadimplencia_%"], pf["inadimplencia_%"])):
        ax2.text(np.nanmax([v, v_pf]), i, f"   {_br(v)}%  (PF: {_br(v_pf)}%)",
                 va="center", fontsize=8.5, color=COR["texto"])
    ax2.set_yticks(y, ap.index)
    ax2.set_xlim(0, np.nanmax([ap["inadimplencia_%"].max(), pf["inadimplencia_%"].max()]) * 1.45)
    _fmt_pct(ax2)
    _estilo(ax2, f"2. Inadimplência por produto: aposentados × PF total ({rotulo_mes})",
            "% da carteira")
    ax2.legend(loc="lower right", frameon=False, fontsize=9)

    # --- 3. Mapa de calor produto × renda (aposentados) ---
    base = recorte(df, mes, OCUPACAO_FOCO)
    base = base[~base["renda"].isin(RENDAS_NAO_INFORMADAS)]
    t3 = indicadores(base, ["produto", "renda"])
    taxa = t3["inadimplencia_%"].unstack("renda")
    tamanho = t3["carteira_R$_bi"].unstack("renda") * 1e9
    taxa = taxa.where(tamanho >= CARTEIRA_MINIMA)
    taxa = taxa.loc[taxa.notna().any(axis=1), taxa.notna().any(axis=0)]
    taxa = taxa.reindex(index=ap.index[::-1].intersection(taxa.index, sort=False))
    mapa_cor = LinearSegmentedColormap.from_list("seq", RAMPA_SEQ)
    mapa_cor.set_bad(COR["vazio"])
    im = ax3.imshow(np.ma.masked_invalid(taxa.to_numpy(dtype=float)), cmap=mapa_cor, aspect="auto")
    vmax = np.nanmax(taxa.to_numpy(dtype=float))
    for i in range(taxa.shape[0]):
        for j in range(taxa.shape[1]):
            v = taxa.iat[i, j]
            ax3.text(j, i, "—" if pd.isna(v) else _br(v, 1), ha="center", va="center",
                     fontsize=8.5,
                     color=COR["texto_sec"] if pd.isna(v)
                     else ("white" if v > vmax * 0.55 else COR["texto"]))
    ax3.set_xticks(range(taxa.shape[1]), taxa.columns, rotation=30, ha="right")
    ax3.set_yticks(range(taxa.shape[0]), taxa.index)
    _estilo(ax3, f"3. Aposentados: inadimplência (%) por produto e faixa de renda",
            f"Faixa de renda (salários-mínimos; sem renda informada fora). "
            f"'—' = carteira < {_reais(CARTEIRA_MINIMA)}",
            grade="none")
    ax3.grid(False)
    barra = fig.colorbar(im, ax=ax3, fraction=0.035, pad=0.02)
    barra.ax.tick_params(labelsize=8, colors=COR["texto_sec"], length=0)
    barra.outline.set_visible(False)

    # --- 4. Evolução mensal (aposentados, 4 maiores produtos) ---
    maiores = list(ap.sort_values("carteira_R$_bi", ascending=False).index[:4])
    evol = evolucao_mensal(df, OCUPACAO_FOCO, maiores)
    cores = [COR["s1"], COR["s2"], COR["s3"], COR["s4"]]
    finais = []
    for produto, cor in zip(maiores, cores):
        s = evol[produto].dropna()
        ax4.plot(s.index, s, color=cor, linewidth=2, label=produto)
        finais.append((s.iloc[-1], s.index[-1], produto))
    finais.sort()
    anterior = None
    for valor, data, produto in finais:
        desloc = 8 if anterior is not None and valor - anterior < 0.4 else 0
        ax4.annotate(f"{produto}  {_br(valor, 1)}%", xy=(data, valor), xytext=(6, desloc),
                     textcoords="offset points", fontsize=8.5, color=COR["texto"], va="center")
        anterior = valor
    ax4.set_xticks(pd.date_range(evol.index.min(), evol.index.max(), freq="3MS"))
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
    _fmt_pct(ax4, "y")
    _estilo(ax4, "4. Aposentados: evolução mensal da inadimplência por produto",
            grade="y")
    ax4.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False,
               fontsize=9, ncol=4)
    ax4.margins(x=0.02)
    ax4.set_xlim(right=ax4.get_xlim()[1] + (ax4.get_xlim()[1] - ax4.get_xlim()[0]) * 0.25)

    fig.suptitle("Diagnóstico de risco de crédito PF — foco em aposentados e pensionistas",
                 fontsize=14, fontweight="bold", color=COR["texto"], x=0.01, ha="left")
    fig.text(0.01, 0.005, "Fonte: Banco Central do Brasil — SCR.data (todas as operações do "
             "Sistema Financeiro Nacional). Inadimplência = carteira com parcela vencida há "
             "mais de 90 dias ÷ carteira ativa.", fontsize=8, color=COR["texto_sec"])
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    plt.show()


# ------------------------------------------------------------------------------
# 6. INSIGHTS (TEXTO GERADO A PARTIR DOS NÚMEROS)
# ------------------------------------------------------------------------------
def gerar_insights(df: pd.DataFrame, mes: pd.Timestamp) -> tuple[list[str], dict]:
    rotulo = mes.strftime("%m/%Y")
    mes_12 = mes_anterior(df, mes)
    itens = []

    geral = visao_geral(df, mes)
    pf, ap = geral.loc["PF total"], geral.loc[OCUPACAO_FOCO]
    texto = (f"A carteira PF do sistema soma {_reais(pf['carteira_R$_bi'] * 1e9)} com "
             f"inadimplência de {_br(pf['inadimplencia_%'])}% ({rotulo})")
    if mes_12 is not None:
        ant = indicadores(recorte(df, mes_12)).iloc[0]
        texto += (f"; há 12 meses era {_br(ant['inadimplencia_%'])}% "
                  f"({_br(pf['inadimplencia_%'] - ant['inadimplencia_%'], 2, True)} p.p.)")
    itens.append(texto + ".")

    ocup = indicadores(recorte(df, mes), ["ocupacao"])
    ocup = ocup[ocup["carteira_R$_bi"] * 1e9 >= CARTEIRA_MINIMA].sort_values("inadimplencia_%")
    posicao = list(ocup.index).index(OCUPACAO_FOCO) + 1
    ranking = ("a menor" if posicao == 1 else f"a {posicao}ª menor")
    itens.append(
        f"Aposentados e pensionistas detêm {_br(ap['participacao_%'], 1)}% da carteira PF "
        f"({_reais(ap['carteira_R$_bi'] * 1e9)}), com inadimplência de "
        f"{_br(ap['inadimplencia_%'])}%: {ranking} entre as {len(ocup)} ocupações."
    )

    cad = qualidade_cadastro(df, mes).set_index("recorte")
    sem_ocup = cad.loc["PF sem ocupação informada"]
    itens.append(
        f"Qualidade do cadastro: {_br(sem_ocup['%_da_carteira'], 1)}% da carteira PF "
        f"({_reais(sem_ocup['carteira_R$_bi'] * 1e9)}) não tem ocupação informada, com "
        f"inadimplência de {_br(sem_ocup['inadimplencia_no_recorte_%'])}% contra "
        f"{_br(sem_ocup['inadimplencia_no_restante_%'])}% no restante. Parte dos aposentados "
        f"está nesse grupo: o tamanho da carteira deles em reais está subestimado, e as taxas "
        f"refletem as operações em que a ocupação foi informada."
    )

    prod = indicadores(recorte(df, mes, OCUPACAO_FOCO), ["produto"])
    prod["participacao_no_inadimplente_%"] = (prod["inadimplente_R$_bi"]
                                              / prod["inadimplente_R$_bi"].sum() * 100)
    prod = prod[prod["carteira_R$_bi"] * 1e9 >= CARTEIRA_MINIMA]
    maior = prod["carteira_R$_bi"].idxmax()
    # "Mais arriscado" só entre produtos relevantes: evita eleger nichos (ex.: cheque especial)
    relevantes = prod[prod["participacao_%"] >= PARTICIPACAO_MINIMA_PRODUTO]
    pior_taxa = relevantes["inadimplencia_%"].idxmax()
    maior_saldo = prod["inadimplente_R$_bi"].idxmax()

    texto = (f"Entre aposentados, o maior produto é {maior} "
             f"({_br(prod.loc[maior, 'participacao_%'], 1)}% da carteira, inadimplência "
             f"{_br(prod.loc[maior, 'inadimplencia_%'])}%).")
    if pior_taxa != maior:
        razao = prod.loc[pior_taxa, "inadimplencia_%"] / prod.loc[maior, "inadimplencia_%"]
        texto += (f" Entre os produtos com ao menos {_br(PARTICIPACAO_MINIMA_PRODUTO, 0)}% da "
                  f"carteira, o mais arriscado é {pior_taxa} "
                  f"({_br(prod.loc[pior_taxa, 'inadimplencia_%'])}%, "
                  f"{_br(razao, 1)}× o {maior}).")
    itens.append(texto)

    texto = (f"O maior saldo inadimplente dos aposentados está em {maior_saldo}: "
             f"{_reais(prod.loc[maior_saldo, 'inadimplente_R$_bi'] * 1e9)}, ou "
             f"{_br(prod.loc[maior_saldo, 'participacao_no_inadimplente_%'], 1)}% do total "
             f"inadimplente do grupo")
    if maior_saldo != maior:
        texto += (f", acima do {maior} ({_reais(prod.loc[maior, 'inadimplente_R$_bi'] * 1e9)}) "
                  f"mesmo com carteira {_br(prod.loc[maior, 'carteira_R$_bi'] / prod.loc[maior_saldo, 'carteira_R$_bi'], 1)}× menor")
    itens.append(texto + ".")

    renda = indicadores(recorte(df, mes, OCUPACAO_FOCO), ["renda"])
    renda = renda[(renda["carteira_R$_bi"] * 1e9 >= CARTEIRA_MINIMA)
                  & (~renda.index.isin(RENDAS_NAO_INFORMADAS))]
    faixa_critica = renda["inadimplencia_%"].idxmax()
    faixa_menor = renda["inadimplencia_%"].idxmin()
    sem_renda_ap = cad.loc["Aposentados sem renda informada", "%_da_carteira"]
    itens.append(
        f"Por renda (aposentados), a inadimplência vai de {_br(renda['inadimplencia_%'].min())}% "
        f"({faixa_menor}) a {_br(renda['inadimplencia_%'].max())}% ({faixa_critica}). "
        f"Os {_br(sem_renda_ap, 1)}% da carteira sem renda informada ficaram fora da comparação."
    )

    seg = segmentos_de_risco(df[df["ocupacao"] == OCUPACAO_FOCO], mes, topo=1)
    if not seg.empty:
        linha = seg.iloc[0]
        p, r = linha["produto"], linha["renda"]
        itens.append(
            f"Segmento de maior risco entre aposentados (carteira ≥ {_reais(CARTEIRA_MINIMA)}): "
            f"{p}, renda {r}, com {_br(linha['inadimplencia_%'])}% de inadimplência "
            f"sobre {_reais(linha['carteira_R$_bi'] * 1e9)}."
        )

    if mes_12 is not None:
        atraso_hoje = ap["atraso_15_90_%"]
        atraso_ant = indicadores(recorte(df, mes_12, OCUPACAO_FOCO)).iloc[0]["atraso_15_90_%"]
        if pd.notna(atraso_hoje) and pd.notna(atraso_ant):
            direcao = "subiu" if atraso_hoje > atraso_ant else "caiu"
            relevante = ((atraso_hoje - atraso_ant) >= LIMIAR_ATRASO_PP
                         or (atraso_hoje / atraso_ant - 1) >= LIMIAR_ATRASO_REL)
            if atraso_hoje <= atraso_ant:
                leitura = "sinal de alívio à frente"
            elif relevante:
                leitura = "sinal de pressão à frente"
            else:
                leitura = "alta ainda pequena, mas que vale monitorar"
            itens.append(
                f"Atraso inicial (15–90 dias) dos aposentados {direcao} de "
                f"{_br(atraso_ant)}% para {_br(atraso_hoje)}% em 12 meses: "
                f"{leitura}, já que esse atraso costuma virar inadimplência 90+."
            )

    kpis = {
        "mes_referencia": rotulo,
        "npl_pf_mercado_pct": round(float(pf["inadimplencia_%"]), 2),
        "npl_aposentados_pct": round(float(ap["inadimplencia_%"]), 2),
        "carteira_aposentados_reais": float(ap["carteira_R$_bi"] * 1e9),
        "carteira_inadimplente_aposentados_reais": float(ap["inadimplente_R$_bi"] * 1e9),
        # produto de maior risco = maior saldo inadimplente (impacto em reais)
        "produto_maior_risco": maior_saldo,
        "npl_produto_maior_risco_pct": round(float(prod.loc[maior_saldo, "inadimplencia_%"]), 2),
        "inadimplente_produto_maior_risco_reais": float(prod.loc[maior_saldo, "inadimplente_R$_bi"] * 1e9),
        # maior taxa entre produtos com participação relevante
        "produto_maior_taxa": pior_taxa,
        "npl_produto_maior_taxa_pct": round(float(prod.loc[pior_taxa, "inadimplencia_%"]), 2),
        "faixa_renda_critica": faixa_critica,
    }
    return itens, kpis


# ------------------------------------------------------------------------------
# 7. EXECUÇÃO
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    print("Carregando SCR.data (primeira execução baixa ~180 MB por ano)...")
    df_scr, mapa_produtos = carregar_scr_pf()
    mes_ref = df_scr["data_base"].max()
    rotulo_ref = mes_ref.strftime("%m/%Y")

    print("\n" + "=" * 80)
    print(f"1. VISÃO GERAL — {rotulo_ref}")
    print("=" * 80)
    mostrar(visao_geral(df_scr, mes_ref))

    print("\n" + "=" * 80)
    print("2. INADIMPLÊNCIA POR OCUPAÇÃO (PF)")
    print("=" * 80)
    mostrar(indicadores(recorte(df_scr, mes_ref), ["ocupacao"])
            .sort_values("inadimplencia_%", ascending=False))

    print("\n" + "=" * 80)
    print(f"3. {OCUPACAO_FOCO.upper()}: INADIMPLÊNCIA POR PRODUTO")
    print("=" * 80)
    mostrar(indicadores(recorte(df_scr, mes_ref, OCUPACAO_FOCO), ["produto"])
            .sort_values("carteira_R$_bi", ascending=False))

    print("\n" + "=" * 80)
    print(f"4. {OCUPACAO_FOCO.upper()}: INADIMPLÊNCIA POR FAIXA DE RENDA")
    print("=" * 80)
    mostrar(indicadores(recorte(df_scr, mes_ref, OCUPACAO_FOCO), ["renda"]))
    print("Obs.: 'Sem rendimento' e 'Indisponível' são falhas de cadastro "
          "(todo aposentado recebe benefício) e ficam fora dos rankings e insights.")

    print("\n" + "=" * 80)
    print(f"5. {OCUPACAO_FOCO.upper()} NO CONSIGNADO: POR SEGMENTO DE INSTITUIÇÃO")
    print("=" * 80)
    consig = recorte(df_scr, mes_ref, OCUPACAO_FOCO)
    mostrar(indicadores(consig[consig["produto"] == "Consignado"], ["segmento"])
            .sort_values("carteira_R$_bi", ascending=False))

    print("\n" + "=" * 80)
    print(f"6. SEGMENTOS DE MAIOR RISCO — PF (carteira ≥ {_reais(CARTEIRA_MINIMA)}, "
          "só com renda e ocupação informadas)")
    print("=" * 80)
    mostrar(segmentos_de_risco(df_scr, mes_ref))

    print("\n" + "=" * 80)
    print("7. ONDE ESTÁ O DINHEIRO INADIMPLENTE — PF (maior saldo inadimplente)")
    print("=" * 80)
    mostrar(segmentos_de_risco(df_scr, mes_ref, ordenar_por="inadimplente_R$_bi"))

    print("\n" + "=" * 80)
    print("8. QUALIDADE DO CADASTRO (ocupação e renda não informadas)")
    print("=" * 80)
    mostrar(qualidade_cadastro(df_scr, mes_ref))

    plot_painel(df_scr, mes_ref)

    print("=" * 80)
    print("9. INSIGHTS DO DIAGNÓSTICO (gerados a partir dos números)")
    print("=" * 80)
    insights, kpis_carteira = gerar_insights(df_scr, mes_ref)
    for i, item in enumerate(insights, 1):
        print(f"{i}. {item}")

    print("\n" + "=" * 80)
    print(f"CONFERÊNCIA ({rotulo_ref}): como as submodalidades do BCB viraram produtos")
    print("=" * 80)
    conferencia = mapa_produtos.assign(**{"carteira_R$_bi": lambda d: d["carteira_ativa"] / 1e9})
    mostrar(conferencia[["texto_produto", "produto", "carteira_R$_bi"]].head(25)
            .reset_index(drop=True))

    print("\n" + "=" * 80)
    print("CONFERÊNCIA: todas as submodalidades de cartão e consignado")
    print("=" * 80)
    cartoes, aviso_cartao = conferir_cartao_consignado(mapa_produtos)
    mostrar(cartoes.reset_index(drop=True))
    print(f"→ {aviso_cartao}")
    print("\n✅ Diagnóstico concluído. KPIs disponíveis em `kpis_carteira` para o Bloco 4.")
