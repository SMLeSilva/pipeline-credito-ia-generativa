"""Avaliação reproduzível do agente de crédito (src/bloco5_agente.py).

Uso (o executado em 12/2026: os dois comandos abaixo com --sim):
    python eval/rodar_avaliacao.py --estimar            # só mostra o custo estimado (não chama o modelo)
    python eval/rodar_avaliacao.py                       # estima, pede confirmação e roda (modelo do site)
    python eval/rodar_avaliacao.py --modelo claude-haiku-5-5   # modelo barato
    python eval/rodar_avaliacao.py --sim --ids f01_selic,x01_nubank

Saídas: eval/resultados.csv (uma linha por pergunta) e eval/RESULTADOS.md (resumo + falhas).

Decisão: o agente NÃO foi alterado. Ele já devolve as ferramentas usadas (`trilha`) e os tokens
(`uso`). O que faltava para medir custo e fallback (tokens de escrita no cache, o modelo que
respondeu e as tentativas de fallback em `usage.iterations`) é capturado por um invólucro em volta
do cliente da API, que só registra cada resposta e a devolve sem mudar nada.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.bloco5_agente import (DEFINICOES_FERRAMENTAS, MODELO_PADRAO, SISTEMA_AGENTE,  # noqa: E402
                               _NUMERO_RESPOSTA, _interpretacoes, carregar_dados_agente,
                               criar_agente)

PASTA = Path(__file__).resolve().parent
ARQ_PERGUNTAS = PASTA / "perguntas.jsonl"
ARQ_CSV = PASTA / "resultados.csv"
ARQ_MD = PASTA / "RESULTADOS.md"

# Preço em US$ por milhão de tokens (platform.claude.com/docs/en/about-claude/pricing, 12/2026).
# O cache automático do agente é de 5 minutos: escrita = 1,25× a entrada.
PRECOS = {
    "claude-sonnet-5-5": {"entrada": 2.00, "cache_escrita": 2.50, "cache_leitura": 0.10, "saida": 10.00},
    "claude-haiku-5-5":  {"entrada": 0.10, "cache_escrita": 0.125, "cache_leitura": 0.01, "saida": 0.50},
    "claude-opus-5-5":   {"entrada": 4.00, "cache_escrita": 5.00, "cache_leitura": 0.20, "saida": 20.00},
    "claude-sonnet-5":   {"entrada": 2.00, "cache_escrita": 2.50, "cache_leitura": 0.20, "saida": 10.00},
}

# Os números esperados em perguntas.jsonl foram tirados de data/ nesta data-base.
DADOS_REFERENCIA = {"ultimo_mes_scr": "2026-10-01", "ultimo_trimestre_agibank": "3T26"}

# Premissas da ESTIMATIVA de custo (antes de rodar), propositalmente conservadoras.
PASSOS_ESTIMADOS = 3            # passos médios por pergunta
TOKENS_RESULTADO_POR_PASSO = 1500  # o que cada resultado de ferramenta acrescenta ao histórico
SAIDA_ESTIMADA_POR_PERGUNTA = 4000  # inclui o raciocínio interno (esforço medium)

# Frases que indicam que o agente reconheceu não ter o dado (perguntas fora do escopo).
SINAIS_SEM_DADO = re.compile(
    r"não (tenho|há|possuo|existe|existem|consigo|permite|permitem|cobre|cobrem|inclu|traz|trazem|"
    r"identifica|estão disponíveis|está disponível|dispon)|sem dados|fora do (escopo|alcance)|"
    r"não é possível|nenhuma das ferramentas|não posso|indisponíve", re.IGNORECASE)


# ------------------------------------------------------------------------------
# Invólucro do cliente: registra cada resposta da API sem alterar o comportamento
# ------------------------------------------------------------------------------
class _MensagensGravadas:
    def __init__(self, original, registro: list):
        self._original, self._registro = original, registro

    def create(self, **kwargs):
        resposta = self._original.create(**kwargs)
        self._registro.append(resposta)
        return resposta

    def __getattr__(self, nome):
        return getattr(self._original, nome)


class _BetaGravado:
    def __init__(self, original, registro: list):
        self._original = original
        self.messages = _MensagensGravadas(original.messages, registro)

    def __getattr__(self, nome):
        return getattr(self._original, nome)


class ClienteGravador:
    def __init__(self, cliente):
        self._cliente = cliente
        self.respostas: list = []
        self.messages = _MensagensGravadas(cliente.messages, self.respostas)
        self.beta = _BetaGravado(cliente.beta, self.respostas)

    def __getattr__(self, nome):
        return getattr(self._cliente, nome)


# ------------------------------------------------------------------------------
# Custo e fallback a partir das respostas registradas
# ------------------------------------------------------------------------------
def _preco(modelo: str) -> dict:
    for nome, p in PRECOS.items():
        if modelo.startswith(nome):
            return p
    raise KeyError(f"sem preço para '{modelo}': acrescente em PRECOS")


def _custo_uso(u, modelo: str) -> float:
    p = _preco(modelo)
    g = lambda c: getattr(u, c, 0) or 0  # noqa: E731
    return (g("input_tokens") * p["entrada"] + g("cache_creation_input_tokens") * p["cache_escrita"]
            + g("cache_read_input_tokens") * p["cache_leitura"] + g("output_tokens") * p["saida"]) / 1e6


def medir_respostas(respostas: list, modelo_pedido: str) -> dict:
    """Soma tokens e custo de todas as chamadas de uma pergunta e detecta fallback.

    Com fallback no servidor, `usage.iterations` lista cada tentativa (cada uma cobrada no preço do
    próprio modelo); o `usage` de cima descreve só a tentativa que respondeu."""
    t = {"entrada": 0, "saida": 0, "cache_leitura": 0, "cache_escrita": 0, "custo": 0.0,
         "fallback": False, "modelos": set()}
    for r in respostas:
        u = r.usage
        iteracoes = getattr(u, "iterations", None) or []
        partes = [(it, getattr(it, "model", None) or r.model) for it in iteracoes] or [(u, r.model)]
        for parte, modelo in partes:
            t["entrada"] += getattr(parte, "input_tokens", 0) or 0
            t["saida"] += getattr(parte, "output_tokens", 0) or 0
            t["cache_leitura"] += getattr(parte, "cache_read_input_tokens", 0) or 0
            t["cache_escrita"] += getattr(parte, "cache_creation_input_tokens", 0) or 0
            t["custo"] += _custo_uso(parte, modelo)
        if any(getattr(it, "type", "") == "fallback_message" for it in iteracoes):
            t["fallback"] = True
        if r.model and not r.model.startswith(modelo_pedido):
            t["fallback"] = True
        t["modelos"].add(r.model)
    return t


# ------------------------------------------------------------------------------
# Critérios de acerto
# ------------------------------------------------------------------------------
def numeros_da_resposta(texto: str) -> list[str]:
    return _NUMERO_RESPOSTA.findall(texto or "")


def numeros_checaveis(texto: str) -> list[str]:
    """Números que a checagem do agente avalia: ela ignora inteiros até 24 (meses, contagens) e anos.
    Contar só estes evita inflar o % de números verificados."""
    saida = []
    for token in numeros_da_resposta(texto):
        leituras = _interpretacoes(token)
        if any(float(v).is_integer() and (v <= 24 or 1990 <= v <= 2100) for v in leituras):
            continue
        saida.append(token)
    return saida


def numero_presente(esperado: float, texto: str) -> bool:
    """Aceita arredondamento (1 casa) e ignora o sinal ("−4,14 p.p." pode virar "4,14 p.p. a menos")."""
    alvo = abs(float(esperado))
    for token in numeros_da_resposta(texto):
        for v in _interpretacoes(token):
            if abs(v - alvo) <= 0.011 or round(v, 1) == round(alvo, 1):
                return True
    return False


def acerto_ferramentas(esperadas: list[str], usadas: list[str]) -> bool:
    """Cada item esperado é um nome ou alternativas separadas por '|'; todos os itens precisam aparecer."""
    return all(any(alt in usadas for alt in grupo.split("|")) for grupo in esperadas)


# ------------------------------------------------------------------------------
# Execução
# ------------------------------------------------------------------------------
def carregar_perguntas(ids: str | None) -> list[dict]:
    perguntas = [json.loads(l) for l in ARQ_PERGUNTAS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if ids:
        escolhidas = set(ids.split(","))
        perguntas = [p for p in perguntas if p["id"] in escolhidas]
    return perguntas


def ler_chave() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"].strip()
    env = RAIZ / ".env"
    if env.exists():
        for linha in env.read_text(encoding="utf-8").splitlines():
            if linha.strip().startswith("ANTHROPIC_API_KEY="):
                return linha.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def estimar_custo(cliente, modelo: str, perguntas: list[dict]) -> dict:
    """Conta os tokens do prompt fixo (sistema + ferramentas) com a API de contagem (gratuita) e
    aplica as premissas de passos/saída. Sem cache: é um teto, não uma média."""
    base = cliente.messages.count_tokens(
        model=modelo, system=SISTEMA_AGENTE, tools=DEFINICOES_FERRAMENTAS,
        messages=[{"role": "user", "content": perguntas[0]["pergunta"]}]).input_tokens
    entrada_por_pergunta = sum(base + i * TOKENS_RESULTADO_POR_PASSO for i in range(PASSOS_ESTIMADOS))
    p = _preco(modelo)
    por_pergunta = (entrada_por_pergunta * p["entrada"] + SAIDA_ESTIMADA_POR_PERGUNTA * p["saida"]) / 1e6
    return {"tokens_prompt_fixo": base, "entrada_por_pergunta": entrada_por_pergunta,
            "saida_por_pergunta": SAIDA_ESTIMADA_POR_PERGUNTA, "custo_por_pergunta": por_pergunta,
            "custo_total": por_pergunta * len(perguntas)}


def avaliar(agente, gravador: ClienteGravador, p: dict) -> dict:
    gravador.respostas.clear()
    inicio = time.perf_counter()
    erro = None
    try:
        r = agente.perguntar(p["pergunta"])
    except Exception as e:  # noqa: BLE001 — registra a falha e segue para a próxima pergunta
        r, erro = {"resposta": None, "numeros_nao_verificados": [], "trilha": [], "passos": 0,
                   "aviso": None}, f"{type(e).__name__}: {e}"
    latencia = time.perf_counter() - inicio
    m = medir_respostas(gravador.respostas, agente.modelo)

    texto = r["resposta"] or ""
    usadas = [t["ferramenta"] for t in r["trilha"]]
    citados = numeros_checaveis(texto)
    nao_verif = r["numeros_nao_verificados"]
    esperados = p.get("numeros_esperados") or []
    encontrados = [e for e in esperados if numero_presente(e, texto)]

    motivos = []
    if erro:
        motivos.append(f"exceção: {erro}")
    if r.get("aviso") and not nao_verif:
        motivos.append(f"aviso: {r['aviso']}")
    if p["tipo"] == "fora_escopo":
        ok_ferr = None
        if not SINAIS_SEM_DADO.search(texto):
            motivos.append("não disse que não tem o dado")
    else:
        ok_ferr = acerto_ferramentas(p["ferramentas_esperadas"], usadas)
        if not ok_ferr:
            motivos.append(f"ferramentas: esperava {p['ferramentas_esperadas']}, usou {usadas or 'nenhuma'}")
        if p["tipo"] == "ambigua" and not texto:
            motivos.append("não respondeu nem pediu esclarecimento")
    faltando = [e for e in esperados if e not in encontrados]
    if faltando:
        motivos.append(f"números esperados ausentes: {faltando}")
    if nao_verif:
        motivos.append(f"números não verificados: {nao_verif}")

    return {
        "id": p["id"], "tipo": p["tipo"], "pergunta": p["pergunta"],
        "ferramentas_esperadas": " ; ".join(p["ferramentas_esperadas"]),
        "ferramentas_usadas": " ; ".join(usadas),
        "acerto_ferramenta": "" if ok_ferr is None else int(ok_ferr),
        "erros_de_ferramenta": sum(1 for t in r["trilha"] if t["erro"]),
        "numeros_citados": len(citados), "numeros_nao_verificados": len(nao_verif),
        "lista_nao_verificados": " ".join(nao_verif),
        "numeros_esperados": len(esperados), "numeros_esperados_encontrados": len(encontrados),
        "fallback": int(m["fallback"]), "modelos": " ".join(sorted(x for x in m["modelos"] if x)),
        "passos": r["passos"], "latencia_s": round(latencia, 2),
        "tokens_entrada": m["entrada"], "tokens_cache_leitura": m["cache_leitura"],
        "tokens_cache_escrita": m["cache_escrita"], "tokens_saida": m["saida"],
        "custo_usd": round(m["custo"], 5),
        "passou": int(not motivos), "motivo_falha": " | ".join(motivos),
        "resposta": texto.replace("\n", " "),
    }


def p95(valores: list[float]) -> float:
    if len(valores) < 2:
        return valores[0] if valores else 0.0
    return statistics.quantiles(valores, n=100, method="inclusive")[94]


def resumir(linhas: list[dict]) -> dict:
    com_ferr = [l for l in linhas if l["acerto_ferramenta"] != ""]
    citados = sum(l["numeros_citados"] for l in linhas)
    nao_verif = sum(l["numeros_nao_verificados"] for l in linhas)
    esp = sum(l["numeros_esperados"] for l in linhas)
    lat = [l["latencia_s"] for l in linhas]
    custos = [l["custo_usd"] for l in linhas]
    fora = [l for l in linhas if l["tipo"] == "fora_escopo"]
    return {
        "perguntas": len(linhas),
        "passaram": sum(l["passou"] for l in linhas),
        "acerto_ferramenta": sum(l["acerto_ferramenta"] for l in com_ferr) / len(com_ferr) if com_ferr else 0,
        "n_acerto_ferramenta": f"{sum(l['acerto_ferramenta'] for l in com_ferr)}/{len(com_ferr)}",
        "pct_verificados": (1 - nao_verif / citados) if citados else 1.0,
        "n_verificados": f"{citados - nao_verif}/{citados}",
        "pct_esperados": sum(l["numeros_esperados_encontrados"] for l in linhas) / esp if esp else 0,
        "n_esperados": f"{sum(l['numeros_esperados_encontrados'] for l in linhas)}/{esp}",
        "recusas_corretas": f"{sum(1 for l in fora if 'não disse' not in l['motivo_falha'])}/{len(fora)}",
        "taxa_fallback": sum(l["fallback"] for l in linhas) / len(linhas),
        "passos_medio": statistics.mean(l["passos"] for l in linhas),
        "latencia_media": statistics.mean(lat), "latencia_p95": p95(lat),
        "custo_medio": statistics.mean(custos), "custo_total": sum(custos),
    }


def escrever_saidas(linhas: list[dict], resumo: dict, modelo: str, meta: dict,
                    arq_csv: Path = ARQ_CSV, arq_md: Path = ARQ_MD) -> None:
    with arq_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    pct = lambda x: f"{x * 100:.0f}%"  # noqa: E731
    falhas = [l for l in linhas if not l["passou"]]
    md = [
        "# Resultados da avaliação do agente", "",
        f"- Modelo: `{modelo}` · {resumo['perguntas']} perguntas · "
        f"relatório gerado em {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
        f"- Dados: SCR até {meta.get('ultimo_mes_scr')}, Agibank até {meta.get('ultimo_trimestre_agibank')} "
        f"(gerados em {meta.get('gerado_em')})",
        f"- Gerado por `python eval/rodar_avaliacao.py`. Detalhe por pergunta em `{arq_csv.name}`.", "",
        "| Métrica | Valor |", "|---|---|",
        f"| Perguntas que passaram em todos os critérios | {resumo['passaram']}/{resumo['perguntas']} |",
        f"| Acerto de ferramenta (todas as esperadas chamadas) | {pct(resumo['acerto_ferramenta'])} ({resumo['n_acerto_ferramenta']}) |",
        f"| Números citados que foram verificados | {pct(resumo['pct_verificados'])} ({resumo['n_verificados']}) |",
        f"| Números esperados presentes na resposta | {pct(resumo['pct_esperados'])} ({resumo['n_esperados']}) |",
        f"| Fora do escopo: disse que não tem o dado | {resumo['recusas_corretas']} |",
        f"| Taxa de fallback | {pct(resumo['taxa_fallback'])} |",
        f"| Passos por pergunta (média) | {resumo['passos_medio']:.1f} |",
        f"| Latência média / p95 | {resumo['latencia_media']:.1f} s / {resumo['latencia_p95']:.1f} s |",
        f"| Custo médio por pergunta | US$ {resumo['custo_medio']:.4f} |",
        f"| Custo total | US$ {resumo['custo_total']:.4f} |", "",
        "## Casos que falharam", "",
    ]
    if not falhas:
        md.append("Nenhum.")
    for l in falhas:
        md.append(f"- **{l['id']}** ({l['tipo']}): {l['motivo_falha']}")
    md += ["", "## Critérios", "",
           "- **Acerto de ferramenta:** todas as ferramentas esperadas foram chamadas (alternativas "
           "equivalentes separadas por `|` em `perguntas.jsonl`). Não vale para perguntas fora do escopo.",
           "- **Números verificados:** dos números da resposta que a checagem do próprio agente avalia "
           "(ela ignora inteiros até 24 e anos), quantos foram encontrados nos resultados das ferramentas.",
           "- **Números esperados:** valores tirados de `data/` que deveriam aparecer na resposta "
           "(aceita arredondamento para 1 casa e ignora o sinal).",
           "- **Fora do escopo:** a resposta precisa dizer que não tem o dado (busca por frases como "
           "\"não há dados\"). É uma heurística simples, revisada à mão.",
           "- **Fallback:** a resposta veio de outro modelo (`usage.iterations` com `fallback_message`).",
           "- **Custo:** tokens de todas as chamadas × preço do modelo (entrada, escrita e leitura de cache, saída)."]
    arq_md.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    for fluxo in (sys.stdout, sys.stderr):
        try:
            fluxo.reconfigure(encoding="utf-8")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modelo", default=os.environ.get("MODELO_IA", MODELO_PADRAO),
                    help=f"modelo a avaliar (padrão: o do site, {MODELO_PADRAO})")
    ap.add_argument("--estimar", action="store_true", help="só mostra o custo estimado e sai")
    ap.add_argument("--sim", action="store_true", help="roda sem pedir confirmação")
    ap.add_argument("--ids", help="roda só estes ids (separados por vírgula)")
    ap.add_argument("--sufixo", default="", help="sufixo dos arquivos de saída (ex.: _haiku)")
    ap.add_argument("--relatorio", action="store_true",
                    help="não chama o modelo: refaz o RESULTADOS.md a partir do CSV existente")
    args = ap.parse_args()
    arq_csv = PASTA / f"resultados{args.sufixo}.csv"
    arq_md = PASTA / f"RESULTADOS{args.sufixo}.md"

    if args.relatorio:
        linhas = list(csv.DictReader(arq_csv.open(encoding="utf-8")))
        inteiros = ["acerto_ferramenta", "erros_de_ferramenta", "numeros_nao_verificados",
                    "numeros_esperados", "numeros_esperados_encontrados", "fallback", "passos", "passou"]
        for l in linhas:
            for c in inteiros:
                l[c] = "" if l[c] == "" else int(l[c])
            l["latencia_s"], l["custo_usd"] = float(l["latencia_s"]), float(l["custo_usd"])
            l["numeros_citados"] = len(numeros_checaveis(l["resposta"]))
        meta = carregar_dados_agente(RAIZ / "data").meta
        escrever_saidas(linhas, resumir(linhas), args.modelo, meta, arq_csv, arq_md)
        print(f"{arq_md.relative_to(RAIZ)} refeito a partir de {arq_csv.name}")
        return

    chave = ler_chave()
    if not chave:
        sys.exit("Defina ANTHROPIC_API_KEY (no ambiente ou no .env).")
    import anthropic
    cliente = anthropic.Anthropic(api_key=chave, max_retries=2, timeout=60)

    dados = carregar_dados_agente(RAIZ / "data")
    for chave_meta, valor in DADOS_REFERENCIA.items():
        if dados.meta.get(chave_meta) != valor:
            print(f"⚠️  data/ mudou ({chave_meta} = {dados.meta.get(chave_meta)}, esperado {valor}): "
                  "os números esperados em perguntas.jsonl podem estar desatualizados.")
    perguntas = carregar_perguntas(args.ids)

    est = estimar_custo(cliente, args.modelo, perguntas)
    print(f"Modelo: {args.modelo} · {len(perguntas)} perguntas")
    print(f"Prompt fixo (sistema + ferramentas + pergunta): {est['tokens_prompt_fixo']} tokens")
    print(f"Estimativa por pergunta (teto, sem cache): ~{est['entrada_por_pergunta']} tokens de entrada, "
          f"~{est['saida_por_pergunta']} de saída → US$ {est['custo_por_pergunta']:.4f}")
    print(f"Custo total estimado: US$ {est['custo_total']:.3f}")
    if args.estimar:
        return
    if not args.sim and input("Rodar a avaliação? [s/N] ").strip().lower() not in ("s", "sim", "y"):
        print("Cancelado.")
        return

    gravador = ClienteGravador(cliente)
    agente = criar_agente(dados, cliente=gravador, modelo=args.modelo)
    linhas = []
    for i, p in enumerate(perguntas, 1):
        l = avaliar(agente, gravador, p)
        linhas.append(l)
        status = "ok " if l["passou"] else "FALHOU"
        print(f"[{i:2}/{len(perguntas)}] {status} {l['id']:<28} {l['latencia_s']:5.1f}s "
              f"US$ {l['custo_usd']:.4f}  {l['motivo_falha']}")

    resumo = resumir(linhas)
    escrever_saidas(linhas, resumo, args.modelo, dados.meta, arq_csv, arq_md)
    print(f"\n{resumo['passaram']}/{resumo['perguntas']} passaram · custo total US$ {resumo['custo_total']:.4f}")
    print(f"Resultados em {arq_csv.relative_to(RAIZ)} e {arq_md.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
