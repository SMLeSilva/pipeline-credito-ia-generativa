"""API do agente de crédito (FastAPI, publicada na Vercel).

  GET  /api/saude        status, datas dos dados e limites (não chama o LLM)
  GET  /api/indicadores  indicadores-chave já calculados (não chama o LLM)
  POST /api/agente       {"pergunta": "..."} -> resposta do agente + números não verificados

Decisões:
  • Os dados vêm de data/ (pré-calculados no Kaggle). A API nunca baixa nada do BCB/SCR:
    isso não caberia no tempo de uma chamada nem no pacote da Vercel.
  • Os dados são carregados UMA vez, quando a instância sobe (lifespan), não a cada pergunta.
  • O código do agente é importado de src/bloco5_agente.py, gerado do notebook. A API não
    tem lógica de análise própria.
  • Custo: limite de tamanho da pergunta, de passos do agente e rate limit por IP + teto diário.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.bloco5_agente import (MAX_CARACTERES_PERGUNTA, MAX_PASSOS_AGENTE,
                               carregar_dados_agente, criar_agente)

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = Path(os.environ.get("PASTA_DADOS", RAIZ / "data"))

# Limites de custo (ajustáveis por variável de ambiente na Vercel)
MAX_PASSOS = min(int(os.environ.get("MAX_PASSOS_AGENTE", MAX_PASSOS_AGENTE)), MAX_PASSOS_AGENTE)
LIMITE_POR_MINUTO = int(os.environ.get("LIMITE_POR_MINUTO", 5))   # por IP
LIMITE_POR_DIA_IP = int(os.environ.get("LIMITE_POR_DIA_IP", 30))  # por IP
LIMITE_DIARIO_GLOBAL = int(os.environ.get("LIMITE_DIARIO_GLOBAL", 300))  # todas as pessoas

log = logging.getLogger("api")
estado: dict = {}


# ------------------------------------------------------------------------------
# Rate limit simples, em memória
# ------------------------------------------------------------------------------
class LimitadorDeTaxa:
    """Janela deslizante por IP + teto diário global.

    Limitação conhecida: cada instância serverless tem a própria memória, então o limite
    vale por instância. Para um limite exato entre instâncias, o próximo passo seria um
    armazenamento compartilhado (ex.: Redis). Para um projeto de portfólio, isto já
    impede que um único visitante gere um custo alto.
    """

    def __init__(self, por_minuto: int, por_dia_ip: int, diario_global: int):
        self.por_minuto, self.por_dia_ip, self.diario_global = por_minuto, por_dia_ip, diario_global
        self._chamadas: dict[str, deque] = defaultdict(deque)
        self._global: deque = deque()
        self._trava = threading.Lock()

    def verificar(self, ip: str) -> str | None:
        """Registra a chamada e devolve None, ou devolve o motivo do bloqueio."""
        agora = time.time()
        with self._trava:
            fila = self._chamadas[ip]
            while fila and agora - fila[0] > 86400:
                fila.popleft()
            while self._global and agora - self._global[0] > 86400:
                self._global.popleft()
            if len(self._global) >= self.diario_global:
                return "limite diário do site atingido; tente amanhã"
            if len(fila) >= self.por_dia_ip:
                return "limite diário de perguntas atingido para este endereço"
            if sum(1 for t in fila if agora - t <= 60) >= self.por_minuto:
                return "muitas perguntas em sequência; aguarde um minuto"
            fila.append(agora)
            self._global.append(agora)
            return None


limitador = LimitadorDeTaxa(LIMITE_POR_MINUTO, LIMITE_POR_DIA_IP, LIMITE_DIARIO_GLOBAL)


def ip_do_cliente(request: Request) -> str:
    encaminhado = request.headers.get("x-forwarded-for", "")
    if encaminhado:
        return encaminhado.split(",")[0].strip()
    return request.client.host if request.client else "desconhecido"


# ------------------------------------------------------------------------------
# Inicialização: carrega os dados uma vez
# ------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        estado["dados"] = carregar_dados_agente(PASTA_DADOS)
    except Exception as erro:  # a API sobe mesmo assim e explica o problema em /api/saude
        estado["erro_dados"] = f"{type(erro).__name__}: {erro}"
        log.error("falha ao carregar dados: %s", estado["erro_dados"])
    if "dados" in estado and os.environ.get("ANTHROPIC_API_KEY"):
        estado["agente"] = criar_agente(estado["dados"], max_passos=MAX_PASSOS)
    yield
    estado.clear()


app = FastAPI(title="Agente de risco de crédito", version="1.0", lifespan=lifespan,
              docs_url="/api/docs", openapi_url="/api/openapi.json")


class Pergunta(BaseModel):
    pergunta: str = Field(min_length=3, max_length=MAX_CARACTERES_PERGUNTA)


@app.get("/api/saude")
def saude():
    dados = estado.get("dados")
    return {
        "dados_carregados": dados is not None,
        "erro_dados": estado.get("erro_dados"),
        "agente_disponivel": "agente" in estado,
        "modelo": getattr(estado.get("agente"), "modelo", None),
        "meta": dados.meta if dados else None,
        "limites": {"caracteres_pergunta": MAX_CARACTERES_PERGUNTA, "passos_agente": MAX_PASSOS,
                    "perguntas_por_minuto": LIMITE_POR_MINUTO, "perguntas_por_dia": LIMITE_POR_DIA_IP},
    }


@app.get("/api/indicadores")
def indicadores():
    dados = estado.get("dados")
    if dados is None:
        raise HTTPException(503, "dados indisponíveis no servidor")
    return {"meta": dados.meta,
            "indicadores": [{"chave": k, "descricao": f["descricao"], "valor": f["valor_formatado"],
                             "referencia": f["referencia"], "fonte": f["fonte"]}
                            for k, f in dados.fatos.items()]}


@app.post("/api/agente")
def perguntar(corpo: Pergunta, request: Request):
    # `def` (não async): o SDK é síncrono e o FastAPI roda a função numa thread separada.
    agente = estado.get("agente")
    if agente is None:
        motivo = ("dados indisponíveis no servidor" if "dados" not in estado
                  else "chave da API do modelo não configurada no servidor")
        raise HTTPException(503, motivo)

    bloqueio = limitador.verificar(ip_do_cliente(request))
    if bloqueio:
        return JSONResponse({"detail": bloqueio}, status_code=429, headers={"Retry-After": "60"})

    inicio = time.time()
    try:
        r = agente.perguntar(corpo.pergunta)
    except ValueError as erro:  # pergunta inválida
        raise HTTPException(422, str(erro)) from erro
    except Exception as erro:  # API do modelo fora do ar, limite da conta etc.
        log.exception("falha no agente")
        raise HTTPException(502, f"falha ao consultar o modelo ({type(erro).__name__})") from erro

    return {
        "resposta": r["resposta"],
        "aviso": r["aviso"],
        "numeros_nao_verificados": r["numeros_nao_verificados"],
        "ferramentas_usadas": [{"ferramenta": t["ferramenta"], "argumentos": t["argumentos"],
                                "erro": t["erro"]} for t in r["trilha"]],
        "passos": r["passos"],
        "uso_tokens": r["uso"],
        "segundos": round(time.time() - inicio, 1),
        "dados_de": dados_meta_curto(),
    }


def dados_meta_curto() -> dict:
    meta = estado["dados"].meta
    return {k: meta.get(k) for k in ("ultimo_mes_macro", "ultimo_mes_scr",
                                     "ultimo_trimestre_agibank", "gerado_em")}


# Desenvolvimento local (uvicorn): serve o front-end de public/. Na Vercel, public/ é
# servido pela CDN e não deve ser montado no app.
if not os.environ.get("VERCEL"):
    from fastapi.staticfiles import StaticFiles

    if (RAIZ / "public").exists():
        app.mount("/", StaticFiles(directory=RAIZ / "public", html=True), name="public")
