"""Testes da API e do loop do agente com um cliente falso (sem chamar o Claude, sem custo)."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
os.environ["ANTHROPIC_API_KEY"] = "chave-de-teste"   # a API só cria o agente se houver chave
os.environ["LIMITE_POR_MINUTO"] = "3"

from fastapi.testclient import TestClient  # noqa: E402

import api.index as api  # noqa: E402
from src.bloco5_agente import MAX_PASSOS_AGENTE  # noqa: E402


def _uso():
    return NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=50)


def _pede_ferramenta(nome, argumentos, id_="t1"):
    return NS(stop_reason="tool_use", usage=_uso(),
              content=[NS(type="thinking", thinking=""),
                       NS(type="tool_use", id=id_, name=nome, input=argumentos)])


def _responde(texto):
    return NS(stop_reason="end_turn", usage=_uso(), content=[NS(type="text", text=texto)])


class ClienteFalso:
    """Imita client.beta.messages.create e client.messages.create com respostas roteirizadas."""

    def __init__(self, roteiro):
        self.roteiro, self.chamadas = list(roteiro), []
        self.messages = NS(create=self._create)
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.chamadas.append(kwargs)
        return self.roteiro.pop(0)


@pytest.fixture()
def cliente_http():
    api.limitador._chamadas.clear()
    api.limitador._global.clear()
    with TestClient(api.app) as c:
        yield c


def _usar_roteiro(roteiro):
    falso = ClienteFalso(roteiro)
    api.estado["agente"].cliente = falso
    return falso


def test_saude_e_indicadores(cliente_http):
    saude = cliente_http.get("/api/saude").json()
    assert saude["dados_carregados"] and saude["agente_disponivel"]
    assert saude["meta"]["ultimo_trimestre_agibank"]
    ind = cliente_http.get("/api/indicadores").json()["indicadores"]
    assert any(i["chave"] == "selic" for i in ind)


def test_agente_usa_ferramenta_e_marca_numero_inventado(cliente_http):
    selic = api.estado["dados"].fatos["selic"]["valor_formatado"]
    falso = _usar_roteiro([
        _pede_ferramenta("consultar_indicadores", {"chaves": ["selic"]}),
        _responde(f"A Selic está em {selic}, e a inadimplência vai cair 37,9% em 2027."),
    ])
    r = cliente_http.post("/api/agente", json={"pergunta": "Como está a Selic?"})
    assert r.status_code == 200, r.text
    corpo = r.json()
    assert corpo["numeros_nao_verificados"] == ["37,9"]
    assert corpo["ferramentas_usadas"][0]["ferramenta"] == "consultar_indicadores"
    assert corpo["passos"] == 2 and corpo["uso_tokens"]["input_tokens"] == 200
    # o resultado da ferramenta voltou para o modelo numa mensagem de usuário
    resultado = falso.chamadas[1]["messages"][-1]["content"][0]
    assert resultado["type"] == "tool_result" and selic.split("%")[0] in resultado["content"]
    # fallback no servidor e cache de prompt ligados
    assert falso.chamadas[0]["fallbacks"] == "default"
    assert falso.chamadas[0]["cache_control"] == {"type": "ephemeral"}


def test_erro_de_ferramenta_volta_para_o_modelo(cliente_http):
    falso = _usar_roteiro([
        _pede_ferramenta("segmentos_risco", {"ocupacao": "Astronauta"}),
        _responde("Não há dados para essa ocupação."),
    ])
    corpo = cliente_http.post("/api/agente", json={"pergunta": "E os astronautas?"}).json()
    assert corpo["ferramentas_usadas"][0]["erro"] is True
    assert falso.chamadas[1]["messages"][-1]["content"][0]["is_error"] is True


def test_ultimo_passo_obriga_resposta(cliente_http):
    roteiro = [_pede_ferramenta("listar_dimensoes", {}, id_=f"t{i}")
               for i in range(MAX_PASSOS_AGENTE - 1)] + [_responde("Resposta final.")]
    falso = _usar_roteiro(roteiro)
    corpo = cliente_http.post("/api/agente", json={"pergunta": "Pergunta longa"}).json()
    assert corpo["resposta"] == "Resposta final." and corpo["passos"] == MAX_PASSOS_AGENTE
    assert "tool_choice" not in falso.chamadas[0]
    assert falso.chamadas[-1]["tool_choice"] == {"type": "none"}


def test_recusa_vira_aviso(cliente_http):
    _usar_roteiro([NS(stop_reason="refusal", usage=_uso(), content=[])])
    corpo = cliente_http.post("/api/agente", json={"pergunta": "Pergunta qualquer"}).json()
    assert corpo["resposta"] is None and "recusou" in corpo["aviso"]


def test_pergunta_grande_ou_vazia_e_rejeitada(cliente_http):
    assert cliente_http.post("/api/agente", json={"pergunta": "x" * 501}).status_code == 422
    assert cliente_http.post("/api/agente", json={"pergunta": ""}).status_code == 422
    assert cliente_http.post("/api/agente", json={}).status_code == 422


def test_rate_limit(cliente_http):
    _usar_roteiro([_responde("ok")] * 5)
    codigos = [cliente_http.post("/api/agente", json={"pergunta": "Pergunta curta"}).status_code
               for _ in range(4)]
    assert codigos == [200, 200, 200, 429]


def test_falha_do_modelo_vira_502(cliente_http):
    falso = _usar_roteiro([])  # roteiro vazio: a chamada levanta IndexError
    r = cliente_http.post("/api/agente", json={"pergunta": "Pergunta curta"})
    assert r.status_code == 502 and falso.chamadas


def test_sem_chave_responde_503(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with TestClient(api.app) as c:
        r = c.post("/api/agente", json={"pergunta": "Pergunta curta"})
        assert r.status_code == 503 and "chave" in r.json()["detail"]
        assert c.get("/api/saude").json()["dados_carregados"] is True
