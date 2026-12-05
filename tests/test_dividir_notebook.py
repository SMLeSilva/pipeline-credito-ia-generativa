"""Testes do script que divide o notebook em src/blocoN_*.py."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))
from dividir_notebook import AVISO, dividir  # noqa: E402


def _nb(tmp_path: Path, celulas: list[tuple[str, str]]) -> Path:
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {},
          "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                     **({"outputs": [{"output_type": "stream", "text": ["saída"]}],
                         "execution_count": 1} if t == "code" else {})}
                    for t, s in celulas]}
    caminho = tmp_path / "nb.ipynb"
    caminho.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    return caminho


BLOCO1 = "# =====\n# BLOCO 1 — MACRO: juros\n# =====\n!pip install x\nimport math\n%matplotlib inline\nA = math.pi\n"
CONTINUA = "def f():\n    return A  # continua no bloco 1\n"
TESTES = "# TESTES — não exportar\nassert f() > 3\n"
EXPORTA = "# EXPORTAÇÃO — não exportar\nsalvar()\n"
BLOCO2 = "# BLOCO 2 — CARTEIRA\nB = 2\n"
MAGICA = "%%capture\nprint('não é Python')\n"


def test_divide_por_cabecalho_e_ignora_o_resto(tmp_path):
    arquivos = dividir(_nb(tmp_path, [
        ("code", "!pip install antes_do_bloco\n"),
        ("markdown", "# BLOCO 9 — markdown não conta\n"),
        ("code", BLOCO1), ("code", CONTINUA), ("code", TESTES), ("code", EXPORTA),
        ("code", BLOCO2), ("code", MAGICA),
    ]))
    assert set(arquivos) == {"bloco1_macro.py", "bloco2_carteira.py", "__init__.py"}
    b1, b2 = arquivos["bloco1_macro.py"], arquivos["bloco2_carteira.py"]
    assert b1.startswith(AVISO) and b2.startswith(AVISO)
    assert "!pip" not in b1 and "%matplotlib" not in b1 and "antes_do_bloco" not in b1
    assert "def f():" in b1 and "TESTES" not in b1 and "salvar()" not in b1
    assert "não é Python" not in b2 and "saída" not in b1


def test_codigo_identico_ao_da_celula(tmp_path):
    arquivos = dividir(_nb(tmp_path, [("code", BLOCO2)]))
    corpo = arquivos["bloco2_carteira.py"].split("\n\n", 1)[1]
    assert corpo == BLOCO2


def test_bloco_novo_usa_o_titulo(tmp_path):
    arquivos = dividir(_nb(tmp_path, [("code", "# BLOCO 7 — Score de Cobrança\nX = 1\n")]))
    assert "bloco7_score_de_cobranca.py" in arquivos


def test_bloco_repetido_falha(tmp_path):
    with pytest.raises(ValueError, match="duas vezes"):
        dividir(_nb(tmp_path, [("code", BLOCO2), ("code", BLOCO2)]))


def test_sem_cabecalho_falha(tmp_path):
    with pytest.raises(ValueError, match="nenhum cabeçalho"):
        dividir(_nb(tmp_path, [("code", "x = 1\n")]))


def _rodar(*args, cwd):
    return subprocess.run([sys.executable, str(RAIZ / "scripts" / "dividir_notebook.py"), *args],
                          cwd=cwd, capture_output=True, text=True, encoding="utf-8")


def test_cli_escreve_verifica_e_remove_bloco_antigo(tmp_path):
    nb = _nb(tmp_path, [("code", BLOCO1), ("code", BLOCO2)])
    assert _rodar(str(nb), "--saida", "src", cwd=tmp_path).returncode == 0
    assert _rodar(str(nb), "--saida", "src", "--verificar", cwd=tmp_path).returncode == 0

    _nb(tmp_path, [("code", BLOCO1)])  # bloco 2 saiu do notebook
    assert _rodar(str(nb), "--saida", "src", "--verificar", cwd=tmp_path).returncode == 1
    assert _rodar(str(nb), "--saida", "src", cwd=tmp_path).returncode == 0
    assert not (tmp_path / "src" / "bloco2_carteira.py").exists()


def test_erro_de_sintaxe_nao_gera_arquivos(tmp_path):
    nb = _nb(tmp_path, [("code", "# BLOCO 1 — x\ndef quebrado(:\n")])
    r = _rodar(str(nb), "--saida", "src", cwd=tmp_path)
    assert r.returncode != 0 and not (tmp_path / "src").exists()


def test_src_do_repositorio_importa_sem_executar(capsys):
    """Importar os módulos gerados não pode baixar dados nem imprimir nada."""
    import importlib
    sys.path.insert(0, str(RAIZ))
    for modulo in ["src.bloco5_agente"]:
        importlib.import_module(modulo)
    assert capsys.readouterr().out == ""
