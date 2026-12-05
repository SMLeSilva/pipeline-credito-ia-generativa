"""Divide o notebook do Kaggle em módulos Python, um por bloco.

Regras (o notebook é a única fonte da verdade):
  • Uma célula de código cujo comentário inicial contém "# BLOCO N — ..." abre o bloco N.
    As células de código seguintes entram no mesmo bloco até o próximo cabeçalho.
  • Células de markdown e saídas são ignoradas.
  • Células cuja primeira linha contém "não exportar" (ex.: "# TESTES — não exportar")
    ficam fora dos .py.
  • Comandos de notebook (!pip, %magic, %%magic) são removidos.
  • O código de cada célula é copiado sem nenhuma outra alteração.
  • Cada arquivo começa com o aviso de arquivo gerado, e todos são compilados no fim:
    se algum tiver erro de sintaxe, o script falha (e o workflow não faz commit).

Uso:
  python scripts/dividir_notebook.py                     # acha o único .ipynb da raiz
  python scripts/dividir_notebook.py caminho.ipynb --saida src
  python scripts/dividir_notebook.py --verificar         # só confere se src/ está em dia
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

AVISO = "# ARQUIVO GERADO A PARTIR DO NOTEBOOK — NÃO EDITE AQUI"

# Nome de cada arquivo (bloco N -> src/blocoN_<nome>.py). Blocos novos usam o título.
NOMES = {1: "macro", 2: "carteira", 3: "benchmark", 4: "briefing_llm", 5: "agente"}

CABECALHO = re.compile(r"^#\s*BLOCO\s+(\d+)\s*[—–-]\s*(.*?)\s*$", re.IGNORECASE)
COMANDO_NOTEBOOK = re.compile(r"^\s*[!%]")


def _sem_acento(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c)).lower()


def _slug(texto: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _sem_acento(texto)).strip("_")[:30] or "bloco"


def _fonte(celula: dict) -> str:
    fonte = celula.get("source", "")
    return "".join(fonte) if isinstance(fonte, list) else fonte


def achar_cabecalho(codigo: str) -> tuple[int, str] | None:
    """Procura "# BLOCO N — título" no bloco de comentários do início da célula."""
    for linha in codigo.splitlines():
        texto = linha.strip()
        if not texto:
            continue
        if not texto.startswith("#"):
            return None  # acabou o comentário inicial sem cabeçalho
        achado = CABECALHO.match(texto)
        if achado:
            return int(achado[1]), achado[2]
    return None


def nao_exportar(codigo: str) -> bool:
    primeira = next((l for l in codigo.splitlines() if l.strip()), "")
    return "nao exportar" in _sem_acento(primeira)


def limpar_comandos(codigo: str) -> str:
    """Remove linhas !comando e %magic. Uma célula %%magic inteira não é Python: sai toda."""
    if codigo.lstrip().startswith("%%"):
        return ""
    return "\n".join(l for l in codigo.splitlines() if not COMANDO_NOTEBOOK.match(l))


def dividir(caminho_nb: Path) -> dict[str, str]:
    """Devolve {nome_do_arquivo: conteúdo} para cada bloco do notebook."""
    nb = json.loads(caminho_nb.read_text(encoding="utf-8"))
    blocos: dict[int, dict] = {}
    atual: int | None = None

    for i, celula in enumerate(nb.get("cells", [])):
        if celula.get("cell_type") != "code":
            continue
        codigo = _fonte(celula)
        if not codigo.strip() or nao_exportar(codigo):
            continue
        cabecalho = achar_cabecalho(codigo)
        if cabecalho:
            atual, titulo = cabecalho
            if atual in blocos:
                raise ValueError(f"BLOCO {atual} aparece duas vezes (célula {i}).")
            blocos[atual] = {"titulo": titulo, "celulas": [], "trechos": []}
        if atual is None:
            print(f"aviso: célula {i} vem antes do primeiro '# BLOCO' e foi ignorada.")
            continue
        codigo = limpar_comandos(codigo).strip("\n")
        if codigo.strip():
            blocos[atual]["celulas"].append(i)
            blocos[atual]["trechos"].append(codigo)

    if not blocos:
        raise ValueError("nenhum cabeçalho '# BLOCO N — ...' encontrado no notebook.")

    arquivos = {}
    for n in sorted(blocos):
        b = blocos[n]
        nome = f"bloco{n}_{NOMES.get(n) or _slug(b['titulo'])}.py"
        # Sem número de célula no cabeçalho: inserir uma célula no notebook não deve
        # reescrever todos os arquivos (commits só quando o código muda).
        topo = (f"{AVISO}\n"
                f"# Fonte: {caminho_nb.name}, BLOCO {n}. Edite o notebook no Kaggle; "
                f"este arquivo é regenerado pelo GitHub Actions.\n\n")
        arquivos[nome] = topo + "\n\n\n".join(b["trechos"]) + "\n"
    arquivos["__init__.py"] = f"{AVISO}\n"
    return arquivos


def validar(arquivos: dict[str, str]) -> None:
    for nome, conteudo in arquivos.items():
        compile(conteudo, nome, "exec")  # SyntaxError interrompe o script


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("notebook", nargs="?", help="arquivo .ipynb (padrão: o único da raiz)")
    parser.add_argument("--saida", default="src", help="pasta de saída (padrão: src)")
    parser.add_argument("--verificar", action="store_true",
                        help="não escreve nada; sai com código 1 se src/ estiver desatualizado")
    args = parser.parse_args()

    if args.notebook:
        caminho_nb = Path(args.notebook)
    else:
        candidatos = sorted(Path(".").glob("*.ipynb"))
        if len(candidatos) != 1:
            parser.error(f"informe o notebook: encontrei {len(candidatos)} .ipynb na raiz.")
        caminho_nb = candidatos[0]

    arquivos = dividir(caminho_nb)
    validar(arquivos)

    saida = Path(args.saida)
    # Arquivos gerados antes que não existem mais (bloco removido do notebook)
    antigos = {p.name for p in saida.glob("*.py")
               if p.read_text(encoding="utf-8").startswith(AVISO)} if saida.exists() else set()
    sobrando = antigos - set(arquivos)
    mudou = [n for n, c in arquivos.items()
             if not (saida / n).exists() or (saida / n).read_text(encoding="utf-8") != c]

    if args.verificar:
        if mudou or sobrando:
            print(f"src/ desatualizado: {sorted(mudou + list(sobrando))}")
            return 1
        print("src/ em dia com o notebook.")
        return 0

    saida.mkdir(parents=True, exist_ok=True)
    for nome in mudou:
        (saida / nome).write_text(arquivos[nome], encoding="utf-8", newline="\n")
    for nome in sobrando:
        (saida / nome).unlink()
    print(f"{caminho_nb.name} -> {saida}/: {len(arquivos) - 1} blocos; "
          f"{len(mudou)} arquivo(s) atualizado(s), {len(sobrando)} removido(s).")
    for nome in sorted(arquivos):
        print(f"  {nome}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
