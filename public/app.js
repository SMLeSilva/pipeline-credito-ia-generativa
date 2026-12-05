// Chat com o agente de risco de crédito. JavaScript puro, sem dependências.
(() => {
  "use strict";

  const LIMITE = 500;
  const TEMPO_LIMITE_MS = 120000;
  const INDICADORES_DESTAQUE = ["selic", "juro_real", "inad_pf_sgs", "npl_aposentados",
    "agi_npl_total", "benchmark_mix"];

  const mensagens = document.getElementById("mensagens");
  const formulario = document.getElementById("formulario");
  const campo = document.getElementById("pergunta");
  const botao = document.getElementById("enviar");
  const contador = document.getElementById("contador");
  let ocupado = false;

  // ---------- utilidades ----------
  function el(tag, classe, texto) {
    const n = document.createElement(tag);
    if (classe) n.className = classe;
    if (texto !== undefined) n.textContent = texto;
    return n;
  }

  // Texto do modelo -> parágrafos, com **negrito**. Sempre via textContent (sem innerHTML).
  function paragrafos(texto) {
    const frag = document.createDocumentFragment();
    texto.split(/\n{2,}/).forEach((bloco) => {
      const p = el("p");
      bloco.split(/(\*\*[^*]+\*\*)/g).forEach((parte) => {
        if (/^\*\*[^*]+\*\*$/.test(parte)) p.appendChild(el("strong", null, parte.slice(2, -2)));
        else if (parte) {
          parte.split("\n").forEach((linha, i) => {
            if (i) p.appendChild(document.createElement("br"));
            p.appendChild(document.createTextNode(linha));
          });
        }
      });
      frag.appendChild(p);
    });
    return frag;
  }

  function rolarParaFim() { mensagens.scrollTop = mensagens.scrollHeight; }

  function setOcupado(valor) {
    ocupado = valor;
    botao.disabled = valor;
    document.querySelectorAll(".exemplo").forEach((b) => { b.disabled = valor; });
  }

  // ---------- mensagens ----------
  function adicionarUsuario(texto) {
    document.querySelector(".boas-vindas")?.remove();
    const msg = el("div", "msg usuario");
    msg.appendChild(el("div", "balao", texto));
    mensagens.appendChild(msg);
    rolarParaFim();
  }

  function adicionarCarregando() {
    const msg = el("div", "msg agente");
    const balao = el("div", "balao");
    const linha = el("span", "digitando");
    const pontos = el("span", "pontos");
    pontos.append(el("span"), el("span"), el("span"));
    const status = el("span", null, "Escolhendo as análises…");
    linha.append(pontos, status);
    balao.appendChild(linha);
    msg.appendChild(balao);
    mensagens.appendChild(msg);
    rolarParaFim();
    // O agente roda várias análises em sequência; o texto muda para mostrar progresso.
    const etapas = ["Consultando os dados do BCB…", "Rodando as análises…", "Checando os números…", "Escrevendo a resposta…"];
    let i = 0;
    const timer = setInterval(() => { status.textContent = etapas[Math.min(i++, etapas.length - 1)]; }, 3500);
    return { msg, parar: () => clearInterval(timer) };
  }

  function adicionarResposta(dados) {
    const msg = el("div", "msg agente");
    const balao = el("div", "balao");
    if (dados.resposta) balao.appendChild(paragrafos(dados.resposta));
    else balao.appendChild(el("p", null, dados.aviso || "O agente não conseguiu responder."));
    msg.appendChild(balao);

    const suspeitos = dados.numeros_nao_verificados || [];
    if (suspeitos.length) {
      const aviso = el("div", "aviso-numeros");
      aviso.append(el("strong", null, "⚠ Números não verificados: "));
      suspeitos.forEach((n, i) => {
        if (i) aviso.append(", ");
        aviso.append(el("code", null, String(n)));
      });
      aviso.append(el("span", null, ". Eles não saíram de nenhuma análise; confira antes de usar."));
      msg.appendChild(aviso);
    }

    const usadas = dados.ferramentas_usadas || [];
    const detalhes = el("details", "detalhes");
    const resumo = [`${usadas.length} análise(s)`, `${dados.passos} passo(s)`];
    if (dados.segundos !== undefined) resumo.push(`${String(dados.segundos).replace(".", ",")} s`);
    detalhes.appendChild(el("summary", null, `Como chegou à resposta: ${resumo.join(" · ")}`));
    const lista = el("ul");
    usadas.forEach((u) => {
      const li = el("li");
      li.append(el("code", null, u.ferramenta), ` ${JSON.stringify(u.argumentos || {})}`);
      if (u.erro) li.append(" (erro, o agente corrigiu)");
      lista.appendChild(li);
    });
    if (dados.dados_de) {
      const d = dados.dados_de;
      lista.appendChild(el("li", null, `Dados: macro até ${mesAno(d.ultimo_mes_macro)}, SCR até ${mesAno(d.ultimo_mes_scr)}, Agibank até ${d.ultimo_trimestre_agibank || "n/d"}.`));
    }
    detalhes.appendChild(lista);
    msg.appendChild(detalhes);
    mensagens.appendChild(msg);
    rolarParaFim();
  }

  function adicionarErro(texto) {
    const msg = el("div", "msg agente erro");
    msg.appendChild(el("div", "balao", texto));
    mensagens.appendChild(msg);
    rolarParaFim();
  }

  function mesAno(iso) {
    if (!iso) return "n/d";
    const [a, m] = iso.split("-");
    return `${m}/${a}`;
  }

  // ---------- chamadas à API ----------
  async function perguntar(texto) {
    texto = texto.trim();
    if (!texto || ocupado) return;
    if (texto.length > LIMITE) { adicionarErro(`A pergunta tem mais de ${LIMITE} caracteres.`); return; }

    adicionarUsuario(texto);
    campo.value = "";
    atualizarCampo();
    setOcupado(true);
    const carregando = adicionarCarregando();
    const controle = new AbortController();
    const timeout = setTimeout(() => controle.abort(), TEMPO_LIMITE_MS);

    try {
      const r = await fetch("/api/agente", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pergunta: texto }),
        signal: controle.signal,
      });
      const corpo = await r.json().catch(() => ({}));
      carregando.parar();
      carregando.msg.remove();
      if (!r.ok) {
        adicionarErro(mensagemDeErro(r.status, corpo.detail));
        return;
      }
      adicionarResposta(corpo);
    } catch (erro) {
      carregando.parar();
      carregando.msg.remove();
      adicionarErro(erro.name === "AbortError"
        ? "A resposta demorou demais. Tente uma pergunta mais direta."
        : "Não foi possível falar com o servidor. Verifique sua conexão e tente de novo.");
    } finally {
      clearTimeout(timeout);
      setOcupado(false);
      campo.focus();
    }
  }

  function mensagemDeErro(status, detalhe) {
    const texto = typeof detalhe === "string" ? detalhe : "";
    if (status === 429) return `Calma aí: ${texto || "muitas perguntas em pouco tempo"}.`;
    if (status === 422) return "Pergunta inválida: escreva entre 3 e 500 caracteres.";
    if (status === 503) return `O agente está indisponível no momento (${texto || "serviço fora do ar"}).`;
    if (status === 502) return "O modelo de IA não respondeu. Tente de novo em alguns segundos.";
    // 404/405: a página está num servidor só de arquivos (ex.: Go Live), sem a API FastAPI atrás.
    if (status === 404 || status === 405) {
      return "A API não está disponível neste endereço. Rode `uvicorn api.index:app` e abra http://127.0.0.1:8000.";
    }
    return `Erro inesperado (${status}). Tente de novo.`;
  }

  async function carregarIndicadores() {
    const lista = document.getElementById("indicadores");
    try {
      const r = await fetch("/api/indicadores");
      if (!r.ok) throw new Error(r.status);
      const { indicadores, meta } = await r.json();
      const porChave = Object.fromEntries(indicadores.map((i) => [i.chave, i]));
      const escolhidos = INDICADORES_DESTAQUE.map((k) => porChave[k]).filter(Boolean);
      lista.replaceChildren(...escolhidos.map((i) => {
        const li = el("li");
        const rotulo = el("span", "rotulo", i.descricao);
        rotulo.appendChild(el("span", "ref", i.referencia));
        li.append(rotulo, el("span", "valor", i.valor));
        return li;
      }));
      if (meta?.gerado_em) {
        const data = new Date(meta.gerado_em);
        document.getElementById("atualizacao").textContent =
          `Dados atualizados automaticamente em ${data.toLocaleDateString("pt-BR")}.`;
      }
    } catch {
      lista.replaceChildren(el("li", "rotulo", "Indicadores indisponíveis no momento."));
    }
  }

  // ---------- eventos ----------
  function atualizarCampo() {
    campo.style.height = "auto";
    campo.style.height = `${Math.min(campo.scrollHeight, 160)}px`;
    contador.textContent = `${campo.value.length}/${LIMITE}`;
    contador.classList.toggle("limite", campo.value.length >= LIMITE);
  }

  formulario.addEventListener("submit", (e) => { e.preventDefault(); perguntar(campo.value); });
  campo.addEventListener("input", atualizarCampo);
  campo.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); perguntar(campo.value); }
  });
  document.getElementById("exemplos")?.addEventListener("click", (e) => {
    const b = e.target.closest(".exemplo");
    if (b) perguntar(b.textContent);
  });

  carregarIndicadores();
})();
