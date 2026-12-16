// Versão do chatbot que roda só no navegador, para o GitHub Pages.
// Carrega o Pyodide (Python compilado para WebAssembly), roda o mesmo
// pacote chatbot_rag do servidor e responde às chamadas /ask e /health
// que a tela de chat já faz. Nenhuma pergunta sai do seu navegador.
(() => {
  const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";

  const banner = document.createElement("div");
  banner.id = "demo-banner";
  banner.style.cssText =
    "padding:10px 24px;font:14px system-ui,sans-serif;background:#ede9fe;color:#3b0764;text-align:center";
  banner.textContent = "Carregando o Python no navegador (só na primeira visita demora alguns segundos)…";
  document.addEventListener("DOMContentLoaded", () => document.body.prepend(banner));

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = () => reject(new Error("não consegui baixar " + src));
      document.head.appendChild(s);
    });
  }

  const ready = (async () => {
    await loadScript(PYODIDE + "pyodide.js");
    const pyodide = await loadPyodide({ indexURL: PYODIDE });
    await pyodide.loadPackage("sqlite3");
    const bundle = await fetch("chatbot_rag.zip").then((r) => {
      if (!r.ok) throw new Error("pacote do chatbot não encontrado");
      return r.arrayBuffer();
    });
    pyodide.unpackArchive(bundle, "zip", { extractDir: "/home/pyodide/app" });
    const boot = await fetch("boot.py").then((r) => r.text());
    pyodide.runPython(boot);
    const health = JSON.parse(pyodide.globals.get("health")());
    banner.textContent =
      "Versão de demonstração: o chatbot roda inteiro no seu navegador, com " +
      health.documents + " documentos e " + health.chunks + " trechos. Código no GitHub.";
    return pyodide;
  })();

  ready.catch((err) => {
    banner.style.background = "#fee2e2";
    banner.textContent = "Não consegui iniciar a demonstração: " + err.message;
  });

  const json = (body, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

  const realFetch = window.fetch.bind(window);
  window.fetch = async (url, options = {}) => {
    const path = typeof url === "string" ? url : url.url;
    if (path !== "/ask" && path !== "/health") return realFetch(url, options);
    try {
      const pyodide = await ready;
      if (path === "/health") return json(JSON.parse(pyodide.globals.get("health")()));
      const { question, top_k } = JSON.parse(options.body || "{}");
      if (!question || question.trim().length < 2) return json({ detail: "A pergunta está vazia" }, 422);
      return json(JSON.parse(pyodide.globals.get("ask")(question, top_k ?? null)));
    } catch (err) {
      return json({ detail: err.message }, 500);
    }
  };
})();
