// static/app.js
(() => {
  const $ = (id) => document.getElementById(id);

  function buildQuery(params) {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && String(v).trim() !== "") {
        qs.set(k, String(v).trim());
      }
    }
    return qs.toString();
  }

  function generate() {
    const seed = $("seed")?.value ?? "";
    const quality = $("quality")?.value ?? "standard";
    const stack = $("stack")?.value ?? "random";

    // /generate already exists in your Flask app :contentReference[oaicite:1]{index=1}
    const query = buildQuery({ seed, quality, stack });
    window.location.href = `/generate?${query}`;
  }

  function quickSeed(text) {
    const el = $("seed");
    if (!el) return;
    el.value = text;
    el.focus();
  }

  window.addEventListener("DOMContentLoaded", () => {
    $("generateBtn")?.addEventListener("click", (e) => {
      e.preventDefault();
      generate();
    });

    $("seed")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        generate();
      }
    });

    // Optional: little “seed chips”
    document.querySelectorAll("[data-seed]").forEach((btn) => {
      btn.addEventListener("click", () => quickSeed(btn.getAttribute("data-seed")));
    });
  });
})();
