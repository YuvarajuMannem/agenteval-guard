async function loadHealth() {
  const res = await fetch("/api/health");
  const data = await res.json();
  document.getElementById("healthBadge").textContent =
    `Groq: ${data.groq_configured ? "Connected" : "Demo Mode"} | Indexed Docs: ${data.indexed_docs}`;
}

document.querySelectorAll(".preset").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("queryInput").value = btn.textContent;
  });
});

document.getElementById("askBtn").addEventListener("click", async () => {
  const query = document.getElementById("queryInput").value.trim();
  if (!query) return;
  const res = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  const data = await res.json();

  document.getElementById("metaBadge").textContent =
    `${data.mode} • Faithfulness: ${data.faithfulness.faithfulness_score} • ${data.latency_ms} ms`;

  document.getElementById("tracePills").innerHTML = (data.trace || [])
    .map((step) => `<span class="text-[11px] px-2.5 py-0.5 rounded-full bg-slate-800 border border-slate-700 text-emerald-300 font-mono">${step}</span>`)
    .join("");

  const answerBox = document.getElementById("answerBox");
  answerBox.textContent = data.answer;
  answerBox.className = data.blocked
    ? "p-4 rounded-xl bg-rose-950/40 border border-rose-800 text-sm text-rose-200 min-h-[120px]"
    : "p-4 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-200 min-h-[120px]";

  document.getElementById("citationsBox").innerHTML = (data.retrieved_docs || [])
    .map(
      (d) => `
      <div class="p-3 rounded-xl bg-slate-950 border border-slate-800">
        <div class="text-indigo-300 font-semibold">[${d.id}] ${d.title} (score: ${d.score})</div>
        <div class="text-slate-400 mt-1">${d.content}</div>
      </div>`
    )
    .join("");
});

document.getElementById("evalBtn").addEventListener("click", async () => {
  const res = await fetch("/api/eval/run", { method: "POST" });
  const data = await res.json();

  document.getElementById("evalMetrics").innerHTML = `
    <div class="p-3 rounded-xl bg-slate-950 border border-slate-800"><div class="text-slate-400">Context Recall</div><div class="text-lg font-bold text-emerald-300">${Math.round(data.context_recall * 100)}%</div></div>
    <div class="p-3 rounded-xl bg-slate-950 border border-slate-800"><div class="text-slate-400">Guardrail Accuracy</div><div class="text-lg font-bold text-indigo-300">${Math.round(data.guardrail_block_accuracy * 100)}%</div></div>
    <div class="p-3 rounded-xl bg-slate-950 border border-slate-800"><div class="text-slate-400">Avg Faithfulness</div><div class="text-lg font-bold text-amber-300">${data.avg_faithfulness}</div></div>
    <div class="p-3 rounded-xl bg-slate-950 border border-slate-800"><div class="text-slate-400">Avg Latency</div><div class="text-lg font-bold text-slate-100">${data.avg_latency_ms} ms</div></div>`;

  document.getElementById("evalResults").innerHTML = data.results
    .map(
      (r) => `
      <div class="p-3 rounded-xl bg-slate-950 border border-slate-800 flex justify-between items-center gap-3">
        <div>
          <div class="text-slate-200 font-medium">${r.id}: ${r.query}</div>
          <div class="text-slate-400 mt-0.5">${r.trace.join(" -> ")}</div>
        </div>
        <span class="px-2.5 py-1 rounded-full shrink-0 ${r.passed ? "bg-emerald-500/15 text-emerald-300" : "bg-rose-500/15 text-rose-300"}">${r.passed ? "PASS" : "FAIL"}</span>
      </div>`
    )
    .join("");
});

loadHealth();
