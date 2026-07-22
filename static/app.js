const composer = document.getElementById("composer");
const input = document.getElementById("queryInput");
const sendBtn = document.getElementById("sendBtn");
const topK = document.getElementById("topK");
const resetBtn = document.getElementById("resetBtn");
const latencyEl = document.getElementById("latency");
const indexSummary = document.getElementById("indexSummary");
const docList = document.getElementById("docList");
const history = document.getElementById("history");
const mainContent = document.getElementById("mainContent");

function markStarted() {
  mainContent.classList.add("started");
}

function currentMode() {
  return document.querySelector('input[name="mode"]:checked').value;
}

function renderSources(container, sources) {
  container.innerHTML = "";
  if (!sources || !sources.length) return;
  sources.forEach((s) => {
    const card = document.createElement("div");
    card.className = "source-card";

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "source-toggle";
    toggle.setAttribute("aria-expanded", "false");
    toggle.innerHTML = `<span class="chevron">›</span> ${s.title} &nbsp;·&nbsp; similarity ${s.score} &nbsp;·&nbsp; ${s.date}`;

    const body = document.createElement("div");
    body.className = "source-body";
    body.textContent = s.text;

    toggle.addEventListener("click", () => {
      const open = body.classList.toggle("open");
      toggle.setAttribute("aria-expanded", String(open));
    });

    card.appendChild(toggle);
    card.appendChild(body);
    container.appendChild(card);
  });
}

/** Builds one Q&A block (question echo + Answer panel + Sources panel) and
 * appends it to the bottom of the growing history list. Returns handles to
 * the parts that get filled in as the response streams. */
function addEntry(query) {
  const entry = document.createElement("div");
  entry.className = "qa-entry";
  entry.innerHTML = `
    <div class="q-block">
      <div class="q-text"></div>
    </div>
    <section class="panel">
      <h2>Answer</h2>
      <div class="answer-text"></div>
    </section>
    <section class="panel sources-panel" hidden>
      <h2>Sources</h2>
      <div class="sources-list"></div>
    </section>
  `;
  entry.querySelector(".q-text").textContent = query;
  history.appendChild(entry);

  return {
    entry,
    answerText: entry.querySelector(".answer-text"),
    sourcesPanel: entry.querySelector(".sources-panel"),
    sourcesList: entry.querySelector(".sources-list"),
  };
}

function scrollToLatest(entry) {
  entry.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function loadMeta() {
  try {
    const res = await fetch("/api/meta");
    const data = await res.json();
    indexSummary.textContent = `Indexed ${data.num_documents} documents → ${data.num_chunks} chunks`;
    docList.innerHTML = "";
    (data.titles || []).forEach((t) => {
      const li = document.createElement("li");
      li.textContent = t;
      docList.appendChild(li);
    });

    // Replay the whole running conversation as stacked entries. Sources
    // aren't persisted server-side, so past turns show answer text only.
    const conv = data.conversation || [];
    if (conv.length) markStarted();
    for (let i = 0; i < conv.length; i++) {
      if (conv[i].role !== "user") continue;
      const { answerText } = addEntry(conv[i].content);
      const reply = conv[i + 1];
      if (reply && reply.role === "assistant") {
        answerText.textContent = reply.content;
      }
    }
    if (history.lastElementChild) scrollToLatest(history.lastElementChild);
  } catch (err) {
    indexSummary.textContent = "Could not reach the server.";
  }
}

function setBusy(busy) {
  sendBtn.disabled = busy;
  sendBtn.textContent = busy ? "Searching…" : "Search";
}

async function runQuery(query) {
  markStarted();
  setBusy(true);
  latencyEl.textContent = "—";

  const { entry, answerText, sourcesPanel, sourcesList } = addEntry(query);
  scrollToLatest(entry);

  const cursor = document.createElement("span");
  cursor.className = "cursor";
  answerText.appendChild(cursor);

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(topK.value) || 3,
        mode: currentMode(),
      }),
    });

    if (!res.ok || !res.body) throw new Error(`Server responded ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let full = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop();

      for (const frame of frames) {
        const line = frame.trim();
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());

        if (payload.type === "sources") {
          renderSources(sourcesList, payload.sources);
          if (payload.sources && payload.sources.length)
            sourcesPanel.hidden = false;
        } else if (payload.type === "token") {
          full += payload.token;
          answerText.textContent = full;
          answerText.appendChild(cursor);
          scrollToLatest(entry);
        } else if (payload.type === "error") {
          answerText.textContent = payload.message;
          answerText.classList.add("error-text");
          cursor.remove();
        } else if (payload.type === "done") {
          cursor.remove();
          if (typeof payload.latency_ms === "number") {
            latencyEl.textContent = `${payload.latency_ms} ms`;
          }
        }
      }
    }
  } catch (err) {
    answerText.textContent = `Connection lost: ${err.message}`;
    answerText.classList.add("error-text");
    cursor.remove();
  } finally {
    setBusy(false);
  }
}

composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const query = input.value.trim();
  if (!query) return;
  input.value = "";
  input.style.height = "auto";
  runQuery(query);
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
});

resetBtn.addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST" });
  history.innerHTML = "";
  input.value = "";
  latencyEl.textContent = "—";
  mainContent.classList.remove("started");
});

loadMeta();
