const state = {
  selectedExperts: new Set(),
  expertOutputs: {},
  chatHistory: [],
};

function esc(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function formatReport(text) {
  return esc(text)
    .replaceAll("[VERIFIED]", '<span class="badge-verified">[VERIFIED]</span>')
    .replaceAll("[INFERRED]", '<span class="badge-inferred">[INFERRED]</span>')
    .replaceAll("[HYPE / UNVERIFIED]", '<span class="badge-hype">[HYPE / UNVERIFIED]</span>')
    .replaceAll("[UNVERIFIED]", '<span class="badge-hype">[UNVERIFIED]</span>');
}

function wireDropzone(zoneId, inputId, labelId) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  const label = document.getElementById(labelId);

  zone.addEventListener("click", () => input.click());
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      label.textContent = `Selected: ${e.dataTransfer.files[0].name}`;
    }
  });
  input.addEventListener("change", () => {
    if (input.files.length) {
      label.textContent = `Selected: ${input.files[0].name}`;
    }
  });
}

async function loadStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();

  const pill = document.getElementById("ollama-status");
  const select = document.getElementById("model-select");
  select.innerHTML = "";

  if (data.ollama.reachable) {
    pill.textContent = `ONLINE (${data.ollama.models.length} models)`;
    pill.className = "status-pill online";
    const models = data.ollama.models.length ? data.ollama.models : [data.ollama.active_model];
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      if (m === data.ollama.active_model) opt.selected = true;
      select.appendChild(opt);
    }
  } else {
    pill.textContent = "OFFLINE (start ollama serve)";
    pill.className = "status-pill offline";
    const opt = document.createElement("option");
    opt.value = data.ollama.active_model;
    opt.textContent = `${data.ollama.active_model} (offline)`;
    select.appendChild(opt);
  }

  document.getElementById("image-backend-banner").textContent = data.image_backend.message;

  const chipsWrap = document.getElementById("experts-chips");
  chipsWrap.innerHTML = "";
  for (const exp of data.experts) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip" + (state.selectedExperts.has(exp.id) ? " selected" : "");
    chip.textContent = exp.name;
    chip.title = exp.role;
    chip.onclick = () => {
      if (state.selectedExperts.has(exp.id)) state.selectedExperts.delete(exp.id);
      else state.selectedExperts.add(exp.id);
      chip.classList.toggle("selected");
    };
    chipsWrap.appendChild(chip);
  }
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "gallery") loadGallery();
  });
});

document.getElementById("refresh-status").addEventListener("click", loadStatus);

document.getElementById("clear-analyze-file").addEventListener("click", () => {
  document.getElementById("analyze-file").value = "";
  document.getElementById("analyze-file-label").innerHTML =
    'Drop any file here or <span class="accent-link">browse</span>';
});

document.getElementById("run-analyze").addEventListener("click", async () => {
  const spinner = document.getElementById("analyze-spinner");
  const results = document.getElementById("analyze-results");
  spinner.classList.remove("hidden");
  results.classList.add("hidden");

  try {
    const form = new FormData();
    const fileInput = document.getElementById("analyze-file");
    const query = document.getElementById("analyze-query").value.trim();
    if (fileInput.files.length) form.append("file", fileInput.files[0]);
    form.append("query", query || "Extract verified foundational knowledge and underlying basic technology.");
    form.append("text_input", query);
    form.append("model", document.getElementById("model-select").value);
    form.append("mode", document.getElementById("mode-select").value);
    form.append("experts", Array.from(state.selectedExperts).join(","));
    form.append("use_web_search", document.getElementById("opt-web").checked);
    form.append("generate_chart", document.getElementById("opt-chart").checked);
    form.append("generate_char", document.getElementById("opt-char").checked);

    const res = await fetch("/api/analyze", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Analysis failed");

    const effPill =
      data.search_efficiency !== null && data.search_efficiency !== undefined
        ? `<span class="meta-pill">Search Efficiency: ${data.search_efficiency}%</span>`
        : "";
    const sufPill =
      data.data_sufficiency !== null && data.data_sufficiency !== undefined
        ? `<span class="meta-pill">Data Sufficiency: ${data.data_sufficiency}%</span>`
        : "";
    document.getElementById("analyze-meta").innerHTML = `
      <span class="meta-pill">Source: ${esc(data.source_name)} (${esc(data.source_type)})</span>
      <span class="meta-pill">Model: ${esc(data.model)} (${esc(data.mode)})</span>
      <span class="meta-pill">Experts: ${esc(data.selected_experts.join(", "))}</span>
      ${effPill}${sufPill}
    `;
    document.getElementById("synthesis-output").innerHTML = formatReport(data.synthesis);

    const chartsWrap = document.getElementById("analyze-charts-wrap");
    const chartsGrid = document.getElementById("analyze-charts-grid");
    chartsGrid.innerHTML = "";
    if (data.charts && data.charts.length) {
      chartsWrap.classList.remove("hidden");
      for (const url of data.charts) {
        chartsGrid.innerHTML += `<div class="media-card"><img src="${url}" alt="Chart" /></div>`;
      }
    } else {
      chartsWrap.classList.add("hidden");
    }

    state.expertOutputs = data.expert_outputs || {};
    const expertTabs = document.getElementById("expert-tabs");
    const expertDetail = document.getElementById("expert-detail");
    expertTabs.innerHTML = "";
    const keys = Object.keys(state.expertOutputs);
    keys.forEach((k, idx) => {
      const b = document.createElement("button");
      b.className = "chip" + (idx === 0 ? " selected" : "");
      b.textContent = k;
      b.onclick = () => {
        expertTabs.querySelectorAll(".chip").forEach((c) => c.classList.remove("selected"));
        b.classList.add("selected");
        expertDetail.innerHTML = formatReport(state.expertOutputs[k]);
      };
      expertTabs.appendChild(b);
    });
    expertDetail.innerHTML = keys.length ? formatReport(state.expertOutputs[keys[0]]) : "";
    results.classList.remove("hidden");
  } catch (err) {
    alert(err.message);
  } finally {
    spinner.classList.add("hidden");
  }
});

document.getElementById("run-chart").addEventListener("click", async () => {
  const fileInput = document.getElementById("chart-file");
  if (!fileInput.files.length) return alert("Please select a CSV, Excel, or JSON file.");
  const spinner = document.getElementById("chart-spinner");
  const grid = document.getElementById("chart-results");
  spinner.classList.remove("hidden");
  grid.innerHTML = "";

  try {
    const form = new FormData();
    form.append("file", fileInput.files[0]);
    const res = await fetch("/api/chart", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Chart generation failed");
    for (const url of data.charts) {
      grid.innerHTML += `<div class="media-card"><img src="${url}" alt="Generated Chart" /></div>`;
    }
  } catch (err) {
    alert(err.message);
  } finally {
    spinner.classList.add("hidden");
  }
});

document.getElementById("run-character").addEventListener("click", async () => {
  const spinner = document.getElementById("char-spinner");
  const box = document.getElementById("char-result");
  spinner.classList.remove("hidden");
  box.classList.add("hidden");

  try {
    const form = new FormData();
    const fileInput = document.getElementById("char-file");
    if (fileInput.files.length) form.append("file", fileInput.files[0]);
    form.append("prompt", document.getElementById("char-prompt").value);
    form.append("model", document.getElementById("model-select").value);
    form.append("generate_image", document.getElementById("char-gen-image").checked);

    const res = await fetch("/api/character", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Character generation failed");
    const c = data.character;
    box.innerHTML = `
      <div class="section-title">${esc(c.name)} — ${esc(c.role)}</div>
      <div><strong>Traits:</strong> ${esc((c.core_traits || []).join(", "))}</div>
      <div><strong>Verified Knowledge:</strong> ${esc((c.foundational_knowledge || []).join(" | "))}</div>
      <div><strong>Basic Tech Focus:</strong> ${esc((c.basic_tech_focus || []).join(" | "))}</div>
      <div><strong>Backstory:</strong> ${esc(c.backstory)}</div>
      <div><strong>Image Prompt:</strong> <code>${esc(c.image_prompt)}</code></div>
      ${data.image_url ? `<div class="media-card"><img src="${data.image_url}" alt="Portrait" /></div>` : ""}
    `;
    box.classList.remove("hidden");
  } catch (err) {
    alert(err.message);
  } finally {
    spinner.classList.add("hidden");
  }
});

document.getElementById("run-imagine").addEventListener("click", async () => {
  const prompt = document.getElementById("img-prompt").value.trim();
  if (!prompt) return alert("Enter an image prompt.");
  const spinner = document.getElementById("img-spinner");
  const grid = document.getElementById("imagine-result");
  spinner.classList.remove("hidden");

  try {
    const res = await fetch("/api/imagine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        steps: Number(document.getElementById("img-steps").value || 4),
        width: Number(document.getElementById("img-width").value || 512),
        height: Number(document.getElementById("img-height").value || 512),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Image generation failed");
    grid.innerHTML = `<div class="media-card"><img src="${data.image_url}" alt="Generated Image" /></div>` + grid.innerHTML;
  } catch (err) {
    alert(err.message);
  } finally {
    spinner.classList.add("hidden");
  }
});

async function loadGallery() {
  const res = await fetch("/api/gallery");
  const data = await res.json();
  const wrap = document.getElementById("gallery-content");
  const imgs = [...(data.charts || []), ...(data.images || [])];
  if (!imgs.length) {
    wrap.innerHTML = '<div class="glass-card">No charts or images generated yet.</div>';
    return;
  }
  wrap.innerHTML = `<div class="media-grid">${imgs
    .map((u) => `<div class="media-card"><img src="${u}" alt="Output" /></div>`)
    .join("")}</div>`;
}

document.getElementById("refresh-gallery").addEventListener("click", loadGallery);

wireDropzone("analyze-dropzone", "analyze-file", "analyze-file-label");
wireDropzone("chart-dropzone", "chart-file", "chart-file-label");
wireDropzone("char-dropzone", "char-file", "char-file-label");
loadStatus();

/* Interactive Teaching Chat */
function accuracyClass(label) {
  const l = (label || "").toLowerCase();
  if (l === "high") return "accuracy-high";
  if (l === "medium") return "accuracy-medium";
  if (l === "low") return "accuracy-low";
  return "accuracy-unrated";
}

function appendChatMessage(role, content, meta = null) {
  const empty = document.getElementById("chat-empty");
  if (empty) empty.classList.add("hidden");

  const stream = document.getElementById("chat-messages");
  const div = document.createElement("div");
  div.className = `chat-msg ${role}`;

  if (role === "assistant" && meta) {
    const scoreText =
      meta.accuracy_score !== null && meta.accuracy_score !== undefined
        ? `Accuracy: ${meta.accuracy_score}% (${meta.accuracy_label})`
        : `Accuracy: ${meta.accuracy_label || "Unrated"}`;
    const effBadge =
      meta.search_efficiency !== null && meta.search_efficiency !== undefined
        ? `<span class="meta-pill">Efficiency: ${meta.search_efficiency}%</span>`
        : "";
    const sufBadge =
      meta.data_sufficiency !== null && meta.data_sufficiency !== undefined
        ? `<span class="meta-pill">Sufficiency: ${meta.data_sufficiency}%</span>`
        : "";
    const sourcesHtml =
      meta.web_sources && meta.web_sources.length
        ? `<div class="web-sources"><strong>Sources:</strong> ${meta.web_sources
            .map((s, i) => `[${i + 1}] ${esc(s.title)}`)
            .join(" • ")}</div>`
        : "";
    div.innerHTML = `
      <div class="chat-msg-header">
        <span>Teacher (${esc(meta.model)} • ${esc(meta.mode)})</span>
        <div class="actions-row">${effBadge}${sufBadge}<span class="accuracy-badge ${accuracyClass(meta.accuracy_label)}">${esc(scoreText)}</span></div>
      </div>
      <div class="markdown-body">${formatReport(content)}</div>
      ${sourcesHtml}
    `;
  } else {
    div.innerHTML = `
      <div class="chat-msg-header"><span>You</span></div>
      <div class="markdown-body">${esc(content)}</div>
    `;
  }
  stream.appendChild(div);
  stream.scrollTop = stream.scrollHeight;
}

async function sendChatMessage(overrideText = null) {
  const input = document.getElementById("chat-input");
  const text = (overrideText !== null ? overrideText : input.value).trim();
  if (!text) return;

  if (overrideText === null) input.value = "";
  state.chatHistory.push({ role: "user", content: text });
  appendChatMessage("user", text);

  const spinner = document.getElementById("chat-spinner");
  const sendBtn = document.getElementById("send-chat");
  spinner.classList.remove("hidden");
  sendBtn.disabled = true;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: state.chatHistory,
        model: document.getElementById("model-select").value,
        mode: document.getElementById("mode-select").value,
        use_web_search: document.getElementById("chat-web-search").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Chat failed");

    state.chatHistory.push({ role: "assistant", content: data.reply });
    appendChatMessage("assistant", data.reply, data);
  } catch (err) {
    appendChatMessage("assistant", `Error: ${err.message}`, {
      model: "system",
      mode: "error",
      accuracy_score: null,
      accuracy_label: "Error",
    });
  } finally {
    spinner.classList.add("hidden");
    sendBtn.disabled = false;
    input.focus();
  }
}

document.getElementById("send-chat").addEventListener("click", () => sendChatMessage());
document.getElementById("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendChatMessage();
  }
});
document.getElementById("clear-chat").addEventListener("click", () => {
  state.chatHistory = [];
  const stream = document.getElementById("chat-messages");
  stream.querySelectorAll(".chat-msg").forEach((el) => el.remove());
  const empty = document.getElementById("chat-empty");
  if (empty) empty.classList.remove("hidden");
});
document.querySelectorAll(".starter-chip").forEach((chip) => {
  chip.addEventListener("click", () => sendChatMessage(chip.textContent));
});
