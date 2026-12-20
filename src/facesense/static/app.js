const $ = (sel) => document.querySelector(sel);

const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const GENDER = { M: "masculino", F: "feminino" };

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.status === 204 ? null : res.json();
}

// ---- live faces ---------------------------------------------------------------

function renderFace(f) {
  const p = f.person;
  const bars = Object.entries(f.emotions)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([k, v]) => `<div class="bar"><span>${k}</span><div class="track"><div class="fill" style="width:${(v * 100).toFixed(0)}%"></div></div><span>${(v * 100).toFixed(0)}%</span></div>`)
    .join("");
  return `
    <div class="face ${p ? "known" : ""}">
      <div class="name">${p ? esc(p.name) : "Desconhecido"}</div>
      <div class="meta">
        ${p && p.cpf_masked ? `CPF ${esc(p.cpf_masked)} · ` : ""}
        ${p ? `similaridade ${f.similarity.toFixed(2)} · ` : ""}
        ~${f.age} anos · ${GENDER[f.gender] || f.gender}
      </div>
      ${bars}
    </div>`;
}

async function pollLive() {
  try {
    const data = await api("/api/live");
    $("#status").textContent = data.camera_ok ? `${data.fps.toFixed(1)} FPS · ${data.faces.length} rosto(s)` : "câmera indisponível";
    $("#live").innerHTML = data.faces.length
      ? data.faces.map(renderFace).join("")
      : '<p class="muted">Nenhum rosto detectado.</p>';
  } catch {
    $("#status").textContent = "servidor offline";
  }
  setTimeout(pollLive, 400);
}

// ---- people -------------------------------------------------------------------

async function loadPeople() {
  const people = await api("/api/people");
  $("#people-count").textContent = `(${people.length})`;
  $("#people").innerHTML = people.length
    ? people.map((p) => `
      <li>
        <img src="/api/people/${p.id}/thumbnail?v=${p.samples}" alt="" onerror="this.style.visibility='hidden'">
        <div class="info">
          <div>${esc(p.name)}</div>
          ${p.cpf ? `<div class="cpf" data-full="${esc(p.cpf)}" data-masked="${esc(p.cpf_masked)}" title="clique para mostrar">${esc(p.cpf_masked)}</div>` : ""}
          <div class="muted">${p.samples} amostras${p.notes ? " · " + esc(p.notes) : ""}</div>
        </div>
        <div class="actions">
          <button class="ghost" data-add="${p.id}" title="Capturar mais amostras pela webcam">+ amostras</button>
          <button class="ghost danger" data-del="${p.id}" data-name="${esc(p.name)}">excluir</button>
        </div>
      </li>`).join("")
    : '<li class="muted">Ninguém cadastrado ainda.</li>';
}

$("#people").addEventListener("click", async (e) => {
  const t = e.target;
  if (t.classList.contains("cpf")) {
    t.textContent = t.textContent === t.dataset.masked ? t.dataset.full : t.dataset.masked;
  } else if (t.dataset.del) {
    if (!window.confirm(`Excluir ${t.dataset.name} e todos os seus dados biométricos?`)) return;
    await api(`/api/people/${t.dataset.del}`, { method: "DELETE" });
    loadPeople();
    loadEvents();
  } else if (t.dataset.add) {
    t.disabled = true;
    t.textContent = "olhe p/ câmera…";
    try {
      await api(`/api/people/${t.dataset.add}/samples`, { method: "POST" });
    } catch (err) {
      alert(err.message);
    }
    loadPeople();
  }
});

// ---- enrollment ---------------------------------------------------------------

$("#cpf").addEventListener("input", (e) => {
  const d = e.target.value.replace(/\D/g, "").slice(0, 11);
  e.target.value = d
    .replace(/^(\d{3})(\d)/, "$1.$2")
    .replace(/^(\d{3})\.(\d{3})(\d)/, "$1.$2.$3")
    .replace(/\.(\d{3})(\d{1,2})$/, ".$1-$2");
});

$("#enroll").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target;
  const btn = form.querySelector("button");
  const msg = $("#enroll-msg");
  const hasFiles = form.files.files.length > 0;
  btn.disabled = true;
  msg.className = "msg";
  msg.textContent = hasFiles ? "Processando fotos…" : "Capturando pela webcam: olhe para a câmera…";
  try {
    const p = await api("/api/people", { method: "POST", body: new FormData(form) });
    msg.className = "msg ok";
    msg.textContent = `${p.name} cadastrado com ${p.samples} amostras.`;
    form.reset();
    loadPeople();
  } catch (err) {
    msg.className = "msg err";
    msg.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
});

// ---- events -------------------------------------------------------------------

async function loadEvents() {
  const events = await api("/api/events?limit=50");
  $("#events").innerHTML = events.length
    ? events.map((ev) => `
      <li>
        <time>${esc(ev.ts.slice(11, 19))}</time>
        <strong>${ev.name ? esc(ev.name) : "Desconhecido"}</strong>
        <span class="muted">· ${esc(ev.emotion)} · ~${ev.age} anos</span>
      </li>`).join("")
    : '<li class="muted">Nenhum evento ainda.</li>';
}

pollLive();
loadPeople();
loadEvents();
setInterval(loadEvents, 3000);
