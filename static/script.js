const cvRoot = document.getElementById("cv-root");
const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const charCounter = document.getElementById("char-counter");
const sendBtn = document.getElementById("send-btn");
const clearBtn = document.getElementById("clear-chat-btn");
const quickPrompts = document.getElementById("quick-prompts");

const WELCOME_MSG =
  "Hello! I am the AI assistant for Ömer Faruk Kıntış's CV. Ask me anything about his education, technical skills, trading experience, or projects — in English or Turkish.";

let chatHistory = [];
let isSending = false;

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function renderCv(cv) {
  const links = [];
  if (cv.contact?.email) {
    links.push(`<a href="mailto:${escapeHtml(cv.contact.email)}">${escapeHtml(cv.contact.email)}</a>`);
  }
  if (cv.contact?.github) {
    links.push(`<a href="${escapeHtml(cv.contact.github)}" target="_blank" rel="noopener noreferrer">GitHub</a>`);
  }
  if (cv.contact?.linkedin) {
    links.push(`<a href="${escapeHtml(cv.contact.linkedin)}" target="_blank" rel="noopener noreferrer">LinkedIn</a>`);
  }

  const educationHtml = (cv.education || [])
    .map(
      (edu) => `
      <div class="entry">
        <div class="entry-top">
          <h3 class="entry-title">${escapeHtml(edu.institution)}</h3>
          <span class="entry-period">${escapeHtml(edu.period)}</span>
        </div>
        <div class="entry-sub">${escapeHtml(edu.degree)} · ${escapeHtml(edu.location)}</div>
        ${
          edu.details?.length
            ? `<ul class="entry-list">${edu.details.map((d) => `<li>${escapeHtml(d)}</li>`).join("")}</ul>`
            : ""
        }
      </div>`
    )
    .join("");

  const experienceHtml = (cv.experience || [])
    .map(
      (exp) => `
      <div class="entry">
        <div class="entry-top">
          <h3 class="entry-title">${escapeHtml(exp.role)}</h3>
          <span class="entry-period">${escapeHtml(exp.period)}</span>
        </div>
        <div class="entry-sub">${escapeHtml(exp.organization)} · ${escapeHtml(exp.location)}</div>
        ${
          exp.highlights?.length
            ? `<ul class="entry-list">${exp.highlights.map((h) => `<li>${escapeHtml(h)}</li>`).join("")}</ul>`
            : ""
        }
      </div>`
    )
    .join("");

  const projectsHtml = (cv.projects || [])
    .map(
      (proj) => `
      <div class="entry">
        <div class="entry-top">
          <h3 class="entry-title">${escapeHtml(proj.name)}</h3>
          <span class="entry-period">${escapeHtml(proj.period)}</span>
        </div>
        <p class="cv-summary" style="margin-top:6px;">${escapeHtml(proj.description)}</p>
        ${
          proj.tech?.length
            ? `<div class="tag-row">${proj.tech.map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("")}</div>`
            : ""
        }
      </div>`
    )
    .join("");

  const skillsHtml = Object.entries(cv.skills || {})
    .map(
      ([group, items]) => `
      <div class="skill-group">
        <h4>${escapeHtml(group)}</h4>
        <div class="tag-row">
          ${items.map((item) => `<span class="tag">${escapeHtml(item)}</span>`).join("")}
        </div>
      </div>`
    )
    .join("");

  cvRoot.innerHTML = `
    <header class="cv-header">
      <div>
        <span class="cv-badge">Interactive CV</span>
        <h1 class="cv-name">${escapeHtml(cv.name)}</h1>
        <p class="cv-headline">${escapeHtml(cv.headline)}</p>
        <div class="cv-meta">
          <span>${escapeHtml(cv.location)}</span>
          <span>•</span>
          <span>${escapeHtml(cv.availability)}</span>
        </div>
        ${links.length ? `<div class="cv-links">${links.join("")}</div>` : ""}
      </div>
      <button type="button" class="btn-ghost no-print" id="print-btn">Print / PDF</button>
    </header>

    <section class="cv-section">
      <h2 class="cv-section-title">Summary</h2>
      <p class="cv-summary">${escapeHtml(cv.summary)}</p>
    </section>

    <section class="cv-section">
      <h2 class="cv-section-title">Education</h2>
      ${educationHtml}
    </section>

    <section class="cv-section">
      <h2 class="cv-section-title">Experience</h2>
      ${experienceHtml}
    </section>

    <section class="cv-section">
      <h2 class="cv-section-title">Skills</h2>
      <div class="skills-grid">${skillsHtml}</div>
    </section>

    <section class="cv-section">
      <h2 class="cv-section-title">Projects</h2>
      ${projectsHtml}
    </section>
  `;

  const printBtn = document.getElementById("print-btn");
  if (printBtn) {
    printBtn.addEventListener("click", () => window.print());
  }
}

function appendMessage(role, text, meta = "") {
  const el = document.createElement("div");
  el.className = `msg msg-${role}`;
  el.textContent = text;
  if (meta) {
    const metaEl = document.createElement("span");
    metaEl.className = "msg-meta";
    metaEl.textContent = meta;
    el.appendChild(metaEl);
  }
  chatMessages.appendChild(el);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return el;
}

function resetChat() {
  chatHistory = [];
  chatMessages.innerHTML = "";
  appendMessage("assistant", WELCOME_MSG);
}

async function sendMessage(text) {
  const message = text.trim();
  if (!message || isSending) return;

  isSending = true;
  sendBtn.disabled = true;
  chatInput.value = "";
  charCounter.textContent = "0 / 1000";

  appendMessage("user", message);
  const thinkingEl = appendMessage("assistant", "Thinking...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        history: chatHistory.slice(-8),
      }),
    });

    const data = await res.json().catch(() => ({}));
    thinkingEl.remove();

    if (!res.ok) {
      appendMessage("error", data.detail || "Something went wrong. Please try again.");
    } else {
      appendMessage("assistant", data.reply, data.model || "");
      chatHistory.push({ role: "user", content: message });
      chatHistory.push({ role: "assistant", content: data.reply });
    }
  } catch (err) {
    thinkingEl.remove();
    appendMessage("error", "Could not reach the server. Please try again.");
  } finally {
    isSending = false;
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

chatInput.addEventListener("input", () => {
  charCounter.textContent = `${chatInput.value.length} / 1000`;
});

chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(chatInput.value);
  }
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(chatInput.value);
});

clearBtn.addEventListener("click", resetChat);

quickPrompts.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-prompt]");
  if (btn) {
    sendMessage(btn.dataset.prompt);
  }
});

async function init() {
  resetChat();
  try {
    const res = await fetch("/api/cv");
    if (!res.ok) throw new Error("Failed to load CV");
    const cv = await res.json();
    renderCv(cv);
  } catch (err) {
    cvRoot.innerHTML = `<p>Could not load CV data. Please refresh the page.</p>`;
  }
}

init();
