/* ═══════════════════════════════════════════════
   APP.JS — Future Regret Simulator v3
   Communicates with Python ML backend at :5000
════════════════════════════════════════════════ */

const API = "http://localhost:5000";

// ── STATE ─────────────────────────────────────
let selectedActions  = [];
let activeCategory   = "ALL";
let allHabits        = [];
let lastResult       = null;

// ── SCREENS ───────────────────────────────────
const SCREENS = {
  title:   document.getElementById("screen-title"),
  log:     document.getElementById("screen-log"),
  loading: document.getElementById("screen-loading"),
  results: document.getElementById("screen-results"),
  commit:  document.getElementById("screen-commit"),
};
function showScreen(name) {
  Object.values(SCREENS).forEach(s => s.classList.remove("active"));
  SCREENS[name].classList.add("active");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ══════════════════════════════════════════════
   INIT — load habits from Python backend
══════════════════════════════════════════════ */
async function init() {
  try {
    const res  = await fetch(`${API}/habits`);
    const data = await res.json();
    allHabits  = data.habits;
  } catch (e) {
    document.querySelector(".title-stats").innerHTML = `
      <div class="stat-pill" style="color:var(--bad);border-color:var(--bad)">
        ⚠ SERVER OFFLINE — run: python3 server.py
      </div>`;
  }
}

/* ══════════════════════════════════════════════
   SCREEN 1 — TITLE
══════════════════════════════════════════════ */
document.getElementById("start-btn").addEventListener("click", () => {
  showScreen("log");
  renderCategoryTabs();
  renderActionGrid();
});

/* ══════════════════════════════════════════════
   SCREEN 2 — LOG ACTIONS
══════════════════════════════════════════════ */
function renderCategoryTabs() {
  const cats = ["ALL", ...new Set(allHabits.map(h => h.cat))];
  const container = document.getElementById("category-tabs");
  container.innerHTML = "";
  cats.forEach(cat => {
    const btn = document.createElement("button");
    btn.className = "cat-tab" + (cat === activeCategory ? " active" : "");
    btn.textContent = cat;
    btn.addEventListener("click", () => {
      activeCategory = cat;
      renderCategoryTabs();
      renderActionGrid();
    });
    container.appendChild(btn);
  });
}

function renderActionGrid() {
  const grid = document.getElementById("action-grid");
  grid.innerHTML = "";

  const habits = activeCategory === "ALL"
    ? allHabits
    : allHabits.filter(h => h.cat === activeCategory);

  habits.forEach(habit => {
    const btn = document.createElement("button");
    const selected = selectedActions.includes(habit.label);
    btn.className = "action-btn" + (selected ? " selected" : "");

    const scoreColor = habit.xp > 0 ? "#00ffaa" : habit.xp < 0 ? "#ff3355" : "#4a6080";
    const scoreSign  = habit.xp > 0 ? "+" : "";

    btn.innerHTML = `
      <span class="a-icon">${habit.icon}</span>
      ${habit.label}
      <span class="a-score" style="color:${scoreColor}">${scoreSign}${habit.xp}XP</span>
    `;
    btn.addEventListener("click", () => toggleAction(habit.label, btn));
    grid.appendChild(btn);
  });
}

function toggleAction(label, btn) {
  if (selectedActions.includes(label)) {
    selectedActions = selectedActions.filter(a => a !== label);
    btn.classList.remove("selected");
  } else {
    selectedActions.push(label);
    btn.classList.add("selected");
  }
  updateXPBar();
  renderTags();
  updateSimBtn();
}

function updateXPBar() {
  const matched = allHabits.filter(h => selectedActions.includes(h.label));
  const xp      = matched.reduce((s, h) => s + h.xp, 0);
  const n       = matched.length || 1;
  const pct     = Math.max(0, Math.min(100, ((xp + n * 100) / (n * 200)) * 100));

  document.getElementById("xp-fill").style.width = pct + "%";
  document.getElementById("action-count-hud").textContent = `${selectedActions.length} ACTIONS LOGGED`;

  let label = "SELECT ACTIONS";
  if (matched.length === 0)  label = "NO ACTIONS YET";
  else if (xp > 80)   label = `EXCELLENT DAY (+${xp}XP)`;
  else if (xp > 30)   label = `GOOD DAY (+${xp}XP)`;
  else if (xp > 0)    label = `OKAY DAY (+${xp}XP)`;
  else if (xp < -80)  label = `ROUGH DAY (${xp}XP)`;
  else if (xp < 0)    label = `BELOW AVG (${xp}XP)`;
  else                label = `NEUTRAL (0XP)`;
  document.getElementById("xp-label").textContent = label;
}

function renderTags() {
  const container = document.getElementById("tags-container");
  container.innerHTML = "";
  selectedActions.forEach(label => {
    const habit = allHabits.find(h => h.label === label);
    const icon  = habit ? habit.icon : "⚡";
    const tag   = document.createElement("div");
    tag.className = "tag";
    tag.innerHTML = `${icon} ${label} <span class="rm" data-label="${label}">×</span>`;
    container.appendChild(tag);
  });
  document.getElementById("log-count").textContent = `(${selectedActions.length})`;
  container.querySelectorAll(".rm").forEach(btn => {
    btn.addEventListener("click", () => {
      selectedActions = selectedActions.filter(a => a !== btn.dataset.label);
      renderActionGrid();
      updateXPBar();
      renderTags();
      updateSimBtn();
    });
  });
}

document.getElementById("add-custom-btn").addEventListener("click", addCustom);
document.getElementById("custom-input").addEventListener("keydown", e => {
  if (e.key === "Enter") addCustom();
});
function addCustom() {
  const input = document.getElementById("custom-input");
  const val   = input.value.trim();
  if (!val || selectedActions.includes(val)) { input.value = ""; return; }
  selectedActions.push(val);
  updateXPBar();
  renderTags();
  updateSimBtn();
  input.value = "";
}

function updateSimBtn() {
  document.getElementById("simulate-btn").disabled = selectedActions.length === 0;
}

document.getElementById("log-back-btn").addEventListener("click", () => showScreen("title"));

/* ══════════════════════════════════════════════
   SIMULATE — call Python ML backend
══════════════════════════════════════════════ */
document.getElementById("simulate-btn").addEventListener("click", async () => {
  showScreen("loading");
  buildCpuGrid();
  startLoadingAnim();

  try {
    const res  = await fetch(`${API}/simulate`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ actions: selectedActions }),
    });
    if (!res.ok) throw new Error(`Server error ${res.status}`);
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    lastResult = data;
    renderResults(data);
    stopLoadingAnim();
    setTimeout(() => showScreen("results"), 500);

  } catch (err) {
    stopLoadingAnim();
    document.getElementById("loading-log").textContent =
      `> ERROR: ${err.message}\n> Is server.py running?\n> Open a terminal and run:\n>   python3 server.py`;
    document.getElementById("loading-title").textContent = "CONNECTION FAILED";
  }
});

/* ══════════════════════════════════════════════
   LOADING ANIMATION
══════════════════════════════════════════════ */
let _loadingInterval = null;
let _cellInterval    = null;

const LOG_LINES = [
  "> LOADING HABIT FEATURE VECTORS...",
  "> RUNNING XGBOOST ENSEMBLE (5 MODELS)...",
  "> COMPUTING CORTISOL TRAJECTORY...",
  "> PROJECTING 30-DAY COMPOUNDING CURVE...",
  "> ANALYZING DOPAMINE SENSITIVITY...",
  "> CALCULATING REGRET PROBABILITY...",
  "> BUILDING TIMELINE FORK...",
  "> SIMULATION COMPLETE.",
];

function buildCpuGrid() {
  const grid = document.getElementById("cpu-grid");
  grid.innerHTML = "";
  for (let i = 0; i < 64; i++) {
    const c = document.createElement("div");
    c.className = "cpu-cell";
    c.id = `cell-${i}`;
    grid.appendChild(c);
  }
}

function startLoadingAnim() {
  let pct = 0, li = 0;
  const fillEl = document.getElementById("loading-fill");
  const pctEl  = document.getElementById("loading-pct");
  const logEl  = document.getElementById("loading-log");
  logEl.textContent = "";

  _cellInterval = setInterval(() => {
    const idx  = Math.floor(Math.random() * 64);
    const cell = document.getElementById(`cell-${idx}`);
    if (!cell) return;
    cell.classList.add(Math.random() > 0.6 ? "hot" : "active");
    setTimeout(() => cell.classList.remove("active", "hot"), 400);
  }, 55);

  _loadingInterval = setInterval(() => {
    pct = Math.min(pct + Math.random() * 3 + 0.5, 92);
    fillEl.style.width = pct + "%";
    pctEl.textContent  = Math.floor(pct) + "%";
    const step = Math.floor((pct / 92) * LOG_LINES.length);
    if (step > li && li < LOG_LINES.length) {
      logEl.textContent += (li > 0 ? "\n" : "") + LOG_LINES[li++];
    }
  }, 80);
}

function stopLoadingAnim() {
  clearInterval(_loadingInterval);
  clearInterval(_cellInterval);
  document.getElementById("loading-fill").style.width = "100%";
  document.getElementById("loading-pct").textContent = "100%";
}

/* ══════════════════════════════════════════════
   RENDER RESULTS
══════════════════════════════════════════════ */
function renderResults(data) {
  const { scores, bad_ending, good_ending, verdict, traj_curve,
          feature_vector, xp_total, feature_importance } = data;

  // Date range
  const today  = new Date();
  const future = new Date(today); future.setDate(future.getDate() + 30);
  document.getElementById("result-date-hud").textContent =
    today.toLocaleDateString() + " → " + future.toLocaleDateString();

  // Stats
  const statsGrid = document.getElementById("stats-grid");
  statsGrid.innerHTML = "";
  const STAT_DEFS = [
    { key: "wellbeing",   label: "WELLBEING",   color: "#00ffaa" },
    { key: "energy",      label: "ENERGY",       color: "#f0d040" },
    { key: "focus",       label: "FOCUS",        color: "#3af0ff" },
    { key: "trajectory",  label: "30D OUTLOOK",  color: "#a070ff" },
    { key: "regret_risk", label: "REGRET RISK",  color: "#ff3355" },
  ];
  STAT_DEFS.forEach(def => {
    const val = scores[def.key];
    const row = document.createElement("div");
    row.className = "stat-row";
    row.innerHTML = `
      <div class="stat-name">${def.label}</div>
      <div class="stat-track">
        <div class="stat-fill" style="width:0%;background:${def.color};box-shadow:0 0 6px ${def.color}55"
             data-target="${val}"></div>
      </div>
      <div class="stat-val">${val.toFixed(1)}/100</div>
    `;
    statsGrid.appendChild(row);
  });
  setTimeout(() => {
    document.querySelectorAll(".stat-fill[data-target]").forEach(el => {
      el.style.width = el.dataset.target + "%";
    });
  }, 120);

  // Feature importance
  const fiEl = document.createElement("div");
  fiEl.style.cssText = "margin-top:0.75rem;padding-top:0.75rem;border-top:1px solid var(--border)";
  fiEl.innerHTML = `
    <div style="font-family:var(--pixel);font-size:0.42rem;color:var(--muted);letter-spacing:0.1em;margin-bottom:0.5rem">TOP PREDICTIVE FEATURES</div>
    ${feature_importance.map(([name, val]) => `
      <div style="display:flex;justify-content:space-between;font-size:0.78rem;margin-bottom:0.2rem">
        <span style="color:var(--muted)">${name.replace(/_/g," ").toUpperCase()}</span>
        <span style="color:var(--blue)">${val.toFixed(2)}</span>
      </div>`).join("")}
  `;
  statsGrid.parentElement.appendChild(fiEl);

  // Trajectory chart
  renderTrajectoryChart(traj_curve);

  // Bad/Good cards
  document.getElementById("bad-title").textContent = bad_ending.title;
  document.getElementById("bad-body").textContent  = bad_ending.body;
  document.getElementById("bad-keep").textContent  = bad_ending.keep;
  document.getElementById("bad-stats").innerHTML   = buildBadges(scores, feature_vector, "bad");

  document.getElementById("good-title").textContent = good_ending.title;
  document.getElementById("good-body").textContent  = good_ending.body;
  document.getElementById("good-alt").textContent   = good_ending.alt;
  document.getElementById("good-stats").innerHTML   = buildBadges(scores, feature_vector, "good");

  // Verdict
  document.getElementById("verdict-text").textContent = verdict;
}

function buildBadges(scores, fv, type) {
  const badges = [];
  if (type === "bad") {
    if (scores.regret_risk > 60) badges.push(`⚠ ${scores.regret_risk.toFixed(0)}% REGRET RISK`);
    if (fv.cortisol_impact > 2)  badges.push(`↑ CORTISOL +${fv.cortisol_impact.toFixed(1)}`);
    if (fv.bdnf_effect < 0)      badges.push(`↓ BDNF ${fv.bdnf_effect.toFixed(1)}`);
    if (fv.discipline_signal < -2) badges.push(`↓ DISCIPLINE`);
    if (!badges.length) badges.push("↓ TRAJECTORY NEGATIVE");
  } else {
    if (fv.bdnf_effect > 2)        badges.push(`↑ BDNF +${fv.bdnf_effect.toFixed(1)}`);
    if (fv.discipline_signal > 2)  badges.push(`↑ DISCIPLINE +${fv.discipline_signal.toFixed(1)}`);
    if (fv.sleep_quality_effect > 1) badges.push(`↑ SLEEP QUALITY`);
    if (scores.trajectory > 55)    badges.push(`↑ OUTLOOK ${scores.trajectory.toFixed(0)}/100`);
    if (!badges.length) badges.push("↑ COMPOUND GROWTH");
  }
  return badges.map(b => `<span class="card-stat-badge">${b}</span>`).join("");
}

/* ── TRAJECTORY CANVAS CHART ─────────────────── */
function renderTrajectoryChart(curve) {
  const old = document.getElementById("traj-chart-section");
  if (old) old.remove();

  const section = document.createElement("div");
  section.id = "traj-chart-section";
  section.style.cssText = "margin-bottom:1.25rem";
  section.innerHTML = `
    <div style="font-family:var(--pixel);font-size:0.45rem;color:var(--yellow);
                letter-spacing:0.1em;margin-bottom:0.75rem">◈ 30-DAY ML TRAJECTORY PROJECTION</div>
    <canvas id="traj-canvas" height="120"
            style="width:100%;border:1px solid var(--border);border-radius:4px;background:var(--panel)">
    </canvas>
  `;
  document.querySelector(".endings-grid").before(section);

  requestAnimationFrame(() => {
    const canvas = document.getElementById("traj-canvas");
    const ctx = canvas.getContext("2d");
    canvas.width = canvas.offsetWidth;
    const W = canvas.width, H = canvas.height;
    const pad = { top:12, right:16, bottom:20, left:36 };
    const pW = W - pad.left - pad.right;
    const pH = H - pad.top - pad.bottom;

    ctx.fillStyle = "#0d1526";
    ctx.fillRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = "rgba(255,255,255,0.04)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gy = pad.top + (i / 4) * pH;
      ctx.beginPath(); ctx.moveTo(pad.left, gy); ctx.lineTo(pad.left + pW, gy); ctx.stroke();
    }
    // 50% line
    ctx.strokeStyle = "rgba(240,208,64,0.12)";
    ctx.setLineDash([4, 4]);
    const b50 = pad.top + pH * 0.5;
    ctx.beginPath(); ctx.moveTo(pad.left, b50); ctx.lineTo(pad.left + pW, b50); ctx.stroke();
    ctx.setLineDash([]);

    const isBad = curve[29] < 45;
    const lc    = isBad ? "#ff3355" : "#00ffaa";
    const toX   = i => pad.left + (i / 29) * pW;
    const toY   = v => pad.top + pH - (v / 100) * pH;

    // Gradient fill
    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + pH);
    grad.addColorStop(0, isBad ? "rgba(255,51,85,0.25)" : "rgba(0,255,170,0.2)");
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(curve[0]));
    curve.forEach((v, i) => ctx.lineTo(toX(i), toY(v)));
    ctx.lineTo(toX(29), toY(0)); ctx.lineTo(toX(0), toY(0));
    ctx.fillStyle = grad; ctx.fill();

    // Line
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(curve[0]));
    curve.forEach((v, i) => ctx.lineTo(toX(i), toY(v)));
    ctx.strokeStyle = lc; ctx.lineWidth = 2;
    ctx.shadowColor = lc; ctx.shadowBlur = 6;
    ctx.stroke(); ctx.shadowBlur = 0;

    // Labels
    ctx.font = "9px 'Press Start 2P',monospace";
    ctx.fillStyle = "rgba(74,96,128,0.8)";
    ctx.textAlign = "center";
    [1,7,14,21,30].forEach(d => ctx.fillText(`D${d}`, toX(d-1), H - 4));
    ctx.textAlign = "right";
    [0,50,100].forEach(v => ctx.fillText(v, pad.left - 4, toY(v) + 3));

    // End dot
    ctx.beginPath();
    ctx.arc(toX(29), toY(curve[29]), 4, 0, Math.PI*2);
    ctx.fillStyle = lc; ctx.shadowColor = lc; ctx.shadowBlur = 10;
    ctx.fill(); ctx.shadowBlur = 0;
  });
}

/* ══════════════════════════════════════════════
   CHOICES + COMMIT
══════════════════════════════════════════════ */
document.getElementById("choose-bad").addEventListener("click", () => {
  renderCommit("bad"); showScreen("commit");
});
document.getElementById("choose-good").addEventListener("click", () => {
  renderCommit("good"); showScreen("commit");
});
document.getElementById("results-back-btn").addEventListener("click", () => showScreen("log"));

function renderCommit(choice) {
  const wrap   = document.getElementById("commit-wrap");
  const xp     = lastResult?.xp_total ?? 0;
  const regret = lastResult?.scores?.regret_risk ?? 0;

  if (choice === "bad") {
    wrap.innerHTML = `
      <span class="commit-icon-big">💀</span>
      <h2 class="commit-title bad">PATH OF REGRET<br>CONFIRMED</h2>
      <p class="commit-msg">
        Regret probability: <strong style="color:var(--bad)">${regret.toFixed(0)}%</strong><br>
        Net XP today: <strong style="color:var(--bad)">${xp >= 0 ? "+" : ""}${xp}</strong><br><br>
        Awareness doesn't change the model. Your behavior does. Come back tomorrow.
      </p>
      <div class="commit-action-box">⚠ TRAJECTORY UNCHANGED → check in tomorrow</div>
      <button class="restart-link" id="restart-btn">◀ SIMULATE ANOTHER DAY</button>
    `;
  } else {
    const alt = lastResult?.good_ending?.alt?.replace("→ ", "") || "Take one positive action tomorrow.";
    wrap.innerHTML = `
      <span class="commit-icon-big">⚡</span>
      <h2 class="commit-title good">TIMELINE FORK<br>INITIATED</h2>
      <p class="commit-msg">
        The ML model projects a measurably different 30-day trajectory
        if you act on this tomorrow. One action. That's where compounding starts.
      </p>
      <div class="commit-action-box">→ ${alt}</div>
      <p class="commit-msg" style="font-size:0.8rem;margin-top:1rem">
        Set a reminder. Future you is watching what present you decides right now.
      </p>
      <button class="restart-link" id="restart-btn">◀ LOG ANOTHER DAY</button>
    `;
  }
  document.getElementById("restart-btn").addEventListener("click", resetApp);
}

function resetApp() {
  selectedActions = [];
  activeCategory  = "ALL";
  renderCategoryTabs();
  renderActionGrid();
  renderTags();
  updateXPBar();
  updateSimBtn();
  const old = document.getElementById("traj-chart-section");
  if (old) old.remove();
  document.getElementById("stats-grid").innerHTML = "";
  showScreen("log");
}

/* ── BOOT ──────────────────────────────────────── */
init();
updateXPBar();
