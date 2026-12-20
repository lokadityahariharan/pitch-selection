import { ZONES, batterZone, plan, stateValues, vertOf } from "./model.js";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const DEFAULTS = [["Tarik Skubal", "Aaron Judge"], ["Paul Skenes", "Shohei Ohtani"]];
const RESULT_LABEL = { ball: "Ball", called: "Called strike", whiff: "Whiff", foul: "Foul", in_play: "In play" };

const state = {
  core: null, players: null, pDoc: null, bDoc: null,
  balls: 0, strikes: 0, outs: 0, bases: { 1: false, 2: false, 3: false }, tto: 1,
  log: [], ended: null, selPt: null, picked: null,
};
const cache = new Map();

// ---------------------------------------------------------------- helpers
const fmt = (x, d = 1) => {
  const r = Number(x.toFixed(d));
  return (r > 0 ? "+" : r < 0 ? "−" : "") + Math.abs(r).toFixed(d);
};
const saved = (xrv) => -xrv * 100; // runs saved per 100 pitches (pitcher's view; + is good)
const pct = (x) => `${Math.round(x * 100)}%`;
const last = (name) => name.split(" ").slice(1).join(" ") || name;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const SPOT = {
  1: "up and in", 2: "up", 3: "up and away", 4: "inside", 5: "down the middle", 6: "away",
  7: "down and in", 8: "down", 9: "down and away",
  11: "up and in, off the plate", 12: "up and away, off the plate",
  13: "down and in, off the plate", 14: "down and away, off the plate",
};
const spot = (zone, stand) => SPOT[batterZone(zone, stand)];
const SHORT = {
  1: "up-in", 2: "up", 3: "up-away", 4: "in", 5: "middle", 6: "away", 7: "down-in", 8: "down", 9: "down-away",
  11: "chase up-in", 12: "chase up-away", 13: "chase down-in", 14: "chase down-away",
};
const short = (zone, stand) => SHORT[batterZone(zone, stand)];

async function getJSON(url) {
  if (!cache.has(url)) cache.set(url, fetch(url).then((r) => { if (!r.ok) throw new Error(url); return r.json(); }));
  return cache.get(url);
}

function stand() {
  const { pDoc, bDoc } = state;
  if (!bDoc) return "R";
  if (bDoc.bats === "S") return pDoc?.throws === "R" ? "L" : "R";
  return bDoc.bats;
}

function situation() {
  const s = stand();
  const prev = state.log.at(-1);
  return {
    stand: s, balls: state.balls, strikes: state.strikes, outs: state.outs, tto: state.tto,
    bases: [1, 2, 3].map((b) => (state.bases[b] ? "1" : "0")).join(""),
    prevPt: prev ? prev.pt : "none",
    prevVert: prev ? vertOf(prev.zone, s) : "none",
    prevCls: prev ? (prev.res === "in_play" ? "other" : prev.res) : "none",
  };
}

// ---------------------------------------------------------------- controls
function seg(id, get, set) {
  const el = $(id);
  const sync = () => el.querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.v === String(get()))));
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    set(b.dataset.v);
    sync();
    render();
  });
  sync();
  return sync;
}

const syncers = [];
function syncAll() { syncers.forEach((s) => s()); syncBases(); }

function syncBases() {
  document.querySelectorAll(".base").forEach((el) => {
    el.classList.toggle("on", state.bases[el.dataset.b]);
    el.setAttribute("aria-checked", String(state.bases[el.dataset.b]));
  });
}

function labelMaps(list, kind) {
  const count = {};
  list.forEach(([, name]) => (count[name] = (count[name] || 0) + 1));
  const byLabel = new Map(), byId = new Map();
  for (const [id, name, hand] of list) {
    const label = count[name] > 1 ? `${name} (${kind === "p" ? hand + "HP" : "bats " + hand}, #${id})` : name;
    byLabel.set(label.toLowerCase(), id);
    byId.set(id, label);
  }
  return { byLabel, byId };
}

function fillList(id, maps) {
  const dl = $(id);
  dl.replaceChildren(...[...maps.byId.values()].map((v) => Object.assign(document.createElement("option"), { value: v })));
}

async function choose(kind, id) {
  const doc = await getJSON(`data/${kind}/${id}.json`);
  if (kind === "p") state.pDoc = doc; else state.bDoc = doc;
  const maps = kind === "p" ? state.pMaps : state.bMaps;
  $(kind === "p" ? "pitcher" : "batter").value = maps.byId.get(id);
  state.selPt = null;
  state.picked = null;
}

function writeHash() {
  const bases = [1, 2, 3].map((b) => (state.bases[b] ? "1" : "0")).join("");
  history.replaceState(null, "", `#p=${state.pDoc?.id ?? ""}&b=${state.bDoc?.id ?? ""}&c=${state.balls}-${state.strikes}&o=${state.outs}&r=${bases}&t=${state.tto}`);
}

function readHash(hash) {
  const c = /^([0-3])-([0-2])$/.exec(hash.get("c") ?? "");
  if (c) { state.balls = +c[1]; state.strikes = +c[2]; }
  if (/^[0-2]$/.test(hash.get("o") ?? "")) state.outs = +hash.get("o");
  if (/^[01]{3}$/.test(hash.get("r") ?? "")) [1, 2, 3].forEach((b, i) => (state.bases[b] = hash.get("r")[i] === "1"));
  if (/^[1-3]$/.test(hash.get("t") ?? "")) state.tto = +hash.get("t");
}

function bindSearch(inputId, kind) {
  const input = $(inputId);
  const commit = async () => {
    const maps = kind === "p" ? state.pMaps : state.bMaps;
    const id = maps.byLabel.get(input.value.trim().toLowerCase());
    if (id == null) return;
    resetAtBat();
    await choose(kind, id);
    render();
  };
  input.addEventListener("change", commit);
  input.addEventListener("input", () => { if (state[kind === "p" ? "pMaps" : "bMaps"].byLabel.has(input.value.trim().toLowerCase())) commit(); });
  input.addEventListener("focus", () => input.select());
}

function resetAtBat() {
  state.balls = 0; state.strikes = 0; state.log = []; state.ended = null; state.picked = null;
  syncAll();
}

function logPitch(res) {
  const { picked } = state;
  if (!picked) return;
  state.log.push({ pt: picked.pt, zone: picked.zone, res });
  if (res === "ball") state.balls++;
  if (res === "called" || res === "whiff") state.strikes++;
  if (res === "foul") state.strikes = Math.min(state.strikes + 1, 2);
  if (state.balls >= 4) { state.ended = "Walk"; state.balls = 3; }
  else if (state.strikes >= 3) { state.ended = "Strikeout"; state.strikes = 2; }
  else if (res === "in_play") state.ended = "Ball in play";
  state.picked = null;
  state.selPt = null;
  syncAll();
  render();
}

// ---------------------------------------------------------------- render
function render() {
  const { core, pDoc, bDoc } = state;
  if (!core || !pDoc || !bDoc) return;
  writeHash();
  const sit = situation();
  const rows = plan(core, pDoc, bDoc, sit);
  const neutral = plan(core, pDoc, bDoc, sit, { withBatter: false });
  if (!state.selPt || !rows.some((r) => r.pitch.pt === state.selPt)) state.selPt = rows[0].pitch.pt;
  renderWho(sit);
  renderLog();
  renderCall(rows, sit);
  renderZone(rows, sit);
  renderTable(rows, sit);
  renderNotes(rows, neutral, sit);
}

function renderWho(sit) {
  const { pDoc, bDoc } = state;
  const hand = pDoc.throws === "R" ? "RHP" : "LHP";
  const bats = bDoc.bats === "S" ? `switch-hitter, batting ${sit.stand === "R" ? "right" : "left"}` : `bats ${bDoc.bats === "R" ? "right" : "left"}`;
  const ars = pDoc.arsenal.map((a) => `${a.name} ${pct(a.share)}`).join(", ");
  const thin = [!pDoc.modeled && last(pDoc.name), !bDoc.modeled && last(bDoc.name)].filter(Boolean);
  $("who").innerHTML =
    `<strong>${esc(pDoc.name)}</strong> (${hand}): ${esc(ars)}. <strong>${esc(bDoc.name)}</strong> ${bats}.` +
    (thin.length ? ` <span class="muted">${esc(thin.join(" and "))}: under 1,000 pitches, so league-average tendencies plus pitch shape.</span>` : "");
}

function renderLog() {
  const el = $("abLog");
  el.replaceChildren();
  if (!state.log.length) {
    el.append(Object.assign(document.createElement("span"), { className: "muted small", textContent: "First pitch. Tap a zone below to log pitches as the at-bat goes." }));
    return;
  }
  const s = stand();
  state.log.forEach((p, i) => {
    const name = state.core.pitchNames[p.pt];
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `${i + 1}. ${esc(name)} <span class="muted">${esc(spot(p.zone, s))} · ${RESULT_LABEL[p.res]}</span>`;
    el.append(chip);
  });
  const undo = Object.assign(document.createElement("button"), { className: "link-btn", textContent: "Undo" });
  undo.onclick = () => {
    const p = state.log.pop();
    state.ended = null;
    // replay the remaining pitches from 0-0
    state.balls = 0; state.strikes = 0;
    for (const q of state.log) {
      if (q.res === "ball") state.balls++;
      else if (q.res === "foul") state.strikes = Math.min(state.strikes + 1, 2);
      else if (q.res !== "in_play") state.strikes++;
    }
    state.selPt = p.pt;
    syncAll(); render();
  };
  const reset = Object.assign(document.createElement("button"), { className: "link-btn", textContent: "New at-bat" });
  reset.onclick = () => { resetAtBat(); render(); };
  el.append(undo, reset);
}

function basesText(b) {
  const on = [1, 2, 3].filter((i) => b[i - 1] === "1");
  if (!on.length) return "bases empty";
  if (on.length === 3) return "bases loaded";
  const ord = { 1: "first", 2: "second", 3: "third" };
  return "runner" + (on.length > 1 ? "s" : "") + " on " + on.map((i) => ord[i]).join(" and ");
}

function renderCall(rows, sit) {
  const el = $("call");
  const ctx = `${sit.balls}–${sit.strikes} count · ${sit.outs} out${sit.outs === 1 ? "" : "s"} · ${basesText(sit.bases)}`;
  if (state.ended) {
    el.innerHTML = `<p class="call-eyebrow">At-bat over</p><h2>${esc(state.ended)}</h2>
      <p><button class="link-btn" id="again">Start a new at-bat</button></p>`;
    $("again").onclick = () => { resetAtBat(); render(); };
    return;
  }
  const [top, next] = rows;
  const name = top.pitch.name.toLowerCase();
  const where = spot(top.best.zone, sit.stand);
  const gap = next ? saved(top.xrv) - saved(next.xrv) : 0;
  el.innerHTML = `
    <p class="call-eyebrow">${esc(ctx)}</p>
    <h2>Throw the <em>${esc(name)}</em>, ${esc(where)}</h2>
    <p>At ${esc(last(state.pDoc.name))}'s usual locations it's worth <strong class="${saved(top.xrv) >= 0 ? "good" : "bad"}">${fmt(saved(top.xrv))}</strong>
      runs saved per 100 pitches${next ? `, ${gap.toFixed(1)} more than the ${esc(next.pitch.name.toLowerCase())}` : ""}.
      Located ${esc(where)}, it's worth <strong class="${saved(top.best.xrv) >= 0 ? "good" : "bad"}">${fmt(saved(top.best.xrv))}</strong>.</p>`;
}

// zone geometry (catcher's view): inner 3×3 grid + four L-shaped outer quadrants
const X0 = 40, X1 = 320, Y0 = 20, Y1 = 320, IX0 = 100, IX1 = 260, IY0 = 80, IY1 = 260;
const CW = (IX1 - IX0) / 3, CH = (IY1 - IY0) / 3, MX = (X0 + X1) / 2, MY = (Y0 + Y1) / 2;
function zoneShape(z) {
  if (z <= 9) {
    const i = (z - 1) % 3, j = Math.floor((z - 1) / 3);
    const x = IX0 + i * CW, y = IY0 + j * CH;
    return { d: `M${x},${y}h${CW}v${CH}h${-CW}Z`, cx: x + CW / 2, cy: y + CH / 2 };
  }
  const left = z === 11 || z === 13, top = z === 11 || z === 12;
  const ox = left ? X0 : X1, oy = top ? Y0 : Y1, ix = left ? IX0 : IX1, iy = top ? IY0 : IY1;
  const d = `M${ox},${oy}H${MX}V${iy}H${ix}V${MY}H${ox}Z`;
  return { d, cx: (ox + (left ? IX0 : IX1)) / 2, cy: (oy + (top ? IY0 : IY1)) / 2 };
}

function fill(v, max) {
  const t = Math.max(-1, Math.min(1, v / max));
  const amt = Math.round(Math.abs(t) * 85);
  return `color-mix(in oklab, ${t >= 0 ? "var(--good)" : "var(--bad)"} ${amt}%, var(--mid))`;
}

function renderZone(rows, sit) {
  const svg = $("zone");
  const row = rows.find((r) => r.pitch.pt === state.selPt);
  const max = Math.max(2, ...rows.flatMap((r) => r.zones.map((z) => Math.abs(saved(z.xrv)))));
  $("zoneTitle").textContent = `${row.pitch.name} by location`;

  const pick = $("pitchPick");
  pick.replaceChildren(...rows.map((r) => {
    const b = Object.assign(document.createElement("button"), { textContent: r.pitch.pt, title: r.pitch.name });
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(r.pitch.pt === state.selPt));
    b.onclick = () => { state.selPt = r.pitch.pt; state.picked = null; render(); };
    return b;
  }));

  const kids = [svg.querySelector("title")];
  const el = (tag, attrs, text) => {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text != null) n.textContent = text;
    kids.push(n);
    return n;
  };
  row.zones.forEach((z, i) => {
    const s = zoneShape(z.zone);
    const v = saved(z.xrv);
    const cell = el("path", { d: s.d, class: "cell" + (state.picked?.zone === z.zone ? " picked" : ""), style: `fill:${fill(v, max)}`,
      tabindex: 0, role: "button", "aria-label": `${spot(z.zone, sit.stand)}: ${fmt(v)} runs saved per 100` });
    cell.addEventListener("click", () => pickZone(row.pitch, z.zone));
    cell.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickZone(row.pitch, z.zone); } });
    el("text", { x: s.cx, y: s.cy + 2, class: "v", style: "fill:var(--strong);paint-order:stroke;stroke:var(--surface);stroke-width:3px" }, fmt(v));
    el("text", { x: s.cx, y: s.cy + 18, class: "u", style: "fill:var(--strong)" }, pct(row.weights[i]));
  });
  el("rect", { x: IX0, y: IY0, width: IX1 - IX0, height: IY1 - IY0, class: "sz" });
  el("path", { d: zoneShape(row.best.zone).d, class: "best" });
  if (row.bestAny.zone !== row.best.zone) el("path", { d: zoneShape(row.bestAny.zone).d, class: "best-any" });
  el("path", { d: `M${MX - 50},352h100v10l-50,22l-50,-22Z`, class: "plate" });
  // a right-handed batter stands on the catcher's left
  const bx = sit.stand === "R" ? 18 : 342;
  el("text", { x: bx, y: MY, class: "tag", transform: `rotate(-90 ${bx} ${MY})` }, `${sit.stand}HB stands here`);
  el("text", { x: MX, y: 396, class: "tag" }, "Catcher's view");
  svg.replaceChildren(...kids);

  $("legend").innerHTML = `<span>Batter's edge</span><span class="ramp"></span><span>Pitcher's edge</span>
    <span class="legend-note">Big number: runs saved per 100 pitches. Small: how often ${esc(last(state.pDoc.name))} puts this pitch there in this count.
    Dashed: best spot among zones ${esc(last(state.pDoc.name))} reaches at least 5% of the time${row.bestAny.zone !== row.best.zone ? "; dotted: best zone overall" : ""}.</span>`;
}

function pickZone(pitch, zone) {
  if (state.ended) return;
  state.picked = { pt: pitch.pt, zone };
  $("logger").hidden = false;
  $("loggerTitle").textContent = `Log: ${pitch.name}, ${spot(zone, stand())}`;
  render();
}

function renderTable(rows, sit) {
  const ci = state.core.counts.indexOf(`${sit.balls}-${sit.strikes}`);
  const n = rows[0]?.usageN ?? 0;
  $("tableCaption").textContent =
    `Runs saved per 100 pitches at ${last(state.pDoc.name)}'s usual locations for this count (positive is good for the pitcher). ` +
    `“Used” is how often ${last(state.pDoc.name)} actually threw it to ${sit.stand}HB in ${sit.balls}–${sit.strikes} counts` +
    (n ? ` (${n} pitches, 2025–26).` : ".");
  const head = `<thead><tr><th>Pitch</th><th>Saved / 100</th><th>Best spot</th><th>Whiff</th><th>Ball</th><th>In play</th><th>Used</th></tr></thead>`;
  const body = rows.map((r, i) => {
    const v = saved(r.xrv), b = saved(r.best.xrv);
    const velo = r.pitch.stuff.velo ? `${r.pitch.stuff.velo} mph` : "";
    return `<tr data-pt="${r.pitch.pt}" class="${i === 0 ? "top" : ""} ${r.pitch.pt === state.selPt ? "sel" : ""}">
      <th>${esc(r.pitch.name)}<span class="sub">${velo}</span></th>
      <td class="rv ${v >= 0 ? "good" : "bad"}">${fmt(v)}</td>
      <td>${fmt(b)}<span class="sub">${esc(short(r.best.zone, sit.stand))}</span></td>
      <td>${pct(r.p[2])}</td><td>${pct(r.p[0] + r.p[4])}</td><td>${pct(r.p.slice(5).reduce((a, x) => a + x, 0))}</td>
      <td>${n ? pct(r.usage) : "–"}</td></tr>`;
  }).join("");
  const t = $("rank");
  t.innerHTML = head + `<tbody>${body}</tbody>`;
  t.querySelectorAll("tbody tr").forEach((tr) => (tr.onclick = () => { state.selPt = tr.dataset.pt; state.picked = null; render(); }));

  const r = rows.find((x) => x.pitch.pt === state.selPt);
  const parts = [
    ["Whiff", r.p[2], "var(--good)", 100], ["Called strike", r.p[1], "var(--good)", 75], ["Foul", r.p[3], "var(--good)", 45],
    ["Out in play", r.p[5], "var(--good)", 25], ["Ball", r.p[0], "var(--bad)", 30], ["HBP", r.p[4], "var(--bad)", 45],
    ["Single", r.p[6], "var(--bad)", 60], ["Extra-base hit", r.p[7], "var(--bad)", 80], ["Home run", r.p[8], "var(--bad)", 100],
  ];
  const col = (c, a) => `color-mix(in oklab, ${c} ${a}%, var(--surface-2))`;
  const vals = stateValues(state.core, sit);
  $("outcomes").innerHTML = `<h3>${esc(r.pitch.name)}: what happens next</h3>
    <div class="bar" role="img" aria-label="Outcome probabilities">${parts.map(([l, p, c, a]) => `<span title="${l} ${(p * 100).toFixed(1)}%" style="width:${p * 100}%;background:${col(c, a)}"></span>`).join("")}</div>
    <div class="bar-key">${parts.map(([l, p, c, a]) => `<span><i style="background:${col(c, a)}"></i>${l} ${(p * 100).toFixed(1)}%</span>`).join("")}</div>
    <p class="muted small">At ${sit.balls}–${sit.strikes} with ${esc(basesText(sit.bases))} and ${sit.outs} out${sit.outs === 1 ? "" : "s"}, a called strike saves the pitcher ${(-vals[1]).toFixed(3)} runs, a ball costs ${vals[0].toFixed(3)}, and a home run costs ${vals[8].toFixed(2)}.</p>`;
}

function renderNotes(rows, neutral, sit) {
  const { pDoc, bDoc } = state;
  const P = last(pDoc.name), B = last(bDoc.name);
  const notes = [];
  // batter vs this arsenal
  const edge = rows.map((r) => {
    const n = neutral.find((x) => x.pitch.pt === r.pitch.pt);
    return { r, d: saved(r.xrv) - saved(n.xrv) };
  }).sort((a, b) => b.d - a.d);
  if (bDoc.modeled) {
    const best = edge[0], worst = edge.at(-1);
    if (best.d > 0.2) notes.push(`<strong>${esc(B)} struggles with the ${esc(best.r.pitch.name.toLowerCase())}:</strong> it saves ${best.d.toFixed(1)} more runs per 100 against ${esc(B)} than against an average hitter.`);
    if (worst.d < -0.2) notes.push(`<strong>${esc(B)} handles the ${esc(worst.r.pitch.name.toLowerCase())}:</strong> ${Math.abs(worst.d).toFixed(1)} fewer runs saved per 100 than against an average hitter.`);
    if (best.d <= 0.2 && worst.d >= -0.2) notes.push(`<strong>${esc(B)} plays this arsenal about like an average hitter</strong> in this count.`);
  } else {
    notes.push(`<strong>${esc(B)}</strong> has under 1,000 charted pitches, so the engine treats them as an average ${sit.stand}-handed hitter.`);
  }
  // habit vs model
  const used = [...rows].sort((a, b) => b.usage - a.usage)[0];
  if (used.usageN >= 25 && used.pitch.pt !== rows[0].pitch.pt) {
    const gap = saved(rows[0].xrv) - saved(used.xrv);
    notes.push(`<strong>Habit check:</strong> in ${sit.balls}–${sit.strikes} counts to ${sit.stand}HB, ${esc(P)} goes to the ${esc(used.pitch.name.toLowerCase())} most (${pct(used.usage)}). The model prefers the ${esc(rows[0].pitch.name.toLowerCase())} by ${gap.toFixed(1)} runs per 100.`);
  } else if (used.usageN >= 25) {
    notes.push(`<strong>Habit check:</strong> the model agrees with ${esc(P)}'s own choice here. The ${esc(used.pitch.name.toLowerCase())} is already the most-used pitch in ${sit.balls}–${sit.strikes} counts to ${sit.stand}HB (${pct(used.usage)}).`);
  }
  // sequencing
  if (state.log.length) {
    const fresh = plan(state.core, pDoc, bDoc, { ...sit, prevPt: "none", prevVert: "none", prevCls: "none" });
    // Shift of each pitch relative to the arsenal's average shift: "none" is never seen mid-count,
    // so only the differences between pitches are meaningful.
    const raw = rows.map((r) => ({ r, d: saved(r.xrv) - saved(fresh.find((x) => x.pitch.pt === r.pitch.pt).xrv) }));
    const avg = raw.reduce((a, x) => a + x.d, 0) / raw.length;
    const shifts = raw.map((x) => ({ ...x, d: x.d - avg })).sort((a, b) => b.d - a.d);
    const prev = state.log.at(-1);
    const up = shifts[0], down = shifts.at(-1);
    if (up.d - down.d >= 0.1) {
      notes.push(`<strong>Sequencing:</strong> after the ${esc(state.core.pitchNames[prev.pt].toLowerCase())} ${esc(spot(prev.zone, sit.stand))} (${RESULT_LABEL[prev.res].toLowerCase()}), the ${esc(up.r.pitch.name.toLowerCase())} gains the most (${fmt(up.d)} runs per 100 relative to the rest of the arsenal) and the ${esc(down.r.pitch.name.toLowerCase())} loses the most (${fmt(down.d)}).`);
    }
  }
  // the spread
  const spread = saved(rows[0].xrv) - saved(rows.at(-1).xrv);
  notes.push(`<strong>How much the choice matters:</strong> ${spread.toFixed(1)} runs per 100 pitches between the best and worst pitch here. Over a 100-pitch start, that's the size of the edge from picking well every time.`);
  $("notes").innerHTML = notes.map((n) => `<li>${n}</li>`).join("");
}

function renderEval() {
  const e = state.core.eval;
  if (e?.result?.model == null) return;
  $("evalCaption").textContent = `Trained on ${e.train}, tested on ${e.n_test.toLocaleString()} pitches from ${e.test}.`;
  const rows = [
    ["This model", "model"],
    ["Without previous-pitch features", "model_without_sequencing"],
    ["Pitch × zone × count × hands table", "pitch_zone_count_hands"],
    ["Pitch × zone × count table", "pitch_zone_count"],
    ["Count only", "count"],
  ];
  const minR = Math.min(...rows.map(([, k]) => e.result[k])), minC = Math.min(...rows.map(([, k]) => e.contact[k]));
  $("evalTable").innerHTML = `<thead><tr><th></th><th>Result</th><th>Contact</th></tr></thead><tbody>` +
    rows.map(([l, k]) => `<tr><th>${l}</th><td class="${e.result[k] === minR ? "best" : ""}">${e.result[k].toFixed(4)}</td><td class="${e.contact[k] === minC ? "best" : ""}">${e.contact[k].toFixed(4)}</td></tr>`).join("") +
    `</tbody>`;
}

// ---------------------------------------------------------------- boot
async function main() {
  try {
    const [core, players] = await Promise.all([getJSON("data/model.json"), getJSON("data/players.json")]);
    Object.assign(state, { core, players });
  } catch {
    $("call").innerHTML = `<p class="call-eyebrow">Couldn't load the model. Serve this folder over HTTP (see README).</p>`;
    return;
  }
  $("nPitches").textContent = `${(state.core.n_pitches / 1e6).toFixed(2)} million`;
  state.pMaps = labelMaps(state.players.pitchers, "p");
  state.bMaps = labelMaps(state.players.batters, "b");
  fillList("pitcherList", state.pMaps);
  fillList("batterList", state.bMaps);
  bindSearch("pitcher", "p");
  bindSearch("batter", "b");

  syncers.push(
    seg("balls", () => state.balls, (v) => { state.balls = +v; state.ended = null; }),
    seg("strikes", () => state.strikes, (v) => { state.strikes = +v; state.ended = null; }),
    seg("outs", () => state.outs, (v) => (state.outs = +v)),
    seg("tto", () => state.tto, (v) => (state.tto = +v)),
  );
  document.querySelectorAll(".base").forEach((el) => {
    const toggle = () => { state.bases[el.dataset.b] = !state.bases[el.dataset.b]; syncBases(); render(); };
    el.addEventListener("click", toggle);
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
  });
  syncBases();
  $("logger").addEventListener("click", (e) => {
    const r = e.target.closest("button")?.dataset.r;
    if (!r) return;
    $("logger").hidden = true;
    if (r === "cancel") { state.picked = null; render(); } else logPitch(r);
  });

  const find = (maps, name) => maps.byLabel.get(name.toLowerCase());
  const hash = new URLSearchParams(location.hash.slice(1));
  readHash(hash);
  syncAll();
  let p = +hash.get("p") || null, b = +hash.get("b") || null;
  if (!state.pMaps.byId.has(p) || !state.bMaps.byId.has(b)) {
    const pair = DEFAULTS.find(([pn, bn]) => find(state.pMaps, pn) && find(state.bMaps, bn));
    p = pair ? find(state.pMaps, pair[0]) : state.players.pitchers[0][0];
    b = pair ? find(state.bMaps, pair[1]) : state.players.batters[0][0];
  }
  await Promise.all([choose("p", p), choose("b", b)]);
  renderEval();
  render();
}

main();
