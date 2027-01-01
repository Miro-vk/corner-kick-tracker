"use strict";
const $ = q => document.querySelector(q), $$ = q => [...document.querySelectorAll(q)];
const cv = $("#cv"), g = cv.getContext("2d"), bd = $("#bd");
const COL = {A: "#f26b21", B: "#1f4fd8", other: "#7b8794"};
const NAMES = {box_goal: "penalty box at the goal line", box: "penalty box corner", six_goal: "six-yard box at the goal line",
  six: "six-yard box corner", post: "goalpost base", d: "where the D meets the box"};
const nm = k => k === "spot" ? "penalty spot" : `${k.endsWith("L") ? "left" : "right"} ${NAMES[k.slice(0, -2)]}`;

let marks = {}, lines = [], file = null, still = null;      // still: the kick frame (or the screenshot)
let clip = null;                                            // clip: {id, fps, seconds, times}, a time for every frame
let mode = "free", cur = "box_L", clicks = {}, fit = null, maps = [];
let players = [], sel = -1, ball = null, detected = [], openId = "";
let auto = null, seen = [], unsure = [], kickSet = false;      // auto: the mapping found without help. seen: the ball in the footage
let kick = 0, contact = 2, finish = 2, tracked = 2, endSet = false;   // finish: play is over. tracked: how far the players were followed
let now = 0, playing = false, busy = false;
let hot = null;                                             // the player whose row in the space chart is pointed at
let view = {x: 0, y: 0, s: 1}, drag = null, shown = null;   // shown: the clip's frame on screen, with its own time in .t

/* ---------- small helpers ---------- */
function say(t, err) { $("#msg").textContent = t; $("#msg").className = err ? "err" : ""; }
async function api(u, o) {
  const r = await fetch(u, o);
  if (!r.ok) { let d; try { d = (await r.json()).detail; } catch {} throw Error(typeof d === "string" ? d : "Something went wrong. Check the terminal for details."); }
  return r;
}
const post = (u, b) => api(u, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(b)});
function ap(M, x, y) {
  const w = M[2][0] * x + M[2][1] * y + M[2][2];
  return w > 1e-9 ? [(M[0][0] * x + M[0][1] * y + M[0][2]) / w, (M[1][0] * x + M[1][1] * y + M[1][2]) / w] : null;
}
const length = () => Math.max(contact - kick, .3);
const tau = () => now - kick;                               // seconds since the kick
const atKick = () => Math.abs(tau()) < .02;

/* ---------- where everything is at a moment ---------- */
const whole = p => p.after?.length ? p.path.concat(p.after) : p.path || [];   // the run up to the first touch, and on until play ends
function where(p, s) {
  if (s <= 0) return {x: p.x, y: p.y, on: true};
  if (p.path && p.path.length > 1) {
    const a = s > p.path[p.path.length - 1][0] ? whole(p) : p.path;
    if (s <= a[0][0]) return {x: a[0][1], y: a[0][2], on: a[0][0] < .3 || s > a[0][0] - .2};
    for (let i = 1; i < a.length; i++) if (s <= a[i][0]) {
      const k = (s - a[i - 1][0]) / (a[i][0] - a[i - 1][0]);
      return {x: a[i - 1][1] + k * (a[i][1] - a[i - 1][1]), y: a[i - 1][2] + k * (a[i][2] - a[i - 1][2]), on: true};
    }
    const e = a[a.length - 1];
    return {x: e[1], y: e[2], on: s < e[0] + .45};
  }
  if (!p.end) return {x: p.x, y: p.y, on: true};
  const k = Math.min(1, s / length()), e = k * k * (3 - 2 * k); // drawn runs: ease in and out
  return {x: p.x + e * (p.end.x - p.x), y: p.y + e * (p.end.y - p.y), on: true};
}
function ballAt(s) {
  if (!ball) return null;
  const k = Math.max(0, Math.min(1, s / length())), y0 = $("#side").value === "L" ? -34 : 34;
  return {x: k * ball.x, y: y0 + k * (ball.y - y0), k};
}
function camera(s) {                                         // where the camera pointed, s seconds after the kick
  if (!fit) return null;
  if (Math.abs(s) < .02 || !clip) return fit.G;
  if (!maps.length || s < maps[0].t - .1 || s > maps[maps.length - 1].t + .1) return null;
  let i = maps.findIndex(m => m.t >= s); if (i < 0) i = maps.length - 1;
  if (i === 0) return maps[0].G;
  const a = maps[i - 1], b = maps[i], k = Math.min(1, (s - a.t) / (b.t - a.t));
  return a.G.map((r, y) => r.map((v, x) => v + k * (b.G[y][x] - v)));
}

/* ---------- the footage ---------- */
function source() {
  return !clip || (atKick() && still) ? still : shown || still;
}
const size = () => still ? [still.naturalWidth, still.naturalHeight] : [1280, 720];
const scr = ([u, v]) => [(u - view.x) * view.s, (v - view.y) * view.s];
function resetView() {
  const [w, h] = size();
  cv.width = 1280; cv.height = 720;
  const s = Math.min(1280 / w, 720 / h);
  view = {s, min: s, x: (w - 1280 / s) / 2, y: (h - 720 / s) / 2}; draw();
}
function clampView() {
  const [w, h] = size(), vw = 1280 / view.s, vh = 720 / view.s;
  view.x = vw >= w ? (w - vw) / 2 : Math.max(0, Math.min(view.x, w - vw));
  view.y = vh >= h ? (h - vh) / 2 : Math.max(0, Math.min(view.y, h - vh));
}
function zoom(k, cx = 640, cy = 360) {
  if (!still) return;
  const u = view.x + cx / view.s, v = view.y + cy / view.s;
  view.s = Math.min(12, Math.max(view.min, view.s * k)); view.x = u - cx / view.s; view.y = v - cy / view.s; clampView(); draw();
}
function dot(p, c, r, hi) {
  g.beginPath(); g.arc(p[0], p[1], r, 0, 7); g.fillStyle = c; g.fill();
  g.lineWidth = hi ? 4 : 2; g.strokeStyle = hi ? "#ffd23f" : "#fff"; g.stroke();
}
function stroke(G, pts, c, w) {
  g.beginPath(); let pen = false;
  for (const [x, y] of pts) { const q = ap(G, x, y); if (!q) { pen = false; continue; } const s = scr(q); pen ? g.lineTo(...s) : g.moveTo(...s); pen = true; }
  g.strokeStyle = c; g.lineWidth = w; g.stroke();
}
function drawFrame() {
  g.fillStyle = "#0d1726"; g.fillRect(0, 0, cv.width, cv.height);
  const im = source(); if (!im) return;
  const [w, h] = size(); g.drawImage(im, ...scr([0, 0]), w * view.s, h * view.s);
  // Everything below uses the time of the picture on screen, so the dots can never run ahead of the players.
  const s = clip ? (im.t ?? kick) - kick : Math.max(0, tau()), G = camera(s);
  if (mode === "mark") {
    if (G) for (const l of dense) stroke(G, l, "rgba(255,210,63,.8)", 1.6);
    if (atKick()) for (const k in clicks) dot(scr(clicks[k]), "#f26b21", 6, k === cur);
    return;
  }
  if (!G || s < -.02 || (mode === "free" && !dots) || (clip && s > finish - kick + .05)) return;
  if (s > .02 || mode === "run") players.forEach(p => stroke(G, trail(p, s > .02 ? s : length(), s > .02 ? s - .6 : 0), COL[p.team], 3));
  players.forEach((p, i) => { const q = where(p, s); if (!q.on) return; const a = ap(G, q.x, q.y); if (a) dot(scr(a), COL[p.team], 7, i === sel); });
  const b = s > .02 && seen.find(q => Math.abs(q[0] - s) < .03);
  if (b) { g.beginPath(); g.arc(...scr([b[1], b[2]]), 11, 0, 7); g.lineWidth = 2.5; g.strokeStyle = "#ffd23f"; g.stroke(); }
  if (ball && Math.abs(s) < .02 && mode === "ball") { const b = ap(G, ball.x, ball.y); if (b) dot(scr(b), "#fff", 7, true); }
}
function trail(p, s, from = 0) {                             // the run between two moments
  const a = where(p, Math.max(0, from)), e = where(p, s);
  if (!e.on && from > 0) return [];
  if (p.path && p.path.length > 1) return [[a.x, a.y], ...whole(p).filter(q => q[0] > from && q[0] <= s).map(q => [q[1], q[2]]), [e.x, e.y]];
  return p.end ? [[a.x, a.y], [e.x, e.y]] : [];
}
let dots = true;                                             // show the players on the footage
let dense = [];                                              // pitch lines, finely cut so perspective bends them right

/* ---------- the board ---------- */
const NS = "http://www.w3.org/2000/svg";
const el = (n, a, kids = []) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); e.append(...kids); return e; };
const poly = pts => pts.map(p => `${p[1].toFixed(2)},${p[0].toFixed(2)}`).join(" ");
function drawBoard() {
  const keep = document.activeElement?.closest?.("#bd g[tabindex]")?.dataset.id;
  const out = [], s = Math.min(Math.max(0, tau()), Math.max(finish - kick, length()));   // after play ends the board keeps the last positions
  for (const l of lines) out.push(el("polyline", {class: "ln", points: poly(l)}));
  out.push(el("rect", {class: "ln", x: -3.66, y: -2.2, width: 7.32, height: 2.2}), el("circle", {cx: 0, cy: 11, r: .22, fill: "#8b98a8"}));
  if (mode === "mark") {
    for (const k in marks) {
      const [x, y] = marks[k], on = k === cur, set = k in clicks;
      out.push(el("g", {tabindex: 0, role: "button", "data-id": "m:" + k, "aria-label": nm(k) + (set ? ", placed" : ""), "aria-pressed": on},
        [el("circle", {class: "hit", cx: y, cy: x, r: 1.7}), el("circle", {class: "ring", cx: y, cy: x, r: 1.35}),
         el("circle", {cx: y, cy: x, r: on ? 1 : .75, fill: set ? "#f26b21" : "#fff", stroke: on ? "#101b2d" : set ? "#fff" : "#7b8794", "stroke-width": on ? .35 : .2})]));
    }
  } else {
    const free = mode === "free" && players.length && !playing && Math.abs(s - length()) < .05 ? gaps().filter(isFree) : [];
    for (const {a, b, d} of free) {                          // drawn to scale: no defender stands inside the circle
      out.push(el("circle", {class: "room", cx: a.y, cy: a.x, r: d, fill: COL[a.p.team], stroke: COL[a.p.team]}));
      out.push(el("line", {class: "gap", x1: a.y, y1: a.x, x2: b.y, y2: b.x}));
    }
    const b = s < length() + .1 ? ballAt(s) : null;          // nobody knows where it went after the first touch
    if (b) {
      const y0 = $("#side").value === "L" ? -34 : 34, end = s > 0 ? b : ball;
      out.push(el("line", {x1: y0, y1: 0, x2: end.y, y2: end.x, stroke: "#101b2d", "stroke-width": .18, "stroke-dasharray": ".8 .6"}));
      if (s > 0) out.push(el("circle", {cx: b.y, cy: b.x, r: .55 + .5 * Math.sin(Math.PI * b.k), fill: "#fff", stroke: "#101b2d", "stroke-width": .2}));
      else out.push(el("path", {d: `M${ball.y - .6} ${ball.x - .6}l1.2 1.2m0 -1.2l-1.2 1.2`, stroke: "#101b2d", "stroke-width": .3}));
    }
    players.forEach(p => {
      const t = trail(p, s > 0 ? s : length(), s > length() + .05 ? s - 1.5 : 0);
      if (t.length > 1) out.push(el("polyline", {points: poly(t), fill: "none", stroke: COL[p.team], "stroke-width": .42, "stroke-opacity": s > 0 ? .9 : .75, "stroke-linecap": "round", "stroke-linejoin": "round"}));
      if (s <= 0 && t.length > 1) { const e = t[t.length - 1]; out.push(el("circle", {cx: e[1], cy: e[0], r: .42, fill: COL[p.team]})); }
    });
    players.forEach((p, i) => {
      const q = where(p, s); if (!q.on) return;
      const kids = [el("circle", {class: "hit", cx: q.y, cy: q.x, r: 1.3}), el("circle", {class: "ring", cx: q.y, cy: q.x, r: 1.35}),
        el("circle", {cx: q.y, cy: q.x, r: .86, fill: COL[p.team], stroke: i === sel ? "#101b2d" : "#fff", "stroke-width": i === sel ? .36 : .2})];
      if (p.label) { const t = el("text", {x: q.y, y: q.x + 2.2}); t.textContent = p.label; kids.push(t); }
      out.push(el("g", {tabindex: 0, role: "button", class: p === hot ? "hot" : "", "data-id": "p:" + i, "aria-pressed": i === sel,
        "aria-label": `${p.label || "Player"}, ${p.team === "other" ? "keeper or ref" : "team " + p.team}. Arrow keys move.`}, kids));
    });
    for (const {a, d} of free) { const t = el("text", {class: "gapt", x: a.y, y: a.x - 1.4}); t.textContent = `${d.toFixed(1)} m`; out.push(t); }   // last, so no player covers a number
  }
  bd.replaceChildren(...out);
  if (keep) bd.querySelector(`[data-id="${keep}"]`)?.focus({preventScroll: true});
}
let queued = false;
function draw() { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; drawFrame(); drawBoard(); }); }

/* ---------- the result: who had space when the ball arrived ---------- */
const FREE = 2.5;                                             // metres. Positions can be half a metre out, so smaller gaps mean little
const JOG = 4;                                                // metres a second a defender may cover while lost from view
function nearest(a, s) {                                      // the closest defender to a place, s seconds after the kick
  let best = null, sure = true;
  const def = players.filter(q => q.team !== $("#att").value && q.team !== "other").map(p => ({p, ...where(p, s)}));
  for (const q of def) if (q.on) { const d = Math.hypot(q.x - a.x, q.y - a.y); if (!best || d < best.d) best = {b: q, d}; }
  // Space only counts if nobody who was lost from view could have been inside it.
  if (best && best.d >= FREE) for (const q of def) if (!q.on) {
    const t = q.p.path, gone = Math.max(t[0][0] - s, s - t[t.length - 1][0]);
    if (Math.hypot(q.x - a.x, q.y - a.y) - JOG * gone < FREE) sure = false;
  }
  return best && {...best, sure};
}
function gaps() {
  if (!players.some(p => p.end)) return [];                   // a screenshot has no runs, so nobody's place at the first touch is known
  const at = $("#att").value, now = players.map(p => ({p, ...where(p, length())})).filter(q => q.on);
  return now.filter(q => q.p.team === at && !q.p.taker && q.x < 20 && Math.abs(q.y) < 21).map(a => ({a, ...nearest(a, length())})).filter(q => q.b)
    .sort((p, q) => (q.d >= FREE) - (p.d >= FREE) || Math.hypot(p.a.x, p.a.y) - Math.hypot(q.a.x, q.a.y));
}
const isFree = q => q.d >= FREE && q.sure;
/* The same distance at every moment from the kick to the first touch: [{s, d}]. d is null where it can't be known. */
const STEPS = 50;
function history(p) {
  const L = length();
  if (!(p.path?.length > 1)) return [];                       // a run drawn by hand has a start and an end, but nobody saw the middle
  const drawn = players.some(q => q.team !== p.team && q.team !== "other" && !(q.path?.length > 1));
  return Array.from({length: STEPS + 1}, (_, i) => {
    const s = Math.max(.001, L * i / STEPS), a = where(p, s), n = a.on && nearest(a, s);
    return {s, d: n && n.sure && (!drawn || i === STEPS || n.d < FREE) ? n.d : null};
  });
}
function story(h) {                                           // that history in a few words
  if (!h.length) return "";
  const end = h[h.length - 1], L = end.s;
  if (end.d === null) return "Not sure: a defender close by was lost";
  // Walk back from the first touch to the last real change. Anything under 0.15 s is wobble, not a change.
  const free = end.d >= FREE; let k = h.length - 1;
  for (let i = k; i >= 0 && h[i].d !== null; i--) if ((h[i].d >= FREE) === free) { if (h[k].s - h[i].s < .15 || k - i === 1) k = i; else break; }
  const from = h[k].s, blind = k > 0 && h[k - 1].d === null, t = (L - from).toFixed(1);
  if (k === 0) return free ? "Free the whole time" : "Never free";
  if (L - from < .15) return free ? "Free only as the ball arrived" : "Free until just before the touch";
  if (blind) return free ? `Free for at least the last ${t} s` : `Not free in the last ${t} s`;
  return free ? `Free for the last ${t} s` : `Free until ${t} s before the touch`;
}
let spaces = [], focus = null, chart = null;                  // what the line chart shows, whose line is picked out, and its scales
function drawSpace(at = null) {
  const svg = $("#line"), W = svg.clientWidth, H = 190;
  $("#over").hidden = !spaces.length; if (!spaces.length) return;
  if (!svg.clientWidth) return;
  const L = length(), top = Math.min(10, Math.max(5, Math.ceil(Math.max(...spaces.flatMap(q => q.h.map(v => v.d || 0)))))), l = 42, r = 52, t = 10, b = 24;
  const x = s => l + (W - l - r) * s / L, y = d => t + (H - t - b) * (1 - Math.min(d, top) / top), word = (str, a) => { const e = el("text", a); e.textContent = str; return e; };
  chart = {x, y, L, l, r, W};
  const who = spaces.find(q => q.p === hot) || spaces.find(q => q.p === focus) || [...spaces].sort((p, q) => (last(q) >= FREE) - (last(p) >= FREE) || p.out - q.out)[0], out = [], c = COL[$("#att").value];
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  for (const d of [0, 5, 10].filter(d => d <= top)) out.push(el("line", {class: "grid", x1: l, x2: W - r, y1: y(d), y2: y(d)}), word(`${d} m`, {x: l - 7, y: y(d) + 4, "text-anchor": "end"}));
  out.push(el("line", {class: "limit", x1: l, x2: W - r, y1: y(FREE), y2: y(FREE)}), word("2.5 m", {x: l - 7, y: y(FREE) + 4, "text-anchor": "end"}));
  out.push(word("Kick", {x: l, y: H - 6}), word("First touch", {x: W - r, y: H - 6, "text-anchor": "end"}));
  out.push(el("line", {id: "head", class: "head", y1: t, y2: H - b}));
  const path = h => { let pen = false; return h.map(v => { if (v.d === null) { pen = false; return ""; } const s = `${pen ? "L" : "M"}${x(v.s).toFixed(1)} ${y(v.d).toFixed(1)}`; pen = true; return s; }).join(""); };
  for (const q of [...spaces.filter(q => q !== who), who]) out.push(el("path", {d: path(q.h), fill: "none", stroke: c, "stroke-width": q === who ? 2.5 : 1.5, "stroke-opacity": q === who ? 1 : .3, "stroke-linejoin": "round", "stroke-linecap": "round"}));
  const tip = [...who.h].reverse().find(v => v.d !== null);
  if (tip) out.push(el("circle", {cx: x(tip.s), cy: y(tip.d), r: 4.5, fill: c, stroke: "#fff", "stroke-width": 2}), word(`${tip.d.toFixed(1)} m`, {class: "now", x: x(tip.s) + 9, y: y(tip.d) + 5}));
  const v = at && who.h[Math.round(at.s / L * STEPS)];
  if (v) { out.push(el("line", {class: "cross", x1: x(v.s), x2: x(v.s), y1: t, y2: H - b})); if (v.d !== null) out.push(el("circle", {cx: x(v.s), cy: y(v.d), r: 4.5, fill: "#fff", stroke: c, "stroke-width": 2.5})); }
  svg.replaceChildren(...out); head();
  $("#overtext").textContent = v ? `${who.name}: ${v.d === null ? "not known" : v.d.toFixed(1) + " m"}, ${v.s.toFixed(2)} s after the kick. Click to see that moment.` : `${who.name}. ${story(who.h)}.`;
}
function head() {                                             // the moment on screen, when it is between the kick and the first touch
  const e = $("#head"), s = tau(); if (!e || !chart) return;
  const on = s >= -.02 && s <= chart.L + .02; e.style.display = on ? "" : "none";
  if (on) { const u = chart.x(Math.max(0, Math.min(chart.L, s))); e.setAttribute("x1", u); e.setAttribute("x2", u); }
}
const last = q => q.h[q.h.length - 1].d ?? 0;
const moment = e => { const u = e.clientX - $("#line").getBoundingClientRect().left; return {s: Math.max(0, Math.min(chart.L, (u - chart.l) / (chart.W - chart.l - chart.r) * chart.L))}; };
$("#line").onpointermove = e => {
  if (!chart) return; const at = moment(e), i = Math.round(at.s / chart.L * STEPS), v = e.clientY - $("#line").getBoundingClientRect().top;
  const close = spaces.filter(q => q.h[i].d !== null).map(q => [Math.abs(chart.y(q.h[i].d) - v), q.p]).sort((a, b) => a[0] - b[0])[0];
  if (close && close[1] !== hot) { hot = close[1]; draw(); }
  drawSpace(at);
};
$("#line").onpointerleave = () => { hot = null; drawSpace(); draw(); };
$("#line").onclick = e => { if (!chart) return; stop(); if (hot) focus = hot; seek(kick + moment(e).s); };
const spot = q => {
  const near = (q.y < 0) === ($("#side").value === "L"), y = Math.abs(q.y);
  if (q.x > 16.5) return "edge of the box";
  if (y > 9.16) return `${near ? "near" : "far"} side of the box`;
  if (y > 2.5) return q.x <= 5.5 ? `${near ? "near" : "far"} post` : `beyond the six-yard line, ${near ? "near" : "far"} post side`;
  return q.x <= 5.5 ? "middle of the six-yard box" : "middle of the box";
};
const ASK = {markings: ["Place the pitch lines", "mark", "I couldn't read the pitch lines well enough to trust."], kick: ["Check the kick", "kick", "I wasn't sure when the ball was struck."],
  contact: ["Check the first touch", "contact", "I wasn't sure when the ball was first touched."], side: ["Choose the side", "side", "I couldn't tell which corner it came from."],
  attacking: ["Choose the attacking team", "att", "I couldn't match the taker's shirt to a team."], delivery: ["Mark the delivery", "ball", "I couldn't tell where the ball was first touched."]};
const ZONE = q => {                                           // the same zones as routines.py
  const y = $("#side").value === "L" ? q.y : -q.y;
  return y < -14 ? "Short" : q.x > 11 ? "Edge of the box" : y < -2.5 ? "Near post" : y > 2.5 ? "Far post" : "Central";
};
const make = (tag, props = {}, kids = []) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
function summary(all, free) {
  const team = $("#team").value.trim(), from = $("#side").value === "L" ? "left" : "right", not = (...k) => k.some(q => unsure.includes(q));
  $("#name").textContent = !still && !players.length ? "No corner loaded" : !players.length ? team || "New corner"
    : not("side") ? `${team ? team + " corner" : "Corner"}, side to check` : `${team ? team + " corner" : "Corner"} from the ${from}`;
  $("#stats").hidden = $("#key").hidden = !players.length;
  if (!players.length) return;
  const most = free.length ? Math.max(...free.map(q => q.d)) : 0, space = not("kick", "contact", "attacking");
  // A number resting on something unsure says so next to it, not only in the list below.
  const cells = [["Kick to first touch", clip || openId ? length().toFixed(2) + " s" : "Not known", not("kick", "contact")],
    ["Delivered to", ball ? ZONE(ball) : "Not marked", not("side", "delivery")],
    ["Attackers free", all.length ? `${free.length} of ${all.length}` : "Not known", space],
    ["Most space", most ? most.toFixed(1) + " m" : "None over 2.5 m", space]];
  if (!all.length) cells.pop();
  $("#stats").replaceChildren(...cells.map(([n, v, check]) => make("div", {className: check ? "check" : ""}, [make("dt", {textContent: n}), make("dd", {textContent: v}, check ? [make("small", {textContent: "to check"})] : [])])));
  const at = $("#att").value, dot = c => { const i = make("i"); i.style.background = c; return i; };
  $("#key").replaceChildren(make("span", {}, [dot(COL[at]), not("attacking") ? "Attacking, to check" : "Attacking"]), make("span", {}, [dot(COL[at === "A" ? "B" : "A"]), "Defending"]), make("span", {}, [dot(COL.other), "Keeper or ref"]));
}
function result() {
  const list = unsure.includes("markings") ? ["markings"] : unsure;   // nothing else can be worked out before the lines
  $("#ask").hidden = !list.length;
  $("#asks").replaceChildren(...list.map(k => {
    const [name, to, why] = ASK[k], b = make("button", {textContent: name});
    b.onclick = () => { if (to in HINT) setMode(to); else if (to === "kick" || to === "contact") { seek(to === "kick" ? kick : contact); $("#t").focus(); } else $("#" + to).focus(); };
    const blind = !clip && (to === "kick" || to === "contact");    // a saved corner has no footage to check a time against
    const guess = {kick: "Time is right", contact: "Time is right", side: $("#side").value === "L" ? "Yes, the left" : "Yes, the right", attacking: `Yes, Team ${$("#att").value}`}[k];
    const ok = guess && make("button", {textContent: guess});
    if (ok) ok.onclick = () => { settle(k)(); flags(); if (openId) say("Save the corner to keep that."); };
    return make("li", {}, [make("span", {textContent: why + (blind ? " The clip isn't saved, so it has to be loaded again to check this." : "")}), make("span", {className: "acts"}, [...(blind ? [] : [b]), ...(ok ? [ok] : [])])]);
  }));
  const at = $("#att").value, all = players.length ? gaps().sort((p, q) => q.d - p.d) : [], free = all.filter(isFree), maybe = all.filter(q => !q.sure).length;
  summary(all, free);
  const guess = ["kick", "contact", "attacking"].some(k => unsure.includes(k)) ? "Going by the best guess so far, " : "", cap = t => t[0].toUpperCase() + t.slice(1);
  $("#sum").textContent = !players.length ? (list.length ? "Everything else follows once this is settled." : "Load a clip and the kick, the first touch, both teams and every run are worked out for you.")
    : !players.some(p => p.end) ? "There are no runs yet, so who had space at the first touch isn't known. Draw them on the Runs tab."
    : !all.length ? "Set the teams to see who had space."
    : free.length || maybe ? cap(`${guess}${free.length} of ${all.length} attackers in the box had ${FREE} m or more to the nearest defender when the ball arrived.${maybe ? ` ${maybe} more may have, but a defender close by was lost from view.` : ""}`) : cap(`${guess}every attacker in the box had a defender within ${FREE} m when the ball arrived.`);
  const max = Math.max(6, ...all.map(q => q.d)); hot = null; spaces = [];
  $("#gapnote").hidden = !all.length; $("#gaps").style.setProperty("--line", 100 * FREE / max + "%");
  $("#gaps").replaceChildren(...all.map(({a, d, sure}) => {
    const bar = make("span", {className: "bar"}, [make("i")]), place = `${spot(a)}, ${Math.max(0, a.x).toFixed(0)}\u00a0m\u00a0out`, h = history(a.p), name = a.p.label ? `${a.p.label}, ${place}` : cap(place);
    if (h.some(v => v.d !== null)) spaces.push({p: a.p, h, name, out: Math.hypot(a.x, a.y)});
    bar.firstChild.style.width = 100 * d / max + "%"; bar.firstChild.style.background = COL[at];
    const b = make("button", {className: d >= FREE && sure ? "free" : "", title: "Show on the board"}, [make("span", {className: "place", textContent: name}, [make("small", {textContent: story(h)})]), bar, make("b", {textContent: `${d.toFixed(1)} m`})]);
    b.onclick = () => { focus = a.p; stop(); seek(contact); pick(players.indexOf(a.p)); drawSpace(); };
    b.onpointerenter = b.onfocus = () => { hot = a.p; draw(); drawSpace(); }; b.onpointerleave = b.onblur = () => { hot = null; draw(); drawSpace(); };
    return make("li", {}, [b]);
  }));
  drawSpace();
}

/* ---------- editing, shared by the footage and the board ---------- */
function ready() {
  if (fit || !still) return true;
  say("Place at least four markings first, so positions can be worked out.", true); return false;
}
function near(px, py, toPx, r) {
  let best = -1; players.forEach((p, i) => { const a = toPx(p); if (!a) return; const d = Math.hypot(a[0] - px, a[1] - py); if (d < r) { r = d; best = i; } }); return best;
}
function pick(i) {
  sel = i; const p = players[i];
  $("#who").hidden = !p || mode === "mark" || mode === "ball";
  $("#lab").value = p?.label || ""; $("#taker").checked = !!p?.taker; $("#rdel").hidden = !p?.end;
  $$("[data-t]").forEach(b => b.setAttribute("aria-pressed", p?.team === b.dataset.t)); draw();
}
function setRun(p, q) { p.end = q; p.path = []; p.after = []; }
function moveTo(p, q) { p.x = q.x; p.y = q.y; p.path = []; p.after = []; if (p.source === "found") p.source = "moved"; }
function tap(q, i) {
  if (!q) return say("That spot is not on the pitch.", true);
  if (mode === "free") { if (i >= 0) pick(i); }
  if (mode === "player") { if (i >= 0) pick(i); else { players.push({...q, team: players[sel]?.team || "A", label: "", taker: false, end: null, path: [], source: "added"}); pick(players.length - 1); } }
  if (mode === "run") { if (i >= 0) pick(i); else if (players[sel]) { setRun(players[sel], q); pick(sel); } else say("Pick a player first, or drag from one."); }
  if (mode === "ball") { ball = q; unsure = unsure.filter(u => u !== "delivery"); say("Delivery set. Press play to see it, then save."); }
  steps(); draw();
}
function pull(q, i) { if (!q) return; if (sel !== i) pick(i); mode === "run" ? setRun(players[i], q) : moveTo(players[i], q); draw(); }

function cpos(e) {                                           // canvas is letterboxed by object-fit
  const r = cv.getBoundingClientRect(), k = Math.min(r.width / 1280, r.height / 720);
  const x = (e.clientX - r.left - (r.width - 1280 * k) / 2) / k, y = (e.clientY - r.top - (r.height - 720 * k) / 2) / k;
  return {x, y, u: view.x + x / view.s, v: view.y + y / view.s};
}
const toM = p => { const q = fit && ap(fit.H, p.u, p.v); return q && q[0] > -8 && q[0] < 60 && Math.abs(q[1]) < 45 ? {x: q[0], y: q[1]} : null; };
cv.onpointerdown = e => {
  if (!still || busy) return; stop(); if (!atKick()) return;
  const p = cpos(e); cv.setPointerCapture(e.pointerId);
  const i = fit && mode !== "mark" && mode !== "ball" ? near(p.x, p.y, q => { const a = ap(fit.G, q.x, q.y); return a && scr(a); }, 14) : -1;
  drag = {p, i, vx: view.x, vy: view.y, moved: false};
};
cv.onpointermove = e => {
  if (!drag) return; const p = cpos(e);
  if (!drag.moved && Math.hypot(p.x - drag.p.x, p.y - drag.p.y) < 5) return; drag.moved = true;
  if (drag.i >= 0 && mode !== "free") pull(toM(p), drag.i); else { view.x = drag.vx - (p.x - drag.p.x) / view.s; view.y = drag.vy - (p.y - drag.p.y) / view.s; clampView(); draw(); }
};
cv.onpointercancel = () => drag = null;
cv.onpointerup = () => {
  if (!drag) return; const d = drag; drag = null; if (d.moved) { if (d.i >= 0) pick(d.i); return; }
  if (mode === "mark") { clicks[cur] = [d.p.u, d.p.v]; refit(); return; }
  if (ready()) tap(toM(d.p), d.i);
};
cv.addEventListener("wheel", e => { if (!still) return; e.preventDefault(); const p = cpos(e); zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15, p.x, p.y); }, {passive: false});

let bdrag = null;
const bpos = e => { const m = bd.getScreenCTM().inverse(); return {x: m.b * e.clientX + m.d * e.clientY + m.f, y: m.a * e.clientX + m.c * e.clientY + m.e}; };
bd.onpointerdown = e => {
  if (busy) return; stop(); const id = e.target.closest("g")?.dataset.id || "";
  if (id.startsWith("m:")) { choose(id.slice(2)); return; }
  if (mode === "mark") return; if (!atKick()) seek(kick);
  bd.setPointerCapture(e.pointerId); bdrag = {p: bpos(e), i: id.startsWith("p:") ? +id.slice(2) : -1, moved: false};
};
bd.onpointermove = e => { if (!bdrag) return; const p = bpos(e); if (!bdrag.moved && Math.hypot(p.x - bdrag.p.x, p.y - bdrag.p.y) < .35) return; bdrag.moved = true; if (bdrag.i >= 0 && mode !== "ball" && mode !== "free") pull(p, bdrag.i); };
bd.onpointercancel = () => bdrag = null;
bd.onpointerup = () => { if (!bdrag) return; const d = bdrag; bdrag = null; if (d.moved) { if (d.i >= 0 && mode !== "ball") pick(d.i); return; } tap(d.p, mode === "ball" ? -1 : d.i); };
bd.onkeydown = e => {
  const id = e.target.closest("g")?.dataset.id || "", i = +id.slice(2);
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); id.startsWith("m:") ? choose(id.slice(2)) : id && pick(i); }
  const k = {ArrowUp: [-.5, 0], ArrowDown: [.5, 0], ArrowLeft: [0, -.5], ArrowRight: [0, .5]}[e.key];
  if (k && id.startsWith("p:")) { e.preventDefault(); const p = players[i], a = mode === "run" && p.end ? p.end : p; pull({x: a.x + k[0], y: a.y + k[1]}, i); }
  if (e.key === "Delete" && id.startsWith("p:")) { pick(i); $("#pdel").click(); }
};

/* ---------- step 1: markings ---------- */
function choose(k) { cur = k; $("#mname").textContent = nm(k); $("#mdel").hidden = !(k in clicks); draw(); }
let fitNo = 0;
async function refit() {
  const n = ++fitNo, count = Object.keys(clicks).length; choose(cur); maps = [];
  $("#redo").hidden = !clip || count < 4;
  $("#teach").hidden = !clip || !auto;
  if (!count && auto) { fit = auto.fit; maps = auto.maps; $("#acc").textContent = "Found automatically. The yellow lines should sit on the real ones."; steps(); draw(); return; }
  if (count < 4) { fit = null; $("#acc").textContent = `${count} of 4 placed`; steps(); draw(); return; }
  try {
    const r = await (await post("/api/fit", {clicks})).json(); if (n !== fitNo) return; fit = r;
    const e = Object.entries(r.errors).sort((a, b) => b[1] - a[1]);
    if (!e.length) { $("#acc").textContent = "Place a fifth to see how accurate it is."; say("The yellow lines should sit on the real ones."); }
    else {
      const md = e[e.length >> 1][1], [w, x] = e[0];
      $("#acc").textContent = `Usually within ${md.toFixed(2)} m. Least sure: ${nm(w)}, ${x.toFixed(2)} m.`;
      say(x > 2 ? `Check the ${nm(w)}. It disagrees with the others.` : "The yellow lines should sit on the real ones. If they do, press \"Work out the rest\".", x > 2);
    }
  } catch (x) { if (n !== fitNo) return; fit = null; $("#acc").textContent = ""; say(x.message, true); }
  steps(); draw();
}
$("#mdel").onclick = () => { delete clicks[cur]; refit(); };

/* ---------- steps ---------- */
const HINT = {free: "Press play to watch it back. Use the other tabs to correct anything.", mark: "Choose a dot on the board, then click the same spot in the footage.", player: "Find players, then fix any mistakes.",
  run: "Drag from a player to where they ended up.", ball: "Click where the ball was first touched."};
function setMode(m) {
  mode = m; stop(); if (still || players.length) seek(kick);
  $$("[data-p]").forEach(d => d.hidden = d.dataset.p !== m); pick(sel);
  $("#track").hidden = !clip;
  $("#runhelp").textContent = clip ? "Drag from a player to where they ended up to correct a run. If you moved the kick or the first touch, follow everyone again." : "Drag from each player to where they were at the first touch, on either picture.";
  if (m !== "mark" && m !== "free" && still && !fit) ready(); else say(HINT[m]);
  steps(); draw();
}
function steps() {
  const done = {free: false, mark: !!fit, player: players.length > 0, run: players.some(p => p.end), ball: !!ball};
  result();
  $$("#steps button").forEach(b => { b.classList.toggle("done", done[b.dataset.m]); b.dataset.m === mode ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current"); });
}
$$("#steps button").forEach(b => b.onclick = () => setMode(b.dataset.m));

/* ---------- time ---------- */
/* The page plays the clip's own frames, one picture each. A <video> can show one moment while
   reporting another, and some browsers stop updating one that is off the page. */
let film = new Map(), want = -1, showing = false;            // frame number -> its picture, once loaded
function frameAt(t) { const a = clip.times; let i = 0, j = a.length - 1; while (i < j) { const m = (i + j + 1) >> 1; a[m] <= t + 1e-4 ? i = m : j = m - 1; } return i; }
function load(i) {
  let f = film.get(i);
  if (!f) {
    const mine = film, t = clip.times[i]; f = {im: null};
    f.wait = picture(`/api/video/${clip.id}/frame?t=${t}`).then(im => { im.t = t; return f.im = im; }, e => { mine.delete(i); throw e; });
    f.wait.catch(() => {});
    film.set(i, f); if (film.size > 48) film.delete(film.keys().next().value);
  }
  return f;
}
async function show() {                                      // one at a time, and always the latest one asked for
  if (showing) return; showing = true;
  try { while (clip && (shown?.t !== clip.times[want])) { const i = want, im = await load(i).wait; if (clip && im.t === clip.times[i]) { shown = im; draw(); } else break; } }
  catch (e) { say(e.message, true); }
  showing = false;
}
function seek(t) {
  const end = clip ? clip.seconds : finish; now = Math.max(0, Math.min(end, t));
  $("#t").value = now; $("#tv").textContent = `${(clip ? now : tau()).toFixed(2)} s`;
  if (clip && !playing) { want = frameAt(now); show(); }
  head();
  draw();
}
function flags() {
  const max = clip ? clip.seconds : finish; $("#t").max = max; $("#t").step = clip ? 1 / clip.fps : .01;
  const at = t => `calc(9px + (100% - 18px) * ${t / max})`;    // the slider's thumb is 18px wide, so its middle never reaches the ends
  const band = (q, a, b) => { $(q).hidden = !clip || b <= a; $(q).style.left = at(a); $(q).style.width = `calc((100% - 18px) * ${(b - a) / max})`; };
  band("#span", kick, contact); band("#rest", contact, finish);
  const over = finish > contact + .05 ? [[endSet ? "Play ends" : "Tracking ends", finish, "end"]] : [];
  $("#flags").replaceChildren(...(clip ? [["Kick", kick, "kick"], ["First touch", contact, "contact"], ...over] : []).map(([n, t, k]) => {
    const sure = !unsure.includes(k) && !unsure.includes("markings");
    const b = make("button", {textContent: n, className: k + (sure ? "" : " check"), title: `Go to ${t.toFixed(2)} s${sure ? "" : ", to check"}`}); b.style.setProperty("--at", at(t)); b.onclick = () => { stop(); seek(t); }; return b;
  }));
  // The last two names need about 190 pixels side by side. With less, the end goes on a line of its own.
  $("#flags").classList.toggle("tight", !!over.length && (finish - contact) / max * $("#t").clientWidth < 190);
}
addEventListener("resize", () => { flags(); drawSpace(); });
$("#t").oninput = () => { stop(); seek(+$("#t").value); };
$("#back").onclick = () => { stop(); seek(clip.times[Math.max(0, frameAt(now) - 1)]); };
$("#fwd").onclick = () => { stop(); seek(clip.times[Math.min(clip.times.length - 1, frameAt(now) + 1)]); };
let raf = 0, clock = {t: 0, at: 0};
const range = () => clip && $("#range").value === "clip" ? [0, clip.seconds] : [kick, finish];
function stop() { if (!playing) return; playing = false; cancelAnimationFrame(raf); icon(); }
function icon() { $("#pic").setAttribute("d", playing ? "M5 4h4v12H5zM11 4h4v12h-4z" : "M6 4l10 6-10 6z"); $("#play").setAttribute("aria-label", playing ? "Pause" : "Play"); }
$("#play").onclick = () => {
  if (playing) { stop(); return seek(now); }
  if (busy || (!players.length && !clip)) return say("Add some players and runs first, then play them back.", true);
  if (mode === "mark" && players.length) setMode("free");
  const [from, to] = range();
  if (now < from - .01 || now >= to - .05) seek(from);
  playing = true; icon(); clock = {t: now, at: performance.now()};
  const tick = () => {
    if (!playing) return;
    let t = clock.t + (performance.now() - clock.at) / 1000 * +$("#speed").value;
    if (clip) {
      const last = frameAt(to), i = Math.min(last, frameAt(t)), have = frameAt(now);
      let loading = 0; for (let k = i; k <= Math.min(last, i + 12) && loading < 6; k++) if (!load(k).im) loading++;
      let k = i; while (k > have && !film.get(k)?.im) k--;
      if (film.get(k)?.im) shown = film.get(k).im;
      // If pictures arrive too slowly, slow down with them. Never carry on without them.
      if (i - k > 6) clock = {t: clip.times[k], at: performance.now()};
      if (k >= last && t >= clip.times[last]) { stop(); return seek(to); }
      t = shown && shown.t >= from - .1 ? Math.max(from, shown.t) : now;
    } else if (t >= to) { stop(); return seek(to); }
    seek(t); raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
};
$("#speed").onchange = () => { clock = {t: now, at: performance.now()}; };
$("#range").onchange = () => { stop(); seek(range()[0]); };
$("#dots").onclick = () => { dots = !dots; $("#dots").textContent = dots ? "Hide players" : "Show players"; draw(); };
$("#setkick").onclick = async () => {
  if (busy) return; stop(); const t = now; kickSet = true;
  if (contact <= t + .3) contact = Math.min(clip.seconds, t + 1.4);
  try { still = await picture(`/api/video/${clip.id}/frame?t=${t}`); still.t = t; } catch (e) { return say(e.message, true); }
  kick = t; if (finish < contact) endSet = false; finish = tracked = Math.max(finish, contact); clicks = {}; players = []; detected = []; ball = null; seen = []; sel = -1; flags(); $("#setkick").classList.add("set");
  if (auto) return run({kick});
  fit = null; maps = []; refit(); setMode("mark"); say("Now match the markings on this frame.");
};
$("#setcon").onclick = () => {
  if (busy) return;
  if (now < kick + .3) return say("First touch should be at least 0.3 seconds after the kick.", true);
  stop(); contact = now; if (finish < contact) { finish = tracked = contact; endSet = false; } flags(); $("#setcon").classList.add("set"); if (auto) run({kick, contact}); else say("First touch set.");
};
$("#setend").onclick = () => {
  if (busy) return;
  if (now < contact) return say("Play can't end before the first touch.", true);
  stop(); const t = now; endSet = true;
  if (auto && t > tracked + .05) return extend(t);
  finish = t; flags(); draw(); say("Play ends here. The replay stops at this point.");
};

/* ---------- finding and tracking ---------- */
async function work(btn, text, fn) {
  if (busy) return; busy = true; btn.disabled = true; const was = btn.textContent; btn.textContent = "Working"; say(text);
  try { await fn(); } catch (e) { say(e.message, true); }
  busy = false; btn.disabled = false; btn.textContent = was; steps(); draw();
}
const fresh = p => ({x: p.x, y: p.y, team: p.team, label: "", taker: false, end: p.end || null, path: p.path || [], after: p.after || [], source: "found"});
async function find() {
  const f = new FormData(), hand = Object.keys(clicks).length >= 4;
  if (hand) f.append("clicks", JSON.stringify(clicks));
  if (clip) { f.append("vid", clip.id); f.append("t", kick); } else f.append("file", file);
  const r = await (await api("/api/detect", {method: "POST", body: f})).json();
  if (!hand && !r.sure) { setMode("mark"); throw Error("I couldn't read the pitch lines on this one. Place five by hand, then press \"Find players\"."); }
  if (!hand) { auto = {fit: r.fit, maps: []}; refit(); }
  detected = r.players; players = r.players.map(fresh); setMode("player"); pick(-1);
  say(players.length ? `Found ${players.length}. Add anyone missed and check the teams, especially in the crowd.` : "Found nobody on the pitch. Check the markings, or click to add players.", !players.length);
}
$("#find").onclick = () => ready() && still && work($("#find"), "Looking for players.", find);

/* ---------- the automatic run ---------- */
async function job(ask) {                                    // start it, show how far it is, and hand back the answer
  const {job} = await (await post("/api/auto", {vid: clip.id, ...ask})).json(); let r;
  do { await new Promise(s => setTimeout(s, 400)); r = await (await api("/api/job/" + job)).json(); $("#bar div").style.width = Math.max(2, 100 * r.progress) + "%"; if (r.doing) { $("#wt").textContent = r.doing; say(r.doing + "."); } if (r.error) throw Error(r.error); } while (!r.result);
  return r.result;
}
async function extend(end) {                                 // follow the same players for longer, and keep every correction made so far
  busy = true; $("#wait").hidden = false;
  try {
    const a = await job({kick, contact, end});
    players.forEach(p => { if (p.n != null && p.path.length) p.after = a.players[p.n]?.after || []; });
    finish = tracked = a.finish; say(a.finish < end - .1 ? "The camera shot ends before that, so the replay stops there." : "Play ends here. The replay stops at this point.");
  } catch (e) { endSet = false; say(e.message, true); }
  busy = false; $("#wait").hidden = true; flags(); seek(finish);
}
async function run(more = {}) {
  if (busy || !clip) return; busy = true; stop(); $("#wait").hidden = false; let next = null;
  try {
    const a = await job({...more, ...(endSet && finish > (more.contact ?? contact) ? {end: finish} : {})}); let r;
    unsure = a.unsure; seen = a.ball; kick = a.kick; contact = a.contact; finish = tracked = a.finish; ball = a.delivery; fit = a.fit; maps = a.maps; auto = a.fit ? {fit, maps} : null;
    detected = a.players.map(({path, after, ...p}) => p); players = a.players.map((p, n) => ({...fresh(p), n, taker: !!p.taker}));
    if (a.side) $("#side").value = a.side; if (a.attacking) $("#att").value = a.attacking;
    if (!more.clicks) clicks = {};
    still = await picture(`/api/video/${clip.id}/frame?t=${kick}`); still.t = kick; next = auto ? "free" : "mark";
    const n = a.players.filter(p => p.partial).length;
    r = !auto ? "I couldn't read the pitch lines on this one. Place five by hand and the rest will follow." : unsure.length ? "Done, but there are things to check." : `Followed ${players.length} players${n ? `, ${n} of them for only part of the time` : ""}. Press play to watch it back.`;
    next = [next, r];
  } catch (e) { next = [auto ? "free" : "mark", e.message, true]; }
  busy = false; $("#wait").hidden = true; flags(); pick(-1); setMode(next[0]); refit(); say(next[1], next[2]); draw();
}
$("#redo").onclick = () => run({clicks, at: kick, ...(kickSet ? {kick} : {})});
$("#track").onclick = () => run({kick, contact});
$("#teach").onclick = () => work($("#teach"), "Saving frames.", async () => {
  const r = await (await post("/api/training", {vid: clip.id})).json();
  say(r.saved ? `Saved ${r.saved} labelled frames as clip ${r.clip} in data/training.` : "None of these frames show enough of the box to be useful.", !r.saved);
});

/* ---------- the selected player ---------- */
$$("[data-t]").forEach(b => b.onclick = () => { if (players[sel]) { players[sel].team = b.dataset.t; pick(sel); steps(); } });
$("#lab").oninput = () => { if (players[sel]) { players[sel].label = $("#lab").value; draw(); } };
$("#taker").onchange = () => { if (players[sel]) players[sel].taker = $("#taker").checked; };
$("#rdel").onclick = () => { const p = players[sel]; if (p) { p.end = null; p.path = []; p.after = []; pick(sel); steps(); } };
$("#pdel").onclick = () => { if (players[sel]) { players.splice(sel, 1); pick(-1); steps(); } };
const settle = k => () => { unsure = unsure.filter(u => u !== k); steps(); draw(); };
$("#side").onchange = settle("side"); $("#att").onchange = settle("attacking");

/* ---------- loading ---------- */
async function picture(src) { const i = new Image(); i.src = src; try { await i.decode(); } catch { throw Error("That picture could not be opened."); } return i; }
function cover(t, x) { $("#dt").textContent = t; $("#dx").textContent = x; $("#drop").hidden = false; }
function clear() {
  stop(); clicks = {}; fit = null; maps = []; players = []; sel = -1; ball = null; detected = []; auto = null; seen = []; unsure = []; kickSet = false; openId = ""; kick = 0; contact = finish = tracked = 2; endSet = false; now = 0; shown = null; film = new Map(); want = -1;
  $("#notes").value = $("#swing").value = $("#out").value = ""; $("#acc").textContent = ""; $("#fresh").hidden = true; $$(".set").forEach(b => b.classList.remove("set"));
}
$("#file").onchange = async e => {
  const f = e.target.files[0]; if (!f || busy) return; clear(); file = f; clip = null; still = null;
  try {
    if (f.type.startsWith("video")) {
      say("Loading the clip."); $("#drop").hidden = true; $("#wait").hidden = false; $("#wt").textContent = "Loading the clip"; $("#bar div").style.width = "0"; const d = new FormData(); d.append("file", f);
      const c = await (await api("/api/video", {method: "POST", body: d})).json();
      clip = c; contact = finish = tracked = Math.min(2, c.seconds); still = await picture(`/api/video/${c.id}/frame?t=0`); still.t = 0;
      $("#clipbtns").hidden = false; flags(); resetView(); await run();
      if (c.cut) say("Only the first 20 seconds were used. " + $("#msg").textContent);
    } else {
      still = await picture(URL.createObjectURL(f)); $("#drop").hidden = true; $("#clipbtns").hidden = true; flags(); resetView(); refit(); setMode("mark");
      await work($("#find"), "Reading the pitch lines and looking for players.", find);
    }
  } catch (x) { clip = still = null; $("#wait").hidden = true; $("#drop").hidden = false; $("#clipbtns").hidden = true; say(x.message, true); draw(); }
  e.target.value = ""; lib();
};
$("#zin").onclick = () => zoom(1.5); $("#zout").onclick = () => zoom(1 / 1.5); $("#zfit").onclick = () => still && resetView();

/* ---------- saving ---------- */
const corner = () => ({id: openId, team: $("#team").value.trim(), side: $("#side").value, attacking: $("#att").value, seconds: length(), finish: Math.max(finish - kick, length()), players, delivery: ball,
  swing: $("#swing").value, outcome: $("#out").value, notes: $("#notes").value, match: file ? file.name : "", detected, unsure});
$("#save").onclick = () => work($("#save"), "Saving.", async () => {
  const c = await (await post("/api/corners", corner())).json(); openId = c.id; $("#fresh").hidden = false; await lib(); say("Saved. Load the next corner when you are ready.");
});
function blank() { clear(); clip = still = file = null; cover("Load a clip of a corner", "One continuous shot from the main camera, starting a second or two before the kick. Everything stays on the machine running this app."); $("#clipbtns").hidden = true; flags(); refit(); setMode("free"); lib(); }
$("#fresh").onclick = () => { blank(); say("Load the next corner."); };
function open(c) {
  if (busy) return; clear(); clip = still = file = null; players = c.players.map(p => ({...p, path: p.path || [], after: p.after || []})); ball = c.delivery; detected = c.detected || []; unsure = c.unsure || []; openId = c.id; contact = c.seconds || 2; finish = tracked = c.finish || contact;
  $("#team").value = c.team || ""; $("#side").value = c.side; $("#att").value = c.attacking; $("#swing").value = c.swing; $("#out").value = c.outcome; $("#notes").value = c.notes;
  $("#fresh").hidden = false; cover("Playing on the board only", "Clips aren't saved with a corner. Load a new one here."); $("#clipbtns").hidden = true; flags(); refit(); setMode("free"); say(unsure.length ? "Opened on the board. There are still things to check." : "Opened on the board. Press play to watch it back."); lib(); rep();
}
async function lib() {
  const rows = await (await api("/api/corners")).json();
  $("#teams").replaceChildren(...[...new Set(rows.map(r => r.team).filter(Boolean))].map(t => Object.assign(document.createElement("option"), {value: t})));
  $("#lib").replaceChildren(...rows.map(c => {
    const li = document.createElement("li"), a = document.createElement("button"), d = document.createElement("button");
    a.className = "open"; a.textContent = `${c.team || "No team"}, from the ${c.side === "L" ? "left" : "right"}${c.outcome ? ", " + c.outcome : ""}`; if (c.id === openId) a.setAttribute("aria-current", "true"); a.onclick = () => open(c);
    d.className = "del"; d.textContent = "Delete"; d.setAttribute("aria-label", "Delete " + a.textContent);
    d.onclick = async () => { if (d.textContent === "Delete") { d.textContent = "Sure?"; setTimeout(() => d.textContent = "Delete", 3000); return; } try { await api("/api/corners/" + c.id, {method: "DELETE"}); if (c.id === openId) openId = ""; lib(); } catch (e) { say(e.message, true); } };
    li.append(a, ...(c.unsure?.length ? [make("small", {className: "tag", textContent: "to check"})] : []), d); return li;
  }));
  if (!rows.length) { const li = document.createElement("li"); li.textContent = "Nothing saved yet. Save a few corners from one team to see their patterns."; $("#lib").append(li); }
}
function rep() { $("#rep").href = "/report?" + new URLSearchParams({team: $("#team").value.trim(), note: $("#sug").value}); }
$("#sug").oninput = rep; $("#team").oninput = () => { rep(); result(); };

(async () => {
  const m = await (await api("/api/marks")).json(); marks = m.marks; lines = m.lines;
  dense = lines.map(l => l.flatMap((a, i) => { const b = l[i + 1]; if (!b) return [a]; const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]))); return Array.from({length: n}, (_, k) => [a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n]); }));
  flags(); refit(); setMode("free"); say("Load a clip of a corner to begin. A screenshot works too, but can't show runs."); await lib();
})().catch(e => say(e.message, true));
