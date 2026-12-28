"""The HTML for pool.replay.Timeline.write(). __DATA__ is replaced by the rack's JSON."""

from mr147.pool.replay_3d import SCRIPT_3D

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mr. 147 Pool Run</title>
<meta name="claude:search" content="A replay of a simulated robot clearing a rack of pool. Watch it in 3D or from above, shot by shot, with the pictures its head camera took, the shot it planned and what happened. Has play, pause, a time slider, speed and a list of every shot.">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>
/* Layout: a working replay desk. The table from above is the hero; the robot's own eyes sit beside it; the story runs underneath. */
:root {
  --bg: #eef2f3; --panel: #ffffff; --ink: #14211f; --muted: #5b6b68; --line: #d3dcdb;
  --cloth: #1f6f8b; --cloth-edge: #0f3f50; --rail: #2a1f19; --accent: #c8781e; --good: #2f8a4c; --bad: #b8402f;
  --display: "Space Grotesk", "Segoe UI", system-ui, sans-serif;
  --body: "Inter", "Segoe UI", system-ui, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0f1615; --panel: #17201f; --ink: #e4ecea; --muted: #93a4a0; --line: #2a3735;
  --cloth: #1d6680; --cloth-edge: #0b3443; --rail: #1b1410; --accent: #e59a45; --good: #5cc17b; --bad: #e0705e; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #0f1615; --panel: #17201f; --ink: #e4ecea; --muted: #93a4a0; --line: #2a3735;
  --cloth: #1d6680; --cloth-edge: #0b3443; --rail: #1b1410; --accent: #e59a45; --good: #5cc17b; --bad: #e0705e; color-scheme: dark }
* { box-sizing: border-box }
body { background: var(--bg); color: var(--ink); font-family: var(--body); font-size: 15px; line-height: 1.5;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 20px 40px }
.wrap { max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px }
header h1 { font-family: var(--display); font-size: clamp(1.5rem, 3vw, 2.1rem); margin: 0; text-wrap: balance; letter-spacing: -0.01em }
header p { margin: 4px 0 0; color: var(--muted); max-width: 70ch }
.result { display: inline-flex; gap: 8px; align-items: center; font-family: var(--mono); font-size: 13px; margin-top: 8px;
  padding: 4px 10px; border-radius: 999px; border: 1px solid var(--line); background: var(--panel) }
.result b { color: var(--good) } .result.lost b { color: var(--bad) }
.desk { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 16px; align-items: start }
@media (max-width: 860px) { .desk { grid-template-columns: minmax(0, 1fr) } }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 12px; min-width: 0 }
.label { font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin: 0 0 8px }
canvas { display: block; width: 100%; height: auto; border-radius: 6px }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px }
a { color: var(--accent); font-weight: 500 }
button, select { font: 500 14px var(--body); color: var(--ink); background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 6px 12px; cursor: pointer }
button:hover { border-color: var(--accent) } button:focus-visible, select:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px }
button.primary { background: var(--accent); color: #fff; border-color: var(--accent) }
.counter { font-family: var(--mono); font-size: 13px; color: var(--muted); margin-left: auto }
.caption { font-family: var(--display); font-size: 1.15rem; margin: 10px 0 2px; text-wrap: balance }
.facts { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: var(--muted) }
.facts b { color: var(--ink); font-family: var(--mono); font-weight: 600 }
.eyes { display: flex; flex-direction: column; gap: 10px }
.eye figcaption { font-size: 12.5px; color: var(--muted); margin-top: 4px }
figure { margin: 0 }
.steps { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 8px }
.step { text-align: left; display: flex; flex-direction: column; gap: 2px; padding: 8px 10px; background: var(--panel) }
.step .n { font-family: var(--mono); font-size: 11px; color: var(--muted) }
.step.on { border-color: var(--accent); box-shadow: inset 3px 0 0 var(--accent) }
.step .t { font-size: 13.5px }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; vertical-align: 1px }
.notes { font-size: 13.5px; color: var(--muted); max-width: 75ch }
.notes li { margin: 2px 0 }
@media (prefers-reduced-motion: reduce) { * { transition: none !important } }
#table3d { aspect-ratio: 16 / 9; touch-action: none; cursor: grab; background: #20262b }
@media (max-width: 600px) { #table3d { aspect-ratio: 1 } }
.desk.wide { grid-template-columns: minmax(0, 1fr) }
.desk.wide .eyes { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)) }
.tabs { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 10px }
.tabs button[aria-pressed="true"] { background: var(--ink); color: var(--bg); border-color: var(--ink) }
.who { font-size: 14px; margin: 8px 0 0 } .who b { font-weight: 600 }
#time { flex: 1 1 140px; min-width: 100px; accent-color: var(--accent) }
.livebar { display: flex; gap: 12px; align-items: center; margin-top: 10px }
.live { font-weight: 600 } .live::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: #e0312f; margin-right: 7px }
.live.off { color: var(--muted) } .live.off::before { background: var(--muted) }
[hidden] { display: none !important }
</style></head><body>

<div class="wrap">
  <header>
    <h1 id="title">Mr. 147 plays pool</h1>
    <p>The simulated robot looks at the table from head height (no camera above the table), works out where every ball is, picks a shot, plays it with a slightly shaky cue arm, then looks again.</p>
    <div class="result" id="result"></div>
    <div class="livebar" id="livebar" hidden><span class="live" id="live">Live</span><button id="newrack">New rack</button></div>
  </header>

  <div class="desk" id="desk">
    <section class="panel" aria-label="Table from above">
      <div class="tabs" id="tabs" role="group" aria-label="View">
        <button data-view="room" aria-pressed="false">Walk around</button>
        <button data-view="cue" aria-pressed="false">Behind the cue ball</button>
        <button data-view="eyes" aria-pressed="false">Robot's eyes</button>
        <button data-view="above" aria-pressed="true">From above</button>
      </div>
      <canvas id="table3d" hidden aria-label="The table and robot in 3D. Drag to turn, scroll or pinch to zoom."></canvas>
      <canvas id="table" width="1300" height="700"></canvas>
      <div class="controls">
        <button id="prev" aria-label="Previous shot">&#9664; Shot</button>
        <button id="play" class="primary">Play</button>
        <button id="next" aria-label="Next shot">Shot &#9654;</button>
        <label for="speed" class="label" style="margin:0 0 0 8px">Speed</label>
        <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
        <input id="time" type="range" min="0" max="1000" value="0" aria-label="Time in this shot">
        <span class="counter" id="counter"></span>
      </div>
      <p class="caption" id="caption"></p>
      <div class="facts" id="facts"></div>
      <p class="who" id="who" hidden></p>
    </section>

    <section class="panel" aria-label="What the robot saw">
      <p class="label">What the robot's head camera saw before this shot</p>
      <div class="eyes" id="eyes"></div>
    </section>
  </div>

  <section aria-label="All shots">
    <p class="label">Every shot</p>
    <div class="steps" id="steps"></div>
  </section>

  <section class="panel notes">
    <p class="label">How to read the table</p>
    <ul>
      <li><b>Dashed white line</b>: where the robot planned the cue ball to go. <b>Orange line</b>: the ball it means to pot, to its pocket.</li>
      <li><b>Small dark figure outside the rail</b>: where the robot stood for each picture.</li>
      <li><b>Rings</b> round balls on the camera pictures: what the ball finder found. Numbers are the names it gave.</li>
      <li id="realnote" hidden></li>
      <li>The shot is then played with aim and speed error, like a real arm, so what happens can differ a little from the plan.</li>
    </ul>
  </section>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
__SCRIPT_3D__
</script>
<script>
const DATA = __DATA__;
const MODERN = {1:"#f2c318",2:"#1f4fb5",3:"#d5281f",4:"#ee6fa6",5:"#6b3aa3",6:"#1d8a47",7:"#a8521e",8:"#151515"};
const TRAD = {1:"#f2c318",2:"#1f4fb5",3:"#d5281f",4:"#5b2a86",5:"#ee7a1a",6:"#1d8a47",7:"#7a1e1e",8:"#151515"};
const COLOURS = DATA.ball_set === "modern" ? MODERN : TRAD;
const T = DATA.table;
const cv = document.getElementById("table"), cx = cv.getContext("2d");
const RAIL = 120; // mm of cushion and wooden rail drawn round the cloth
const ROOM = 560; // mm of floor drawn round the table, where the robot stands
const W = T.length + 2 * RAIL + 2 * ROOM, H = T.width + 2 * RAIL + 2 * ROOM;
const scale = cv.width / W;
cv.height = Math.round(H * scale);
const px = (x) => (x + W / 2) * scale, py = (y) => (H / 2 - y) * scale;

// ---- group events into steps: [look before] [plan] [ball placed] shot -----------------------
// A live page (pool/live.py) gets the events one by one, so a step can still be waiting for its shot.
const LIVE = DATA.live || 0, steps = [];
let look = null, plan = null, places = [], body = null;
function feed(e) {  // returns the step this event finished or started, if any
  if (e.kind === "look") {
    if (e.new_turn) look = {...e, pictures: [...e.pictures]};
    else if (look) { look.pictures.push(...e.pictures); look.seen = e.seen; look.median_mm = e.median_mm; look.worst_mm = e.worst_mm; }
  } else if (e.kind === "plan") plan = e;
  else if (e.kind === "body") body = e;
  else if (e.kind === "place") places.push(e);
  const waiting = steps.length && steps[steps.length - 1].waiting, n = steps.length - (waiting ? 1 : 0);
  if (e.kind === "shot") { steps[n] = {look, plan, places, body, shot: e, n}; plan = null; places = []; body = null; return steps[n]; }
  if (!LIVE || !look) return null;
  // no shot yet: the balls lie where the last shot left them (or, before the break, where they were seen)
  const at = Object.fromEntries(look.seen.map(d => [d.ball, d.at]));
  if (n) { const f = steps[n-1].shot.frames, end = f[f.length - 1]; for (const k in at) delete at[k]; steps[n-1].shot.balls.forEach((b, k) => { if (end[k]) at[b] = end[k]; }); }
  for (const p of places) at[p.ball] = p.at;
  const balls = Object.keys(at);
  steps[n] = {look, plan: null, places, body: null, waiting: true, n, shot: {balls, frames: [balls.map(b => at[b])], potted: [], speed: 0}};
  return steps[n];
}
DATA.events.forEach(feed);

// ---- drawing --------------------------------------------------------------------------------
function css(name) {
  const own = {"--cloth": (DATA.colours || {}).cloth, "--rail": (DATA.colours || {}).rail}[name];
  return own || getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
function drawTable() {
  cx.clearRect(0, 0, cv.width, cv.height);
  cx.fillStyle = css("--rail");
  roundRect(px(-T.length/2 - RAIL), py(T.width/2 + RAIL), (T.length + 2*RAIL)*scale, (T.width + 2*RAIL)*scale, 18*scale); cx.fill();
  const CUSHION = 50; // mm, cushion rubber between the cloth and the wooden rail
  cx.fillStyle = css("--cloth");
  cx.fillRect(px(-T.length/2 - CUSHION), py(T.width/2 + CUSHION), (T.length + 2*CUSHION)*scale, (T.width + 2*CUSHION)*scale);
  cx.fillStyle = "rgba(0,0,0,0.28)"; // the cushions: a darker band of cloth
  cx.fillRect(px(-T.length/2 - CUSHION), py(T.width/2 + CUSHION), (T.length + 2*CUSHION)*scale, (T.width + 2*CUSHION)*scale);
  if (T.cushions) { // each pocket's throat, from the jaws back to the hole
    cx.strokeStyle = "#050505"; cx.lineCap = "butt";
    T.pockets.forEach(([x, y]) => {
      const side = Math.abs(x) < 1, sx = Math.sign(x), sy = Math.sign(y);
      cx.lineWidth = 2 * (side ? T.side_r : T.corner_r) * scale;
      line([x, y], side ? [0, sy * T.width/2] : [sx * T.length/2, sy * T.width/2]);
    });
  }
  if (T.cushions) { // the playing cloth runs up to the cushion noses and into each pocket's mouth
    cx.fillStyle = css("--cloth"); cx.beginPath();
    T.cushions.forEach(([x, y], i) => i ? cx.lineTo(px(x), py(y)) : cx.moveTo(px(x), py(y)));
    cx.closePath(); cx.fill();
  } else cx.fillRect(px(-T.length/2), py(T.width/2), T.length*scale, T.width*scale);
  // diamonds and the head string
  cx.fillStyle = "#e9dcc0";
  for (let i = 1; i < 8; i++) for (const s of [-1, 1]) dot(-T.length/2 + i*T.length/8, s*(T.width/2 + 85), 5);
  for (let i = 1; i < 4; i++) for (const s of [-1, 1]) dot(s*(T.length/2 + 85), -T.width/2 + i*T.width/4, 5);
  cx.strokeStyle = "rgba(255,255,255,0.18)"; cx.lineWidth = 1.5; cx.setLineDash([6, 6]);
  line([-T.length/4, -T.width/2], [-T.length/4, T.width/2]); cx.setLineDash([]);
  cx.fillStyle = "rgba(255,255,255,0.35)"; dot(T.length/4, 0, 5);
  T.pockets.forEach(([x, y], i) => { cx.fillStyle = "#050505"; dot(x, y, T.pocket_r ? T.pocket_r[i] : (Math.abs(x) < 1 ? T.side_r : T.corner_r)); });
}
function roundRect(x, y, w, h, r) { cx.beginPath(); cx.moveTo(x + r, y); cx.arcTo(x + w, y, x + w, y + h, r); cx.arcTo(x + w, y + h, x, y + h, r); cx.arcTo(x, y + h, x, y, r); cx.arcTo(x, y, x + w, y, r); cx.closePath(); }
function dot(x, y, r) { cx.beginPath(); cx.arc(px(x), py(y), r*scale, 0, 2*Math.PI); cx.fill(); }
function line(a, b) { cx.beginPath(); cx.moveTo(px(a[0]), py(a[1])); cx.lineTo(px(b[0]), py(b[1])); cx.stroke(); }
function poly(pts) { cx.beginPath(); pts.forEach((p, i) => i ? cx.lineTo(px(p[0]), py(p[1])) : cx.moveTo(px(p[0]), py(p[1]))); cx.stroke(); }
function drawBall(id, [x, y], ctx = cx, toX = px, toY = py, s = scale) {
  const r = T.ball_r * s, X = toX(x), Y = toY(y);
  ctx.save(); ctx.beginPath(); ctx.arc(X, Y, r, 0, 2*Math.PI); ctx.clip();
  if (id === "white") { ctx.fillStyle = "#f6f3ea"; ctx.fillRect(X - r, Y - r, 2*r, 2*r); }
  else {
    const n = +id, base = COLOURS[n > 8 ? n - 8 : n];
    if (n > 8) { ctx.fillStyle = "#f6f3ea"; ctx.fillRect(X - r, Y - r, 2*r, 2*r); ctx.fillStyle = base; ctx.fillRect(X - r, Y - r*0.55, 2*r, r*1.1); }
    else { ctx.fillStyle = base; ctx.fillRect(X - r, Y - r, 2*r, 2*r); }
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(X, Y, r*0.5, 0, 2*Math.PI); ctx.fill();
    ctx.fillStyle = "#111"; ctx.font = `600 ${Math.round(r*0.75)}px Inter, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(String(n), X, Y + r*0.04);
  }
  ctx.restore();
  ctx.strokeStyle = "rgba(0,0,0,0.45)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(X, Y, r, 0, 2*Math.PI); ctx.stroke();
}
function drawRobot([x, y]) {
  // a small figure where the robot stood, facing the table centre
  const a = Math.atan2(-y, -x);
  x = Math.max(-W/2 + 60, Math.min(W/2 - 60, x)); y = Math.max(-H/2 + 60, Math.min(H/2 - 60, y));
  const X = px(x), Y = py(y);
  cx.save(); cx.translate(X, Y); cx.rotate(-a);
  cx.fillStyle = css("--ink"); cx.globalAlpha = 0.85;
  cx.beginPath(); cx.ellipse(0, 0, 70*scale, 110*scale, 0, 0, 2*Math.PI); cx.fill();
  cx.fillStyle = css("--accent"); cx.beginPath(); cx.arc(45*scale, 0, 32*scale, 0, 2*Math.PI); cx.fill();
  cx.restore();
}

function framePositions(step, i) {
  const f = step.shot.frames[Math.min(i, step.shot.frames.length - 1)], out = {};
  step.shot.balls.forEach((b, k) => { if (f[k]) out[b] = f[k]; });
  return out;
}
function render(step, i, showPlan) {
  drawTable();
  if (step.look) step.look.pictures.forEach(p => drawRobot(p.eye));
  if (showPlan && step.plan && !step.plan.none) {
    const p = step.plan, start = framePositions(step, 0);
    cx.lineWidth = 3; cx.strokeStyle = css("--accent");
    const ball = p.pocket && start[p.onto || p.target]; if (ball) poly(p.ball_path || [ball, p.pocket]);
    if (p.onto && start[p.target]) line(start[p.target], start[p.onto]);
    cx.strokeStyle = "rgba(255,255,255,0.9)"; cx.setLineDash([10, 8]); poly(p.path); cx.setLineDash([]);
    cx.strokeStyle = "rgba(255,255,255,0.9)"; cx.lineWidth = 1.5;
    cx.beginPath(); cx.arc(px(p.stop[0]), py(p.stop[1]), T.ball_r*scale, 0, 2*Math.PI); cx.stroke();
  }
  const pos = framePositions(step, i);
  for (const [b, xy] of Object.entries(pos)) drawBall(b, xy);
}

// ---- the camera pictures --------------------------------------------------------------------
const eyesBox = document.getElementById("eyes");
const imgCache = new Map();
function showEyes(step) {
  eyesBox.replaceChildren();
  const lk = step.look;
  if (!lk || !lk.pictures.length) { eyesBox.textContent = "This run used the simple camera (no pictures)."; return; }
  lk.pictures.forEach(p => {
    const fig = document.createElement("figure"); fig.className = "eye";
    const c = document.createElement("canvas"); c.width = p.w; c.height = p.h; fig.appendChild(c);
    const cap = document.createElement("figcaption");
    const where = {main: "First look", "other side": "Walked round to the other side", "closer look": overTable(p) ? "Leaned over the table for a closer look" : "Took a closer look to check", "line up": "Walked up to line up the shot", "getting down": "Got down on the shot, looking on the way"}[p.why] || p.why;
    const balls = p.boxes.filter(b => b[0] !== "pocket").length, pockets = p.boxes.length - balls;
    cap.textContent = `${where}: eyes ${p.eye_height.toFixed(2)} m above the floor. Found ${balls} balls and ${pockets} pockets.`;
    fig.appendChild(cap); eyesBox.appendChild(fig);
    const g = c.getContext("2d");
    let img = imgCache.get(p.jpg);
    const draw = () => {
      g.drawImage(img, 0, 0);
      g.lineWidth = 1.5; g.font = "600 12px Inter, sans-serif";
      for (const [name, [x1, y1, x2, y2]] of p.boxes) {
        const pocket = name === "pocket";
        g.strokeStyle = pocket ? "rgba(255,255,255,0.55)" : "#ffd166";
        g.beginPath(); g.ellipse((x1+x2)/2, (y1+y2)/2, (x2-x1)/2 + 2, (y2-y1)/2 + 2, 0, 0, 2*Math.PI); g.stroke();
        if (!pocket) { const t = name === "cue" ? "cue" : name; g.fillStyle = "rgba(0,0,0,0.65)"; g.fillRect(x1, y1 - 15, g.measureText(t).width + 6, 14); g.fillStyle = "#ffd166"; g.fillText(t, x1 + 3, y1 - 4); }
      }
    };
    if (!img) { img = new Image(); img.src = "data:image/jpeg;base64," + p.jpg; imgCache.set(p.jpg, img); }
    if (img.complete && img.naturalWidth) draw(); else img.addEventListener("load", draw, {once: true});
  });
}

// ---- words ----------------------------------------------------------------------------------
const nameOf = (id) => id === "white" ? "cue ball" : "the " + id;
function stepTitle(s) {
  if (s.waiting) return s.n === 0 ? "Getting ready to break" : "Looking at the table and choosing a shot";
  if (!s.plan) return s.n === 0 ? "Break off from behind the head string" : "Shot";
  if (s.plan.none) return "No pot found";
  return s.plan.what;
}
function outcome(s) {
  const pots = s.shot.potted.map(nameOf);
  if (!pots.length) return "nothing went down";
  return pots.join(", ") + " went in";
}
function showText(s) {
  document.getElementById("caption").textContent = `${s.n === 0 ? "Break" : "Shot " + (s.n + 1)}: ${stepTitle(s)}`;
  const f = [];
  if (s.places.length) f.push(["Placed by hand", s.places.map(p => nameOf(p.ball)).join(", ")]);
  if (s.plan && s.plan.push_out) {
    f.push(["Cue speed", s.plan.speed.toFixed(1) + " m/s"]);
  } else if (s.plan && !s.plan.none) {
    f.push(["Robot's odds it goes in", Math.round(100 * s.plan.chance) + "%"]);
    f.push(["Next ball left on", Math.round(100 * s.plan.next) + "%"]);
    f.push(["Cue speed", s.plan.speed.toFixed(1) + " m/s"]);
    f.push(["Spin", s.plan.spin]);
  } else if (!s.waiting) f.push(["Cue speed", s.shot.speed.toFixed(1) + " m/s"]);
  if (s.look && s.look.median_mm != null) f.push(["Vision error", `${s.look.median_mm} mm typical, ${s.look.worst_mm} mm worst`]);
  if (!LIVE || s.shown) f.push(["What happened", outcome(s)]);  // live: no spoilers
  const facts = document.getElementById("facts"); facts.replaceChildren();
  for (const [k, v] of f) { const span = document.createElement("span"); span.append(k + ": "); const b = document.createElement("b"); b.textContent = v; span.append(b); facts.append(span); }
  const who = document.getElementById("who"); who.hidden = !s.body;
  if (s.body) who.textContent = s.body.reached ? "Played by the robot's own arms." : `The robot can't play this one, so a pale cue plays it alone. Reason: ${s.body.reason}.`;
  document.getElementById("counter").textContent = `shot ${s.n + 1} of ${steps.length}`.replace(LIVE ? / of .*/ : /$^/, "");
  document.querySelectorAll(".step").forEach((el, k) => el.classList.toggle("on", k === s.n));
}

// ---- step list ------------------------------------------------------------------------------
const stepsBox = document.getElementById("steps");
function addButton(s) {
  const b = document.createElement("button"); b.className = "step";
  const n = document.createElement("span"); n.className = "n"; n.textContent = s.n === 0 ? "BREAK" : "SHOT " + (s.n + 1);
  const t = document.createElement("span"); t.className = "t"; t.textContent = stepTitle(s);
  const o = document.createElement("span"); o.className = "n";
  const d = document.createElement("span"); d.className = "dot"; d.style.background = s.shot.potted.length && !s.shot.potted.includes("white") ? css("--good") : css("--bad");
  o.append(d, outcome(s));
  b.append(n, t, o); b.addEventListener("click", () => go(s.n, true)); stepsBox.append(b);
}
if (!LIVE) steps.forEach(addButton);

// ---- where the robot is, second by second (only for runs with a robot body) -----------------
// Walking between spots is drawn, not simulated: the swing itself is the simulator's own joint angles.
const ROBOT = DATA.robot, FPS = DATA.fps || 30;
const LOOK = 0.9, SETTLE = 0.9, STAND_UP = 0.7, LEAN = 1.5 /* down, look, up */, WALK = 1.7 /* m/s */, HOLD_BEFORE = 1.2, HOLD_AFTER = 0.7;
const ease = u => { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); };
const mix = (a, b, u) => a.map((v, i) => v + (b[i] - v) * u);
const mixAngle = (a, b, u) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * u;
const PX = T.length / 2000 + 0.62, PY = T.width / 2000 + 0.62;  // the path round the table (metres from its centre)
function onPath([x, y]) { // nearest point of that path, as metres along it
  const cx = Math.max(-PX, Math.min(PX, x)), cy = Math.max(-PY, Math.min(PY, y));
  const gap = [PY + cy, PX - cx, PY - cy, PX + cx], side = gap.indexOf(Math.min(...gap));  // bottom, right, top, left
  return [PX + cx, 2*PX + PY + cy, 3*PX + 2*PY - cx, 4*PX + 3*PY - cy][side];
}
const AROUND = 4 * (PX + PY);
function pathPoint(m) {
  m = ((m % AROUND) + AROUND) % AROUND;
  if (m < 2*PX) return [m - PX, -PY];
  if (m < 2*PX + 2*PY) return [PX, m - 2*PX - PY];
  if (m < 4*PX + 2*PY) return [3*PX + 2*PY - m, PY];
  return [-PX, 4*PX + 3*PY - m];
}
function walk(from, to) { // the way round the table from one spot to another
  const a = onPath(from), d = ((onPath(to) - a + 1.5 * AROUND) % AROUND) - AROUND / 2, pts = [from.slice(0, 2)];
  if (Math.hypot(to[0] - from[0], to[1] - from[1]) > 0.25) for (let k = 0, n = Math.ceil(Math.abs(d) / 0.05); k <= n; k++) pts.push(pathPoint(a + d * k / Math.max(1, n)));
  pts.push(to.slice(0, 2));
  const far = [0]; for (let i = 1; i < pts.length; i++) far.push(far[i-1] + Math.hypot(pts[i][0] - pts[i-1][0], pts[i][1] - pts[i-1][1]));
  const total = far[far.length - 1];
  return {seconds: total < 0.02 ? 0 : 0.3 + total / WALK, at(u) {
    const m = ease(u) * total; let i = 1; while (i < far.length - 1 && far[i] < m) i++;
    const p = mix(pts[i-1], pts[i], (m - far[i-1]) / Math.max(1e-9, far[i] - far[i-1]));
    const facing = Math.atan2(-p[1], -p[0]);  // it rolls sideways, keeping its eyes on the table
    return [...p, mixAngle(mixAngle(from[2], facing, ease(u * 4)), to[2], ease(u * 4 - 3))]; }};
}
const STAND = ROBOT && ROBOT.carry, outside = ([x, y], aim) => { const p = pathPoint(onPath([x, y])); return [...p, aim]; };
function tilted(angles, tilt) { const a = angles.slice(); a[ROBOT.neck[1]] = tilt; return a; }
let here = [-PX, -0.3, 0];  // where the robot ended the last shot
const overTable = p => Math.abs(p.eye[0]) < T.length/2 + 190 && Math.abs(p.eye[1]) < T.width/2 + 190;
function leanStops(s) { // where it bent over the table to look at a ball it wasn't sure of: base at the rail, facing in
  if (!ROBOT.lean || !s.look) return [];
  return s.look.pictures.filter(p => p.why === "closer look" && overTable(p)).map(p => {
    const [x, y] = pathPoint(onPath([p.eye[0] / 1000, p.eye[1] / 1000])), side = Math.abs(y) >= PY - 0.001, IN = 0.21;
    return side ? [x, y - Math.sign(y) * IN, y > 0 ? -Math.PI / 2 : Math.PI / 2] : [x - Math.sign(x) * IN, y, x > 0 ? Math.PI : 0];
  });
}
function prepare(s) {  // when everything in this step happens
  if (ROBOT) {
    const b = s.body, cue = s.shot.frames[0][s.shot.balls.indexOf("white")], eyes = s.look && s.look.pictures[0];
    const lookAt = eyes ? outside([eyes.eye[0] / 1000, eyes.eye[1] / 1000]) : here;
    if (eyes) lookAt[2] = Math.atan2(-lookAt[1], -lookAt[0]);
    let play;
    if (b && b.reached) play = [b.base[0], b.base[1], b.base[2] * Math.PI / 180];
    else { const a = b ? b.axis : [1, 0], t = b ? b.tip : [cue[0] / 1000, cue[1] / 1000]; play = outside([t[0] - 1.6 * a[0], t[1] - 1.6 * a[1]]); play[2] = Math.atan2(t[1] - play[1], t[0] - play[0]); }
    const way1 = walk(here, lookAt);
    s.act = {from: here, fromAngles: here.angles, t0: here.angles ? STAND_UP : 0, way1, lookAt, play, leans: []};
    const d = s.act; d.t1 = d.t0 + way1.seconds; d.t2 = d.t1 + LOOK;
    let last = lookAt;
    for (const base of leanStops(s)) {
      const way = walk(last, base), from = d.t2, there = from + way.seconds;
      d.leans.push({way, base, from, there}); d.t2 = there + LEAN; last = base;
    }
    d.way2 = walk(last, play); d.t3 = d.t2 + d.way2.seconds; d.t4 = d.t3 + SETTLE;
    s.strike = d.t4 + (b && b.reached ? b.contact : 0.95);
    if (!s.waiting) { here = play.slice(); here.angles = b && b.reached ? b.angles[b.angles.length - 1] : null; }
  }
  if (s.strike === undefined) s.strike = HOLD_BEFORE;
  s.end = s.waiting ? (s.act ? s.act.t2 : 0) : s.strike + (s.shot.frames.length - 1) / FPS + HOLD_AFTER;
}
function robotAt(s, t) {
  const d = s.act, b = s.body, up = tilted(STAND, 0.62);
  if (t < d.t0) return {base: d.from, angles: mix(d.fromAngles, up, ease(t / d.t0))};
  if (t < d.t1) return {base: d.way1.at((t - d.t0) / d.way1.seconds), angles: up};
  for (const l of d.leans) if (t >= l.from && t < l.there + LEAN) {
    if (t < l.there) return {base: l.way.at((t - l.from) / l.way.seconds), angles: up};
    const u = t - l.there;
    return {base: l.base, angles: mix(up, tilted(ROBOT.lean, 0.55), ease(Math.min(u, LEAN - u) / 0.5))};
  }
  if (t < d.t2) return {base: d.lookAt, angles: up};
  if (t < d.t3) return {base: d.way2.at((t - d.t2) / d.way2.seconds), angles: up};
  if (!b || !b.reached) return {base: d.play, angles: up};
  if (t < d.t4) return {base: d.play, angles: mix(up, b.angles[0], ease((t - d.t3) / SETTLE))};
  const f = Math.min(b.angles.length - 1, (t - d.t4) * b.fps), i = Math.floor(f), j = Math.min(i + 1, b.angles.length - 1);
  return {base: d.play, angles: mix(b.angles[i], b.angles[j], f - i)};
}
function looseCue(s, t) { // the cue line of a shot the body can't reach
  const b = s.body; if (!b || b.reached || t < s.act.t3) return null;
  const u = t - s.strike, back = u < -0.25 ? 0.005 + 0.195 * ease((t - s.act.t4 + 0.1) / 0.6) : u < 0 ? 0.2 * (u / 0.25) ** 2 : -Math.min(0.1, u * 1.2);
  return u > 0.8 ? null : {tip: b.tip.map((v, i) => v - back * b.axis[i]), axis: b.axis};
}

// ---- balls between frames, and rolling (the simulator's record has positions only) ------------
steps.forEach(prepare);
function ballsAt(s, t) {
  const F = s.shot.frames, f = Math.max(0, Math.min(F.length - 1, (t - s.strike) * FPS)), i = Math.floor(f), next = F[Math.min(i + 1, F.length - 1)], out = {};
  s.shot.balls.forEach((b, k) => {
    const p = F[i][k], q = next[k];
    if (p) { out[b] = q ? mix(p, q, f - i) : p.slice(); return; }
    if (s.gone === undefined) s.gone = {};
    if (s.gone[k] === undefined) s.gone[k] = F.findIndex(r => !r[k]);
    const at = s.gone[k], since = (t - s.strike) - at / FPS; if (since > 0.35 || at < 1) return;
    const last = F[at-1][k], hole = T.pockets.reduce((m, h) => Math.hypot(h[0]-last[0], h[1]-last[1]) < Math.hypot(m[0]-last[0], m[1]-last[1]) ? h : m);
    out[b] = [...mix(last, hole, ease(since / 0.15)), 4.9 * since * since + 0.1 * since];
  });
  return out;
}
const three = (() => { // null without internet or WebGL: the view from above still works
  if (typeof THREE === "undefined" || !THREE.OrbitControls) return null;
  try { return make3D(document.getElementById("table3d"), DATA, COLOURS, {cloth: css("--cloth"), rail: css("--rail")}); } catch (e) { console.warn(e); return null; }
})();
function rolledAt(s, t) { // each ball turned by how far it has rolled so far in this shot
  if (!s.turns) {
    const axis = new THREE.Vector3(), q = new THREE.Quaternion(); s.turns = {};
    s.shot.balls.forEach((b, k) => {
      const all = [three.start.clone()];
      for (let i = 1; i < s.shot.frames.length; i++) {
        const p = s.shot.frames[i-1][k], n = s.shot.frames[i][k], last = all[i-1];
        const dx = p && n ? n[0] - p[0] : 0, dy = p && n ? n[1] - p[1] : 0, d = Math.hypot(dx, dy);
        all.push(d < 0.01 ? last : q.setFromAxisAngle(axis.set(-dy / d, dx / d, 0), d / T.ball_r).clone().multiply(last));
      }
      s.turns[b] = all;
    });
  }
  const f = Math.max(0, Math.min(s.shot.frames.length - 1, (t - s.strike) * FPS)), i = Math.floor(f), out = {};
  for (const b of s.shot.balls) out[b] = s.turns[b][i].clone().slerp(s.turns[b][Math.min(i + 1, s.shot.frames.length - 1)], f - i);
  return out;
}

// ---- playback -------------------------------------------------------------------------------
let cur = 0, clock = 0, playing = false, last = 0, view = "above";
const slider = document.getElementById("time"), flat = document.getElementById("table"), deep = document.getElementById("table3d");
function paintNow() {
  const s = steps[cur]; if (!s) return;
  const planned = clock >= (s.act ? s.act.t2 - 0.4 : 0) && clock < s.strike + 0.1;
  slider.value = s.waiting ? 0 : Math.round(1000 * clock / s.end);
  if (view === "above" || !three) { render(s, Math.max(0, Math.floor((clock - s.strike) * FPS)), planned); return; }
  const at = ballsAt(s, clock), first = framePositions(s, 0), path = s.plan && s.plan.path, b = s.body;
  const aim = b && !b.reached ? Math.atan2(b.axis[1], b.axis[0]) : path && path.length > 1 ? Math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0]) : 0;
  three.draw({at, rolled: rolledAt(s, clock), plan: planned ? s.plan : null, planAt: first, robot: s.act && robotAt(s, clock), ghost: s.act && looseCue(s, clock), aim, cue: first.white, down: !!(b && b.reached && clock >= s.act.t4)});
}
function go(n, andPlay) { cur = Math.max(0, Math.min(steps.length - 1, n)); clock = 0; showEyes(steps[cur]); showText(steps[cur]); paintNow(); if (andPlay !== undefined) setPlaying(andPlay); }
function setPlaying(p) { const was = playing; playing = p; document.getElementById("play").textContent = p ? "Pause" : "Play"; if (p && !was) { last = performance.now(); requestAnimationFrame(tick); } }
function tick(now) {
  if (!playing) return;
  clock += Math.min(0.25, Math.max(0, now - last) / 1000) * +document.getElementById("speed").value; last = now;
  if (clock > steps[cur].end) {
    if (LIVE) { shown(steps[cur]); clock = steps[cur].end; if (cur < steps.length - 1) go(cur + 1); else paintNow(); }  // wait for the robot
    else if (cur < steps.length - 1) go(cur + 1); else { clock = steps[cur].end; paintNow(); setPlaying(false); return; } }
  paintNow(); requestAnimationFrame(tick);
}
function setView(name) {
  view = three ? name : "above";
  flat.hidden = view !== "above"; deep.hidden = view === "above"; document.getElementById("desk").classList.toggle("wide", view !== "above");
  document.querySelectorAll("#tabs button").forEach(b => b.setAttribute("aria-pressed", b.dataset.view === view));
  if (three) { three.view(view); three.resize(); }
  paintNow();
}
document.getElementById("play").addEventListener("click", () => { if (!LIVE && !playing && cur === steps.length - 1 && clock >= steps[cur].end) go(0); setPlaying(!playing); });
document.getElementById("prev").addEventListener("click", () => go(cur - 1));
document.getElementById("next").addEventListener("click", () => go(cur + 1));
slider.addEventListener("input", () => { setPlaying(false); clock = slider.value / 1000 * steps[cur].end; paintNow(); });
document.querySelectorAll("#tabs button").forEach(b => b.addEventListener("click", () => setView(b.dataset.view)));
document.addEventListener("keydown", e => { if (e.target === slider) return; if (e.key === "ArrowRight") go(cur + 1); if (e.key === "ArrowLeft") go(cur - 1); if (e.key === " " && e.target === document.body) { e.preventDefault(); setPlaying(!playing); } });
document.getElementById("tabs").hidden = !three;
if (three) { three.onOrbit(() => { if (!playing) paintNow(); }); const fit = new ResizeObserver(() => { if (view !== "above") { three.resize(); paintNow(); } }); fit.observe(deep); }
if (!ROBOT) document.querySelector('[data-view="eyes"]').hidden = true;
else {
  if (LIVE) note_live(); else note_recorded();
}
function note_live() {
  document.getElementById("realnote").innerHTML = "<b>The robot</b>: this is happening now, in the simulator on this computer. Its swing is a real motor simulation. When it can't play a shot yet, a pale cue plays it alone. Walking and getting into position are only drawn.";
  document.getElementById("realnote").hidden = false;
}
function note_recorded() {
  const own = steps.filter(s => s.body && s.body.reached).length, note = document.getElementById("realnote");
  note.innerHTML = `<b>The robot</b>: its swing is a real motor simulation, and the balls go where its cue tip sent them. It played ${own} of these ${steps.length} shots itself. For the ones it can't play yet, a pale cue plays alone. Walking and getting into position are only drawn.`;
  note.hidden = false;
}

// ---- live: ask the simulator on this computer for news, and tell it what has been watched ------
function shown(s) {
  if (s.waiting || s.shown) return;
  s.shown = true; addButton(s); showText(s); fetch(`/shown?rack=${LIVE}&shots=${s.n + 1}`, {method: "POST"}).catch(() => {});
}
function goLive() {
  const status = document.getElementById("live"), again = document.getElementById("newrack"), say = (text, off) => { status.textContent = text; status.classList.toggle("off", !!off); };
  let seen = 0, summary = null;
  document.getElementById("livebar").hidden = false; slider.hidden = true;
  again.addEventListener("click", async () => { again.disabled = true; say("Racking the balls"); try { await fetch(`/new?rack=${LIVE}`, {method: "POST"}); location.reload(); } catch { again.disabled = false; say("The simulator has stopped", true); } });
  const finished = () => {  // the last look, after the last shot, has no shot of its own
    if (summary === null) return;
    const last = steps[steps.length - 1]; if (last && last.waiting) { steps.pop(); if (cur >= steps.length) { cur = steps.length - 1; clock = steps[cur].end; showEyes(steps[cur]); showText(steps[cur]); paintNow(); } }
    if (steps.every(s => s.shown)) { say("Rack over"); rb.textContent = summary; res.hidden = false; res.classList.toggle("lost", !/clear/i.test(summary)); } else setTimeout(finished, 300);
  };
  res.hidden = true;
  (async () => {
    for (;;) {
      let news;
      try { news = await (await fetch(`/news?rack=${LIVE}&seen=${seen}`)).json(); } catch { say("The simulator has stopped", true); await new Promise(r => setTimeout(r, 2000)); continue; }
      if (news.rack !== LIVE) { location.reload(); return; }
      say("Live");
      const joining = seen === 0 && news.events.filter(e => e.kind === "shot").length > 0;  // opened, or reloaded, part way through
      seen += news.events.length;
      for (const e of news.events) {
        const before = steps[cur], s = feed(e); if (!s) continue;
        prepare(s);
        if (joining) { if (!s.waiting && s.n < steps.length) s.shown = false; continue; }
        if (steps.length === 1 && !before) { go(0, true); setView(ROBOT ? "room" : "above"); }
        else if (s.n === cur) { showEyes(s); showText(s); }
      }
      if (joining) { steps.forEach(s => { if (!s.waiting && s.n < steps.length - 1) shown(s); }); go(steps.length - 1, true); setView(ROBOT ? "room" : "above"); }
      if (news.summary !== null) { summary = news.summary; finished(); return; }
    }
  })();
}

document.getElementById("title").textContent = DATA.title;
const res = document.getElementById("result");
res.innerHTML = ""; const rb = document.createElement("b"); rb.textContent = DATA.summary || ""; res.append(rb);
if (!/clear/i.test(DATA.summary || "")) res.classList.add("lost");
if (steps.length) { go(0); if (ROBOT) setView("room"); } else drawTable();
if (LIVE) goLive();
</script>
</body></html>
""".replace("__SCRIPT_3D__", SCRIPT_3D)
