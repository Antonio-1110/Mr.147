"""The HTML for pool.replay.Timeline.write(). __DATA__ is replaced by the rack's JSON."""

PAGE = r"""<title>Mr. 147 Pool Run</title>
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
</style>

<div class="wrap">
  <header>
    <h1 id="title">Mr. 147 plays pool</h1>
    <p>The simulated robot looks at the table from head height (no camera above the table), works out where every ball is, picks a shot, plays it with a slightly shaky cue arm, then looks again. Below is every shot, played back from the physics simulator.</p>
    <div class="result" id="result"></div>
  </header>

  <div class="desk">
    <section class="panel" aria-label="Table from above">
      <p class="label">The table from above</p>
      <canvas id="table" width="1300" height="700"></canvas>
      <div class="controls">
        <button id="prev" aria-label="Previous shot">&#9664; Shot</button>
        <button id="play" class="primary">Play</button>
        <button id="next" aria-label="Next shot">Shot &#9654;</button>
        <label for="speed" class="label" style="margin:0 0 0 8px">Speed</label>
        <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
        <span class="counter" id="counter"></span>
      </div>
      <p class="caption" id="caption"></p>
      <div class="facts" id="facts"></div>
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
      <li>The shot is then played with aim and speed error, like a real arm, so what happens can differ a little from the plan.</li>
    </ul>
  </section>
</div>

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
const steps = []; let look = null, plan = null, places = [];
for (const e of DATA.events) {
  if (e.kind === "look") { if (e.new_turn) look = {...e, pictures: [...e.pictures]}; else if (look) { look.pictures.push(...e.pictures); look.seen = e.seen; look.median_mm = e.median_mm; look.worst_mm = e.worst_mm; } }
  else if (e.kind === "plan") plan = e;
  else if (e.kind === "place") places.push(e);
  else if (e.kind === "shot") { steps.push({look, plan, places, shot: e, n: steps.length}); plan = null; places = []; }
}
const finalLook = look;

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
    const ball = p.pocket && start[p.onto || p.target]; if (ball) line(ball, p.pocket);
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
    const where = {main: "First look", "other side": "Walked round to the other side", "closer look": "Took a closer look to check", "line up": "Walked up to line up the shot", "getting down": "Got down on the shot, looking on the way"}[p.why] || p.why;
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
const nameOf = (id) => id === "white" ? "cue ball" : id;
function stepTitle(s) {
  if (!s.plan) return s.n === 0 ? "Break off from behind the head string" : "Shot";
  if (s.plan.none) return "No pot found";
  return s.plan.what;
}
function outcome(s) {
  const pots = s.shot.potted.map(nameOf);
  if (!pots.length) return "nothing went down";
  return pots.join(", ") + " down";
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
  } else f.push(["Cue speed", s.shot.speed.toFixed(1) + " m/s"]);
  if (s.look && s.look.median_mm != null) f.push(["Vision error", `${s.look.median_mm} mm typical, ${s.look.worst_mm} mm worst`]);
  f.push(["What happened", outcome(s)]);
  const facts = document.getElementById("facts"); facts.replaceChildren();
  for (const [k, v] of f) { const span = document.createElement("span"); span.append(k + ": "); const b = document.createElement("b"); b.textContent = v; span.append(b); facts.append(span); }
  document.getElementById("counter").textContent = `shot ${s.n + 1} of ${steps.length}`;
  document.querySelectorAll(".step").forEach((el, k) => el.classList.toggle("on", k === s.n));
}

// ---- step list ------------------------------------------------------------------------------
const stepsBox = document.getElementById("steps");
steps.forEach(s => {
  const b = document.createElement("button"); b.className = "step";
  const n = document.createElement("span"); n.className = "n"; n.textContent = s.n === 0 ? "BREAK" : "SHOT " + (s.n + 1);
  const t = document.createElement("span"); t.className = "t"; t.textContent = stepTitle(s);
  const o = document.createElement("span"); o.className = "n";
  const d = document.createElement("span"); d.className = "dot"; d.style.background = s.shot.potted.length && !s.shot.potted.includes("white") ? css("--good") : css("--bad");
  o.append(d, outcome(s));
  b.append(n, t, o); b.addEventListener("click", () => go(s.n, true)); stepsBox.append(b);
});

// ---- playback -------------------------------------------------------------------------------
let cur = 0, frame = 0, playing = false, hold = 0, last = 0;
const FPS = 30, HOLD_BEFORE = 1.6, HOLD_AFTER = 1.0;
function go(n, andPlay) { cur = Math.max(0, Math.min(steps.length - 1, n)); frame = 0; hold = 0; showEyes(steps[cur]); showText(steps[cur]); render(steps[cur], 0, true); if (andPlay !== undefined) setPlaying(andPlay); }
function setPlaying(p) { playing = p; document.getElementById("play").textContent = p ? "Pause" : "Play"; last = performance.now(); if (p) requestAnimationFrame(tick); }
function tick(now) {
  if (!playing) return;
  const dt = (now - last) / 1000 * +document.getElementById("speed").value; last = now;
  const s = steps[cur], n = s.shot.frames.length;
  if (hold < HOLD_BEFORE && frame === 0) { hold += dt; render(s, 0, true); }
  else if (frame < n - 1) { frame = Math.min(n - 1, frame + dt * FPS); render(s, Math.floor(frame), frame < 3); }
  else { hold += dt; if (hold > HOLD_BEFORE + HOLD_AFTER) { if (cur < steps.length - 1) go(cur + 1); else { setPlaying(false); return; } } }
  requestAnimationFrame(tick);
}
document.getElementById("play").addEventListener("click", () => setPlaying(!playing));
document.getElementById("prev").addEventListener("click", () => go(cur - 1));
document.getElementById("next").addEventListener("click", () => go(cur + 1));
document.addEventListener("keydown", e => { if (e.key === "ArrowRight") go(cur + 1); if (e.key === "ArrowLeft") go(cur - 1); if (e.key === " " && e.target === document.body) { e.preventDefault(); setPlaying(!playing); } });

document.getElementById("title").textContent = DATA.title;
const res = document.getElementById("result");
res.innerHTML = ""; const rb = document.createElement("b"); rb.textContent = DATA.summary || ""; res.append(rb);
if (!/clear/i.test(DATA.summary || "")) res.classList.add("lost");
if (steps.length) go(0); else drawTable();
</script>
"""
