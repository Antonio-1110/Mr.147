// The rack's events, grouped into shots, played back with everything the robot knew and did at each moment.
const $ = id => document.getElementById(id), make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const ICONS = {tick: "m4 11 4 4 8-9", cross: "M5 5l10 10M15 5 5 15"};
const icon = name => { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"), p = document.createElementNS(s.namespaceURI, "path"); s.setAttribute("viewBox", "0 0 20 20"); s.setAttribute("aria-hidden", "true"); p.setAttribute("d", ICONS[name]); s.append(p); return s; };
const percent = v => Math.round(100 * v) + "%", apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const length = mm => mm < 1 ? mm.toFixed(1) + " mm" : mm < 100 ? Math.round(mm) + " mm" : (mm / 10).toFixed(0) + " cm";
const LIVE = DATA.live || 0, steps = [];

// ---- events into steps: look, plan, (ball placed), aim, body, shot --------------------------------
// A live page (pool/live.py) gets them one by one, so the last step can still be waiting for its shot.
let gathering = {pictures: [], places: []};
function feed(e) {  // returns the step this event finished or started, if any
  const now = gathering;
  if (e.kind === "look") {
    if (e.new_turn) { now.look = e; now.pictures = [...e.pictures]; }
    else { now.pictures = [...now.pictures, ...e.pictures]; if (!e.pictures.some(p => p.why === "getting down")) now.look = e; }
  } else if (e.kind === "plan") { now.plan = e; now.aim = null; }
  else if (e.kind === "aim") now.aim = e;
  else if (e.kind === "break") now.break = e;
  else if (e.kind === "body") now.body = e;
  else if (e.kind === "place") now.places.push(e);
  const waiting = steps.length && steps[steps.length - 1].waiting, n = steps.length - (waiting ? 1 : 0);
  if (e.kind === "shot") { steps[n] = {...now, shot: e, n}; gathering = {pictures: now.pictures, look: now.look, places: []}; return steps[n]; }
  if (!LIVE || !now.look) return null;
  // no shot yet: the balls lie where the last shot left them (or, before the break, where they were seen)
  const at = Object.fromEntries(now.look.seen.map(d => [d.ball, d.at]));
  if (n) { const f = steps[n-1].shot.frames, end = f[f.length - 1]; for (const k in at) delete at[k]; steps[n-1].shot.balls.forEach((b, k) => { if (end[k]) at[b] = end[k]; }); }
  for (const p of now.places) at[p.ball] = p.at;
  const balls = Object.keys(at);
  steps[n] = {look: now.look, pictures: now.pictures, places: now.places, waiting: true, n, shot: {balls, frames: [balls.map(b => at[b])], potted: [], into: {}, speed: 0}};
  return steps[n];
}
DATA.events.forEach(feed);

// ---- what the robot knew, planned and did in a step ---------------------------------------------------
const real = s => s.aim || (s.plan && !s.plan.none ? s.plan : null);  // the shot it went down to play
function belief(s, phase) {
  if (s.aim && phase !== "look" && phase !== "choose") return s.aim;
  if (s.plan && s.plan.map) return s.plan;
  if (!s.look) return {map: {}, truth: {}};
  const map = Object.fromEntries(s.look.seen.map(d => [d.ball, d.at])), truth = {...s.look.truth};
  if (phase !== "look") for (const p of s.places) map[p.ball] = truth[p.ball] = p.at;
  return {map, truth};
}
const lastOf = s => s.shot.frames[s.shot.frames.length - 1], spotOf = (s, b, row = lastOf(s)) => row[s.shot.balls.indexOf(b)];
const nameOf = id => id === "white" ? "cue ball" : "the " + id, listed = a => a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1];
function title(s) {
  if (s.waiting) return s.n ? "Looking for the next shot" : "Getting ready to break";
  if (!s.n && !s.plan) return "Break";
  if (!s.plan) return "Shot";
  return s.plan.none ? "No pot found" : s.plan.push_out ? "Push out: roll the cue ball to a better spot" : s.plan.what;
}
const wantedBall = s => { const p = real(s); return p && !p.push_out ? p.onto || p.target : null; };
function verdict(s) {  // {good, text}
  const down = s.shot.potted, others = down.filter(b => b !== "white"), want = wantedBall(s);
  if (down.includes("white")) return {good: false, text: `The cue ball went in the ${s.shot.into.white || "pocket"} pocket: a foul`};
  if (!want) return others.length ? {good: true, text: `${listed(others.map(nameOf)).replace(/^t/, "T")} went in`} : s.plan && s.plan.push_out ? {good: true, text: "The cue ball is where it can see a pot"} : {good: false, text: "Nothing went in"};
  if (s.shot.first_hit !== real(s).target) return {good: false, text: s.shot.first_hit ? `It hit ${nameOf(s.shot.first_hit)} first: a foul` : "It hit no ball: a foul"};
  if (!down.includes(want)) return {good: false, text: `Missed the ${want}`};
  const extra = others.filter(b => b !== want);
  return {good: true, text: `Potted the ${want}` + (extra.length ? `, and ${listed(extra.map(nameOf))}` : "")};
}

// ---- time: the five parts of a shot -------------------------------------------------------------------
// Walking between spots is drawn, not simulated: the swing itself is the simulator's own joint angles.
const PHASES = [["look", "Look"], ["choose", "Choose"], ["aim", "Aim"], ["shoot", "Shoot"], ["result", "Result"]];
const ROBOT = DATA.robot, FPS = DATA.fps || 30;
const LOOK = 1.4, THINK = 4.4, SETTLE = 1.2, STAND_UP = 1, LEAN = 1.5 /* down, look, up */, WALK = 1.7 /* m/s */, RESULT = 3.2;
const ease = u => { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); }, between = (t, a, b) => Math.max(0, Math.min(1, (t - a) / Math.max(1e-9, b - a)));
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
const ended = s => Object.assign(s.act.play.slice(), s.body && s.body.reached ? {angles: s.body.angles[s.body.angles.length - 1], extension: s.body.extension} : {});
const overTable = p => Math.abs(p.eye[0]) < T.length/2 + 190 && Math.abs(p.eye[1]) < T.width/2 + 190;
const leanedOver = p => p.why === "closer look" && overTable(p);
function leanStops(s) { // where it bent over the table to look at a ball it wasn't sure of: base at the rail, facing in
  return !ROBOT.lean ? [] : s.pictures.filter(leanedOver).map(p => {
    const [x, y] = pathPoint(onPath([p.eye[0] / 1000, p.eye[1] / 1000])), side = Math.abs(y) >= PY - 0.001, IN = 0.21;
    return side ? [x, y - Math.sign(y) * IN, y > 0 ? -Math.PI / 2 : Math.PI / 2] : [x - Math.sign(x) * IN, y, x > 0 ? Math.PI : 0];
  });
}
function prepare(s) {  // when everything in this step happens
  const think = s.waiting ? 0 : s.plan && s.plan.options && s.plan.options.length ? THINK : 2;
  if (ROBOT) {
    const b = s.body, cue = s.shot.frames[0][s.shot.balls.indexOf("white")] || [0, 0], eyes = s.pictures[0];
    const lookAt = eyes ? outside([eyes.eye[0] / 1000, eyes.eye[1] / 1000]) : here.slice(0, 3);
    if (eyes) lookAt[2] = Math.atan2(-lookAt[1], -lookAt[0]);
    let play;
    if (b && b.reached) play = [b.base[0], b.base[1], b.base[2] * Math.PI / 180];
    else { const a = b ? b.axis : [1, 0], t = b ? b.tip : [cue[0] / 1000, cue[1] / 1000]; play = outside([t[0] - 1.6 * a[0], t[1] - 1.6 * a[1]]); play[2] = Math.atan2(t[1] - play[1], t[0] - play[0]); }
    if (!s.from) s.from = here;
    const way1 = walk(s.from, lookAt), d = s.act = {from: s.from, fromAngles: s.from.angles, fromTube: s.from.extension || 0, t0: s.from.angles ? STAND_UP : 0, way1, lookAt, play, leans: []};
    d.t1 = d.t0 + way1.seconds; d.think = d.t1 + LOOK; d.thinkAt = lookAt;
    for (const base of leanStops(s)) {
      const way = walk(d.thinkAt, base), from = d.think, there = from + way.seconds;
      d.leans.push({way, base, from, there}); d.think = there + LEAN; d.thinkAt = base;
    }
    const way2 = d.way2 = walk(d.thinkAt, play); d.t2 = d.think + think; d.t3 = d.t2 + way2.seconds; d.t4 = d.t3 + SETTLE;
    s.strike = d.t4 + (b && b.reached ? b.contact : 0.95);
    if (!s.waiting) { here = ended(s); }
    s.starts = [0, d.think, d.t2, d.t4 + (b && b.reached ? Math.max(0, b.contact - 0.7) : 0.3)];
  } else { s.strike = LOOK + think + 1.4; s.starts = [0, LOOK, LOOK + think, s.strike - 0.4]; }
  const rolled = s.strike + (s.shot.frames.length - 1) / FPS;
  s.starts.push(rolled + 0.2); s.end = s.waiting ? s.starts[1] : rolled + 0.2 + RESULT; s.ends = [...s.starts.slice(1), s.end];
}
const phaseAt = (s, t) => { let i = 4; while (i > 0 && t < s.starts[i] - 1e-6) i--; return s.waiting ? 0 : i; };
const upDown = (up, down, u) => {  // 0 standing, 1 down at the table: the free hand comes up first, clear of the balls and the rail
  const ready = tilted(ROBOT.ready || STAND, 0.62), HAND = 0.3;
  return u < HAND ? mix(up, ready, ease(u / HAND)) : mix(ready, down, ease((u - HAND) / (1 - HAND)));
};
function robotAt(s, t) {
  const d = s.act, b = s.body, up = tilted(STAND, 0.62);
  if (t < d.t0) return {base: d.from, angles: upDown(up, d.fromAngles, 1 - t / d.t0), extension: d.fromTube * (1 - ease(t / d.t0))};
  if (t < d.t1) return {base: d.way1.at((t - d.t0) / d.way1.seconds), angles: up};
  for (const l of d.leans) if (t >= l.from && t < l.there + LEAN) {
    if (t < l.there) return {base: l.way.at((t - l.from) / l.way.seconds), angles: up};
    const u = t - l.there;
    return {base: l.base, angles: mix(up, tilted(ROBOT.lean, 0.55), ease(Math.min(u, LEAN - u) / 0.5))};
  }
  const first = d.leans.length && t < d.leans[0].from, t1 = first || !d.leans.length ? d.t1 : d.think, t2 = first ? d.leans[0].from : d.t2;  // standing: before leaning over, or after
  if (t < d.t2) { const a = tilted(STAND, 0.62 + 0.05 * Math.sin((t - t1) * 1.3)); a[ROBOT.neck[0]] = 0.4 * Math.sin((t - t1) * 1.7) * ease(between(t, t1, t1 + 0.6)) * (1 - ease(between(t, t2 - 0.6, t2))); return {base: t < d.think ? d.lookAt : d.thinkAt, angles: s.waiting && t >= d.think ? up : a}; }  // its eyes go over the table
  if (t < d.t3) return {base: d.way2.at((t - d.t2) / d.way2.seconds), angles: up};
  if (!b || !b.reached) return {base: d.play, angles: up};
  const extension = (b.extension || 0) * ease((t - d.t3) / SETTLE);  // the tube goes on as it gets down
  if (t < d.t4) return {base: d.play, extension, angles: upDown(up, b.angles[0], (t - d.t3) / SETTLE)};
  const f = Math.min(b.angles.length - 1, (t - d.t4) * b.fps), i = Math.floor(f), j = Math.min(i + 1, b.angles.length - 1);
  return {base: d.play, extension, angles: mix(b.angles[i], b.angles[j], f - i)};
}
function looseCue(s, t) { // the cue line of a shot the body can't reach
  const b = s.body; if (!b || b.reached || t < s.act.t3) return null;
  const u = t - s.strike, back = u < -0.25 ? 0.005 + 0.195 * ease((t - s.act.t4 + 0.1) / 0.6) : u < 0 ? 0.2 * (u / 0.25) ** 2 : -Math.min(0.1, u * 1.2);
  return u > 0.8 ? null : {tip: b.tip.map((v, i) => v - back * b.axis[i]), axis: b.axis};
}

// ---- balls between frames, and rolling (the simulator's record has positions only) ------------------------
steps.forEach(prepare);
const frameAt = (s, t) => Math.max(0, Math.min(s.shot.frames.length - 1, (t - s.strike) * FPS));
function ballsAt(s, t) {
  const F = s.shot.frames, f = frameAt(s, t), i = Math.floor(f), next = F[Math.min(i + 1, F.length - 1)], out = {};
  s.shot.balls.forEach((b, k) => {
    const p = F[i][k], q = next[k];
    if (p) { out[b] = q ? mix(p, q, f - i) : p.slice(); return; }
    if (s.gone === undefined) s.gone = {};
    if (s.gone[k] === undefined) s.gone[k] = F.findIndex(r => !r[k]);
    const at = s.gone[k], since = (t - s.strike) - at / FPS; if (since > 0.35 || at < 1) return;
    const last = F[at-1][k], hole = T.pockets.reduce((m, h) => apart(h, last) < apart(m, last) ? h : m);
    out[b] = [...mix(last, hole, ease(since / 0.15)), 4.9 * since * since + 0.1 * since];
  });
  return out;
}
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
  const f = frameAt(s, t), i = Math.floor(f), out = {};
  for (const b of s.shot.balls) out[b] = s.turns[b][i].clone().slerp(s.turns[b][Math.min(i + 1, s.shot.frames.length - 1)], f - i);
  return out;
}
function trailAt(s, t) {  // where the cue ball, and the ball it meant to pot, have really been: [paths], and how far along
  const upto = Math.floor(frameAt(s, t) / 4), want = wantedBall(s);
  if (s.trail && s.trail.upto === upto) return s.trail;
  const paths = ["white", ...(want ? [want] : [])].map(b => {
    const k = s.shot.balls.indexOf(b), out = [];
    for (let i = 0; i <= Math.min(upto * 4 + 3, s.shot.frames.length - 1); i += 4) { const p = s.shot.frames[i][k]; if (!p) break; if (!out.length || apart(p, out[out.length - 1]) > 6) out.push(p); }
    return out;
  }).filter(p => p.length > 1);
  return s.trail = Object.assign(paths, {upto});
}

// ---- the picture at one moment ---------------------------------------------------------------------------
const room = $("room"), flat = $("flat");
const three = (() => { // null without internet or WebGL: the table from above takes its place
  if (typeof THREE === "undefined" || !THREE.OrbitControls) return null;
  try { return make3D(room, DATA, COLOURS, {cloth: (DATA.colours || {}).cloth || "#1f6f8b", rail: (DATA.colours || {}).rail || "#3a2016"}); } catch (e) { console.warn(e); return null; }
})();
let cur = 0, clock = 0, playing = false, last = 0, speed = 1, view = "follow", picked = null, hovered = null, photo = null, fresh = true, painted = 0;
const still = matchMedia("(prefers-reduced-motion: reduce)"), step = () => steps[cur];
function scene(s, t, name) {
  const at = ballsAt(s, t), plan = real(s), k = PHASES.findIndex(p => p[0] === name), thought = between(t, s.starts[1], s.ends[1]);
  const o = {at, phase: name, option: null};
  const aimed = plan ? Math.atan2(plan.path[1][1] - plan.path[0][1], plan.path[1][0] - plan.path[0][0]) : s.body ? Math.atan2(s.body.axis[1], s.body.axis[0]) : 0;
  o.aim = aimed; o.cue = s.shot.frames[0][s.shot.balls.indexOf("white")] || [0, 0];
  if (name === "choose" && s.plan && s.plan.options) {  // first everything it could do, then the few it tested, then the one it chose
    o.ideas = s.plan.ideas; o.ideasGrown = ease(thought / 0.35);
    if (thought > 0.38 || picked != null) o.options = s.plan.options;
    if (picked != null || hovered != null) { o.option = s.plan.options[hovered ?? picked]; o.triesShown = 1; }
    else if (thought > 0.6) { o.option = s.plan.push_out ? s.plan : s.plan.options[0]; o.triesShown = between(thought, 0.62, 0.92); }
  } else if (k >= 1 && plan && (name !== "choose" || thought > 0.3)) { o.option = plan; o.triesShown = 1; }
  if (k >= 3 && t > s.strike) { o.trail = trailAt(s, t); o.trailLength = o.trail.upto; if (name === "result") o.end = spotOf(s, "white"); }
  return o;
}
function paint(seconds) {  // draws this moment; true while the 3D camera is still moving
  const s = step(); if (!s) return false;
  const i = phaseAt(s, clock), name = PHASES[i][0], o = scene(s, clock, name);
  if (document.body.dataset.phase !== name || fresh) { document.body.dataset.phase = name; panels(s, i); fresh = false; }
  phaseButtons.forEach((b, k) => { b.fill.style.transform = `scaleX(${s.waiting ? (k ? 0 : 1) : between(clock, s.starts[k], s.ends[k])})`; });
  const now = belief(s, name), look = lookNow(s, name);
  const flatMap = {balls: now.map, truth: i < 3 ? now.truth : null, look: i < 3 ? look : null, option: o.option, options: o.options, ideas: o.ideas, trail: o.trail, end: o.end};
  if (i >= 3) { flatMap.balls = {...now.map}; if (o.end) { delete flatMap.balls.white; for (const b of s.shot.potted) delete flatMap.balls[b]; } }
  drawMap($("map"), flatMap);
  if (!three) { flatMap.room = false; if (i >= 3) flatMap.balls = o.at; drawMap(flat, flatMap); return false; }
  o.rolled = rolledAt(s, clock); o.robot = ROBOT && robotAt(s, clock); o.down = ROBOT && clock > s.act.t3; o.ghost = ROBOT && looseCue(s, clock);
  return three.draw(o, still.matches ? Infinity : seconds);
}

// ---- panels: filled in when a part of the shot begins, so nothing is given away early ---------------------------
const phaseButtons = PHASES.map(([id, label], k) => {
  const b = make("button", "", label); b.fill = make("i"); b.append(b.fill); $("phases").append(b);
  b.addEventListener("click", e => { const s = step(); if (!s || s.waiting) return; const r = b.getBoundingClientRect(), u = e.detail ? (e.clientX - r.left) / r.width : 0, on = phaseAt(s, clock) === k;
    clock = s.starts[k] + (on ? Math.min(0.98, u) * (s.ends[k] - s.starts[k]) : k === 1 && !playing ? 0.95 * (s.ends[1] - s.starts[1]) : k === 4 ? 0.01 : 0); picked = null; fresh = true; wake(); });
  return b;
});
const lookNow = (s, name) => { const p = s.pictures; if (!p.length) return null; const down = p.filter(q => q.why === "getting down" || q.why === "line up"), rest = p.filter(q => !down.includes(q)); return (name === "look" || name === "choose" || !down.length ? rest[0] : down[down.length - 1]) || p[0]; };
const WHERE = {main: "First look", "other side": "Other side", "closer look": "Closer look", "line up": "Lining up", "getting down": "Getting down"};
function panels(s, i) {
  const at = PHASES[i][0], plan = real(s);
  $("caption").textContent = i || s.waiting ? title(s).replace(/(\w)-(?=\w)/g, "$1\u2011") : s.n ? `Shot ${s.n + 1}` : "Break"; $("how").textContent = howPlayed(s, i);
  phaseButtons.forEach((b, k) => { b.disabled = !!s.waiting && k > 0; if (k === i) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
  showOptions(s, i); showPhoto(s, at); showOutcome(s, i);
  const b = belief(s, at), off = Object.keys(b.map).filter(k => b.truth[k]).map(k => apart(b.map[k], b.truth[k])).sort((x, y) => x - y), look = lookNow(s, at), missed = Object.keys(b.truth).filter(k => !b.map[k]);
  const words = [];
  if (off.length) words.push(`Balls placed within ${length(off[off.length >> 1])} typically, ${length(off[off.length - 1])} at worst.`);
  if (missed.length) words.push(`It has lost ${listed(missed.map(nameOf))}.`);
  if (look && look.off_mm != null) words.push(`It thinks its eyes are here; really ${length(look.off_mm)} away.`);
  if (i >= 3) $("mapnote").textContent = "Its plan in white, what the balls really did in yellow.";
  else { $("mapnote").textContent = words.join(" "); if (off.length) $("mapnote").append(" ", make("span", "", `Yellow arrows: its mistakes, drawn ${MAGNIFY} times longer.`)); }
}
function howPlayed(s, i) {
  if (s.waiting) return "";
  if (!i) return s.pictures.length > 1 ? "It looks at the table and works out where every ball is, and where it stands itself." : "It looks at the table and works out where every ball is.";
  const words = [], turned = s.aim && Math.abs(s.aim.turned_deg);
  if (i === 1) return s.plan && s.plan.push_out ? "Allowed once, right after the break: no pot looked good enough." : !s.plan && s.break ? "The rack is always the same, so it picks the break that worked best in its practice racks." : "";
  if (s.plan && s.plan.changed_mind) words.push("It changed its mind after a closer look.");
  if (turned >= 0.005) words.push(`Aim corrected by ${turned.toFixed(2)}° after looking again on the way down.`);
  const b = s.body, tube = b && b.extension ? ` with a ${Math.round(100 * b.extension)} cm extension on the cue` : "";
  if (b) words.push(!b.reached ? `A cue plays this one alone. The robot can't: ${b.reason}.` : !b.acted ? `Played by its own arms${tube}.`
    : /side spin/.test(b.acted) ? `Its arms act this one out${tube}. The balls roll as if the cue were level: it can't yet allow for the curve a raised cue adds to side spin.` : `Its arms act this one out${tube}. By its own motors it can't: ${b.acted}.`);
  return words.join(" ");
}
const speedWord = v => v < 0.95 ? "soft" : v < 1.8 ? "medium" : v < 2.7 ? "firm" : "hard";
const strike = o => [speedWord(o.speed), o.height > 0.1 ? "follow" : o.height < -0.1 ? "draw" : "", Math.abs(o.side) > 0.05 ? (o.side > 0 ? "right" : "left") + " side" : ""].filter(Boolean).join(", ");
function tipMark(o) {  // where the tip meets the cue ball
  const ns = "http://www.w3.org/2000/svg", s = document.createElementNS(ns, "svg"); s.setAttribute("viewBox", "0 0 20 20"); s.setAttribute("aria-hidden", "true");
  for (const [x, y, r, f] of [[10, 10, 9, "#f6f1e4"], [10 + 9 * o.side, 10 - 9 * o.height, 3.2, "#b3203f"]]) { const c = document.createElementNS(ns, "circle"); c.setAttribute("cx", x); c.setAttribute("cy", y); c.setAttribute("r", r); c.setAttribute("fill", f); s.append(c); }
  return s;
}
function reason(o, all, turnedDown) {  // why it was or wasn't the one, from the same two numbers the robot went by
  const c = all[0], others = all.slice(1);
  if (turnedDown) return "Turned down. Rolling the cue ball to a better spot promised more.";
  if (o === c) {
    if (!others.length) return "The only good way it found.";
    const easiest = others.every(p => p.chance <= c.chance + 0.02), best = others.every(p => p.next <= c.next + 0.02);
    return easiest && best ? "Its pick: nothing else goes in more often or leaves an easier next ball." : easiest ? "Its pick: goes in most often. Others leave an easier next ball, but miss more." : best ? "Its pick: others go in a bit more often, but none leaves an easier next ball." : "Its pick: the best balance between potting this ball and leaving the next.";
  }
  const pot = o.chance - c.chance, next = o.next - c.next;
  if (pot > 0.02) return next < -0.02 ? "Goes in more often, but leaves a harder next ball." : "Looked as good here, but came out behind on the shot after the next one.";
  if (pot < -0.02) return next > 0.02 ? "Leaves an easier next ball, but misses more often." : next < -0.02 ? "Misses more often, and leaves a harder next ball." : "Misses more often.";
  return next < -0.02 ? "Goes in as often, but leaves a harder next ball." : "Nearly as good as its pick.";
}
function showOptions(s, i) {
  const box = $("options"), p = s.plan, ways = $("ways"), why = $("why"); box.replaceChildren(); why.textContent = ways.textContent = "";
  const say = t => box.append(make("p", "empty", t));
  if (s.waiting || !i) return say(s.waiting && s.n === 0 ? "The break comes first." : "It hasn't chosen yet.");
  if (!p) return s.break ? say(`In its practice racks this break kept the turn ${percent(s.break.keeps)} of the time, and then left a shot ${percent(s.break.leaves)} of the time.`) : say("No choice recorded for this shot.");
  if (p.none) return say("Nothing it tried would go in.");
  const all = p.options || []; if (!all.length) return say(p.push_out ? `Nothing would go in from here. The spot it rolls to promises a ${percent(p.next)} pot.` : "No other shots recorded.");
  const balls = Object.keys(p.map || {}).length, lastBall = balls === 2;
  ways.textContent = p.ways ? `${p.ways} ways would pot the ${all[0].target}.${p.tested ? ` It tested the best ${p.tested}, 30 times each.` : ""}` : "";
  const head = make("div", "head"); head.append(make("span", "", p.push_out ? "Turned down" : "Best first"), make("span", "", "Goes in"), make("span", "", lastBall ? "" : "Next ball")); box.append(head);
  const explain = k => { why.textContent = reason(all[k], all, p.push_out); [...box.querySelectorAll(".option")].forEach((b, j) => b.setAttribute("aria-pressed", j === k)); };
  all.forEach((o, k) => {
    const b = make("button", "option"), where = make("span", "where"), how = make("span", "strike"), bar = make("span", "bar"), goes = make("u"), both = make("b");
    where.append(make("span", "", ((o.onto ? `into the ${o.onto}, ` : "") + o.pocket_name).replace(/^./, c => c.toUpperCase())));
    if (o.played) where.append(make("span", "tag", "Pick")); how.append(tipMark(o), `${o.how === "pot" ? "" : o.how + ", "}${strike(o)}`.replace(/^./, c => c.toUpperCase()));
    goes.style.width = percent(o.chance); both.style.width = percent(o.chance * o.next); bar.append(goes, both);
    b.append(ballIcon(o.target), where, make("span", "n a", percent(o.chance)), make("span", "n b", lastBall ? "" : percent(o.next)), how, bar);
    b.addEventListener("click", () => { setPlaying(false); const from = s.starts[1], to = s.ends[1]; clock = from + 0.95 * (to - from); picked = picked === k ? null : k; if (document.body.dataset.phase !== "choose") { const keep = picked; fresh = true; paint(0); picked = keep; } explain(picked ?? 0); wake(); });
    b.addEventListener("pointerenter", e => { if (e.pointerType === "mouse" && document.body.dataset.phase === "choose") { hovered = k; explain(k); wake(); } });
    b.addEventListener("pointerleave", () => { if (hovered === k) { hovered = null; explain(picked ?? 0); wake(); } });
    box.append(b);
  });
  explain(picked ?? 0);
}
const imgs = new Map();
function showPhoto(s, at) {
  const want = photo && s.pictures.includes(photo) ? photo : lookNow(s, at), cv = $("photo"), looks = $("looks"), c = sized(cv); looks.replaceChildren();
  if (!want) { $("photonote").textContent = "This run used the simple camera, which takes no pictures."; return; }
  const kinds = {};
  if (s.pictures.length > 1) s.pictures.forEach(p => { const kind = leanedOver(p) ? "Leaning over" : WHERE[p.why] || p.why, n = kinds[kind] = (kinds[kind] || 0) + 1, b = make("button", "", kind + (n > 1 ? " " + n : "")); b.setAttribute("aria-pressed", p === want); b.addEventListener("click", () => { photo = p; showPhoto(s, at); }); looks.append(b); });
  const balls = want.boxes.filter(b => b[0] !== "pocket").length, pockets = want.boxes.length - balls;
  $("photonote").textContent = `From ${want.eye_height.toFixed(2)} m above the floor. It found ${balls} ball${balls === 1 ? "" : "s"} and ${pockets} pocket${pockets === 1 ? "" : "s"}.`;
  let img = imgs.get(want.jpg); if (!img) { img = new Image(); img.src = "data:image/jpeg;base64," + want.jpg; imgs.set(want.jpg, img); if (imgs.size > 60) imgs.delete(imgs.keys().next().value); }
  if (!c) return;
  if (!(img.complete && img.naturalWidth)) { img.addEventListener("load", () => { if (step() === s) showPhoto(s, document.body.dataset.phase); }, {once: true}); return; }
  const {g, w, h} = c, k = Math.max(w / want.w, h / want.h), x0 = (w - want.w * k) / 2, y0 = (h - want.h * k) / 2; g.drawImage(img, x0, y0, want.w * k, want.h * k);
  g.lineWidth = 1.5; g.font = '700 12px "Sofia Sans", system-ui, sans-serif'; g.textBaseline = "middle"; g.textAlign = "center";
  for (const [name, [x1, y1, x2, y2]] of want.boxes) {
    const x = x0 + (x1 + x2) / 2 * k, y = y0 + (y1 + y2) / 2 * k, rx = (x2 - x1) / 2 * k + 3, ry = (y2 - y1) / 2 * k + 3, hole = name === "pocket";
    g.strokeStyle = hole ? "rgba(255,255,255,.5)" : "#fff"; g.beginPath(); g.ellipse(x, y, rx, ry, 0, 0, 7); g.stroke();
    if (!hole) { const wide = g.measureText(name).width + 8; g.fillStyle = "#2b0d18d9"; g.fillRect(x - wide / 2, y - ry - 17, wide, 15); g.fillStyle = "#fff"; g.fillText(name, x, y - ry - 9); }
  }
}
function showOutcome(s, i) {
  const v = $("verdict"), facts = $("facts"), cv = $("landing"), done = i === 4 && !s.waiting; facts.replaceChildren(); v.replaceChildren(); document.querySelector(".outcome").classList.toggle("seen", done);
  const plan = real(s), expects = plan && i > 1 && !done; cv.hidden = !plan || (!done && !expects); $("outcomehead").textContent = expects ? "What it expects" : "How it went";
  if (!done) { v.append(expects ? "Where the cue ball should stop" : "Not played yet"); if (expects) { facts.append(make("dt", "", "Dots are its own tries. A cross is a try that missed the pot.")); drawLanding(cv, plan, null, belief(s, "aim").map); } return; }
  const {good, text} = verdict(s), end = spotOf(s, "white"), fact = (k, t) => facts.append(make("dt", "", k), make("dd", "", t)); v.append(icon(good ? "tick" : "cross"), text);
  if (plan) {
    if (!plan.push_out) fact("It gave the pot", percent(plan.chance));
    if (end) { const off = apart(end, plan.stop), tries = plan.tries || [], nearer = tries.filter(t => apart(t, plan.stop) > off).length; fact("Cue ball stopped from its plan", length(off)); if (tries.length > 5) fact("Closer than in its own tries", `${nearer} of ${tries.length}`); }
  }
  if (s.shot.off) {
    const a = s.shot.off.aim_deg, p = s.shot.off.speed_pct;
    fact("Its stroke", `${Math.abs(a) < 0.005 ? "on line" : `${Math.abs(a).toFixed(2)}° ${a > 0 ? "left" : "right"}`}, ${Math.abs(p) < 0.05 ? "exact speed" : `${Math.abs(p).toFixed(1)}% too ${p > 0 ? "fast" : "slow"}`}`);
  }
  const next = steps[s.n + 1], then = next && next.plan;
  if (then && !then.none && !then.push_out && good) fact("Next pot", (plan && !plan.push_out ? `hoped ${percent(plan.next)}, ` : "") + `got ${percent(then.chance)}`);
  // last, because the picture gets the height that the lines above leave
  if (plan) drawLanding(cv, plan, end, Object.fromEntries(s.shot.balls.map(b => [b, spotOf(s, b)]).filter(e => e[1])));
}

// ---- every shot -------------------------------------------------------------------------------------------
function addShot(s) {
  const li = make("li"), b = make("button"), v = verdict(s), want = wantedBall(s), label = !s.n ? "Break" : s.plan && s.plan.push_out ? "Push" : v.good ? "In" : s.shot.potted.includes("white") ? "Foul" : /foul/.test(v.text) ? "Foul" : "Missed";
  b.append(ballIcon(want || "white")); if (label !== "In") b.append(make("span", "", label)); b.classList.toggle("missed", !v.good && s.n > 0); b.setAttribute("aria-label", `Shot ${s.n + 1}: ${title(s)}. ${v.text}.`); b.title = `${title(s)}. ${v.text}.`;
  b.addEventListener("click", () => go(s.n)); li.append(b); $("shots").append(li);
}
function markShot() { [...$("shots").children].forEach((li, k) => { const b = li.firstChild, on = k === cur; if (on) { b.setAttribute("aria-current", "true"); const box = $("shots"), l = li.offsetLeft - box.offsetLeft; if (l < box.scrollLeft || l + li.offsetWidth > box.scrollLeft + box.clientWidth) box.scrollLeft = l - box.clientWidth / 2; } else b.removeAttribute("aria-current"); }); }
if (!LIVE) steps.forEach(addShot);

// ---- playing -----------------------------------------------------------------------------------------------
let running = false;
function wake() { if (!running) { running = true; last = performance.now(); requestAnimationFrame(tick); } }
function tick(now) {
  const passed = Math.max(0, now - last) / 1000, seconds = Math.min(0.1, passed); last = now;
  if (playing && step()) {
    clock += Math.min(0.5, passed) * speed;  // keeps time down to 2 pictures a second; a hidden tab stands still
    if (clock > step().end) {
      if (LIVE) { shown(step()); clock = step().end; if (cur < steps.length - 1) go(cur + 1); }  // wait for the robot
      else if (cur < steps.length - 1) go(cur + 1); else { clock = step().end; setPlaying(false); }
    }
  }
  const moving = paint(seconds);
  if (LIVE) showWait();
  if (playing || moving) requestAnimationFrame(tick); else running = false;
}
function go(n, andPlay) { cur = Math.max(0, Math.min(steps.length - 1, n)); clock = 0; picked = hovered = photo = null; fresh = true; markShot(); if (andPlay !== undefined) setPlaying(andPlay); wake(); }
function setPlaying(p) { playing = p; const b = $("play"); b.classList.toggle("playing", p); b.lastElementChild.textContent = p ? "Pause" : "Play"; if (p) { picked = hovered = null; fresh = true; wake(); } }
function setView(name) { view = name; if (three) three.view(name); document.querySelectorAll("#views button").forEach(b => b.setAttribute("aria-pressed", b.dataset.view === name)); wake(); }
function toggle() { if (!LIVE && !playing && cur === steps.length - 1 && clock >= step().end) go(0); setPlaying(!playing); }
$("play").addEventListener("click", toggle);
$("prev").addEventListener("click", () => go(cur - 1)); $("next").addEventListener("click", () => go(cur + 1));
$("speed").addEventListener("click", () => { speed = {1: 2, 2: 4, 4: 0.5, 0.5: 1}[speed]; $("speed").textContent = (speed === 0.5 ? "½" : speed) + "×"; $("speed").setAttribute("aria-label", `Speed: ${speed} times`); });
document.querySelectorAll("#views button").forEach(b => b.addEventListener("click", () => setView(b.dataset.view)));
document.addEventListener("keydown", e => { if (e.ctrlKey || e.metaKey || e.altKey) return; if (e.key === "ArrowRight") go(cur + 1); else if (e.key === "ArrowLeft") go(cur - 1); else if (e.key === " " && e.target === document.body) { e.preventDefault(); toggle(); } });
$("views").hidden = !three; room.hidden = !three; flat.hidden = !!three;
if (!ROBOT) document.querySelector('[data-view="eyes"]').hidden = true;
if (three) three.onOrbit(wake);
{ const fit = new ResizeObserver(() => { if (three) three.resize(); fresh = true; wake(); }); for (const id of ["map", "photo", "landing"]) fit.observe($(id)); fit.observe(document.querySelector(".stage")); }
if (document.fonts) document.fonts.ready.then(() => { fresh = true; wake(); });

// ---- live: ask the simulator on this computer for news, and tell it what has been watched ------------------------
let finishedRack = false;
function shown(s) {
  if (s.waiting || s.shown) return;
  s.shown = true; addShot(s); markShot(); watched = s.n + 1; tellWatched();
}
let watched = 0, telling = false;
const pause = ms => new Promise(r => setTimeout(r, ms));
async function tellWatched() {  // the robot waits for this, so keep trying until it has got through
  if (telling) return;
  telling = true;
  for (let told = 0; told < watched;) {
    const now = watched;
    try { if (!(await fetch(`/shown?rack=${LIVE}&shots=${now}`, {method: "POST", signal: AbortSignal.timeout(5000)})).ok) throw 0; told = now; } catch { await pause(1000); }
  }
  telling = false;
}
let waitingSince = 0;
function showWait() {  // what is going on while there is nothing to play, and for how long
  const s = step(), on = !finishedRack && !!s && (s.waiting || (s.shown && cur === steps.length - 1 && clock >= s.end)), box = $("thinking");
  if (!on) { waitingSince = 0; box.hidden = true; return; }
  waitingSince = waitingSince || performance.now();
  const seconds = Math.floor((performance.now() - waitingSince) / 1000), text = "Looking at the table and choosing a shot" + (seconds < 5 ? "" : `, ${seconds} s`);
  box.hidden = false; if (box.textContent !== text) box.textContent = text;
}
function goLive() {
  const status = $("result"), again = $("newrack"), say = (text, on) => { if (status.textContent !== text) status.textContent = text; status.classList.toggle("live", !!on); };
  let seen = 0, summary = null;
  again.hidden = false;
  again.addEventListener("click", async () => { again.disabled = true; say("Racking the balls"); try { await fetch(`/new?rack=${LIVE}`, {method: "POST"}); location.reload(); } catch { again.disabled = false; say("The simulator has stopped"); } });
  const finished = () => {  // the last look, after the last shot, has no shot of its own
    if (summary === null) return;
    finishedRack = true;
    const end = steps[steps.length - 1]; if (end && end.waiting) { steps.pop(); if (cur >= steps.length) { cur = steps.length - 1; clock = step() ? step().end : 0; markShot(); } fresh = true; wake(); }
    if (steps.every(s => s.shown)) { say(summary); setPlaying(false); } else setTimeout(finished, 300);
  };
  (async () => {
    for (;;) {
      let news;
      try { news = await (await fetch(`/news?rack=${LIVE}&seen=${seen}`, {signal: AbortSignal.timeout(30000)})).json(); } catch { say("Lost the simulator, trying again"); await pause(2000); continue; }  // the connection can die without a word, as when a laptop slept
      if (news.rack !== LIVE) { location.reload(); return; }
      say("Live", true);
      const joining = seen === 0 && news.events.filter(e => e.kind === "shot").length > 0;  // opened, or reloaded, part way through
      seen += news.events.length;
      for (const e of news.events) {
        const before = step(), s = feed(e); if (!s) continue;
        if (steps[s.n - 1] && !steps[s.n - 1].waiting) { const p = steps[s.n - 1]; if (p.act) here = ended(p); }
        prepare(s);
        if (joining) continue;
        if (steps.length === 1 && !before) go(0, true); else if (s.n === cur) { fresh = true; wake(); }
      }
      if (joining) { steps.forEach(s => { if (!s.waiting && s.n < steps.length - 1) shown(s); }); go(steps.length - 1, true); }
      if (news.summary !== null) { summary = news.summary; finished(); return; }
    }
  })();
}

{
  const [, game, more] = /^Mr\. 147 plays (.*?)(?:, (?:head|simple) camera)?()$/.exec(DATA.title) || [, DATA.title, ""]; $("game").textContent = game.replace(": rack ", ", rack ") + more + ", simulated"; document.title = "Mr. 147 " + game;
  const own = steps.filter(s => s.body && s.body.reached && !s.body.acted).length, note = $("realnote");
  note.textContent = "This is a simulation: there is no real robot yet. " + (!ROBOT ? "" : (LIVE ? "" : `The robot's own motors played ${own} of these ${steps.length} shots. `) + "Most of its swings are a real motor simulation. The breaks and some side spin shots are only acted out. Walking and getting down are only drawn.");
  if (!LIVE) $("result").textContent = DATA.summary || "";
}
if (steps.length) go(0); else drawMap($("map"), {balls: {}});
if (LIVE) goLive();
