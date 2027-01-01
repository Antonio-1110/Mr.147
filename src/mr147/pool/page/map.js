// The table from above, drawn flat: the robot's map, and the close-up of where the cue ball stopped.
const T = DATA.table, THINKS = "#ffffff", REALLY = "#ffd23f";
const MAGNIFY = 50;  // the robot's mistakes are fractions of a millimetre: arrows are drawn this much longer
const RAIL = 125, ROOM = 400;  // mm of rail, and of floor, round the cloth

function sized(cv) {  // fit the drawing to the canvas's place on the page; null when it isn't shown
  const w = cv.clientWidth, h = cv.clientHeight, dpr = Math.min(2, window.devicePixelRatio || 1);
  if (!w || !h) return null;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  return {g, w, h};
}
const clothOnMap = (() => {  // the hall's cloth, dark enough for white lines
  const hex = (DATA.colours || {}).cloth || "#1f6f8b", c = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
  const light = (0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]) / 255, k = Math.min(1, 0.33 / light);
  return `rgb(${c.map(v => Math.round(v * k)).join()})`;
})();

// a pen that works in table millimetres. box: [x0, y0, x1, y1] to show
function pen(cv, box) {
  const c = sized(cv); if (!c) return null;
  const {g, w, h} = c, s = Math.min(w / (box[2] - box[0]), h / (box[3] - box[1])), mx = (box[0] + box[2]) / 2, my = (box[1] + box[3]) / 2;
  const X = x => w / 2 + (x - mx) * s, Y = y => h / 2 - (y - my) * s;
  const path = (pts, close) => { g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))); if (close) g.closePath(); };
  const p = {g, w, h, s, X, Y, path,
    line(pts, colour, wide = 2, dash = null, alpha = 1) {
      if (pts.length < 2) return; g.save(); g.lineJoin = g.lineCap = "round"; g.globalAlpha = alpha; if (dash) { g.setLineDash(dash); g.lineCap = "butt"; }
      path(pts); g.lineWidth = wide; g.strokeStyle = colour; g.stroke(); g.restore(); },
    dot(at, r, fill, stroke, wide = 1.5) { g.beginPath(); g.arc(X(at[0]), Y(at[1]), r, 0, 7); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = wide; g.stroke(); } },
    cross(at, r, colour) { const x = X(at[0]), y = Y(at[1]); g.beginPath(); g.moveTo(x - r, y - r); g.lineTo(x + r, y + r); g.moveTo(x + r, y - r); g.lineTo(x - r, y + r); g.lineWidth = 1.5; g.strokeStyle = colour; g.stroke(); },
    ball(id, at, r = Math.max(5, T.ball_r * s), alpha = 1) { g.save(); g.globalAlpha = alpha; paintBall(g, id, X(at[0]), Y(at[1]), r); g.restore(); },
    text(t, x, y, colour = THINKS, size = 12, align = "left") { g.font = `600 ${size}px "Sofia Sans", system-ui, sans-serif`; g.textAlign = align; g.textBaseline = "middle"; g.fillStyle = colour; g.fillText(t, x, y); },
    arrow(a, b, colour) {
      const x1 = X(a[0]), y1 = Y(a[1]), x2 = X(b[0]), y2 = Y(b[1]), d = Math.hypot(x2 - x1, y2 - y1); if (d < 2) return;
      const ux = (x2 - x1) / d, uy = (y2 - y1) / d, n = Math.min(6, d * .6); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2);
      g.moveTo(x2 - n * (ux + uy * .6), y2 - n * (uy - ux * .6)); g.lineTo(x2, y2); g.lineTo(x2 - n * (ux - uy * .6), y2 - n * (uy + ux * .6));
      g.strokeStyle = colour; g.lineWidth = 2; g.stroke(); },
    table() {
      const L = T.length / 2, W = T.width / 2, R = RAIL, r = 45 * s;
      g.fillStyle = (DATA.colours || {}).rail || "#3a2016"; g.beginPath();
      const x0 = X(-L - R), y0 = Y(W + R), x1 = X(L + R), y1 = Y(-W - R);
      g.moveTo(x0 + r, y0); g.arcTo(x1, y0, x1, y1, r); g.arcTo(x1, y1, x0, y1, r); g.arcTo(x0, y1, x0, y0, r); g.arcTo(x0, y0, x1, y0, r); g.closePath(); g.fill();
      g.fillStyle = clothOnMap; g.fillRect(X(-L - 50), Y(W + 50), (T.length + 100) * s, (T.width + 100) * s);
      g.fillStyle = "rgba(0,0,0,.3)"; g.fillRect(X(-L - 50), Y(W + 50), (T.length + 100) * s, (T.width + 100) * s);
      g.fillStyle = clothOnMap; path(T.cushions || [[-L, -W], [L, -W], [L, W], [-L, W]], true); g.fill();
      T.pockets.forEach((q, i) => p.dot(q, Math.max(2, (T.pocket_r ? T.pocket_r[i] : T.corner_r) * s), "#0a0306"));
    }};
  return p;
}
function paintBall(g, id, x, y, r) {
  g.save(); g.beginPath(); g.arc(x, y, r, 0, 7); g.clip();
  const n = +id, stripe = n > 8, colour = id === "white" ? "#f6f1e4" : COLOURS[stripe ? n - 8 : n];
  g.fillStyle = stripe ? "#f6f1e4" : colour; g.fillRect(x - r, y - r, 2 * r, 2 * r);
  if (stripe) { g.fillStyle = colour; g.fillRect(x - r, y - r * .6, 2 * r, r * 1.2); }
  if (id !== "white" && r > 5.5) {
    g.fillStyle = "#fff"; g.beginPath(); g.arc(x, y, r * .56, 0, 7); g.fill();
    g.fillStyle = "#111"; g.font = `700 ${r * .95}px "Sofia Sans", system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(id, x, y + r * .06);
  }
  g.restore(); g.beginPath(); g.arc(x, y, r, 0, 7); g.lineWidth = 1; g.strokeStyle = "rgba(0,0,0,.5)"; g.stroke();
}
const ballIcon = (id, size = 26) => {
  const c = document.createElement("canvas"), d = Math.min(3, (window.devicePixelRatio || 1) * 1.5); c.width = c.height = size * d; c.className = "ball"; c.style.width = c.style.height = size + "px";
  const g = c.getContext("2d"); g.scale(d, d); paintBall(g, id, size / 2, size / 2, size / 2 - 1); c.setAttribute("role", "img"); c.setAttribute("aria-label", id === "white" ? "cue ball" : "the " + id); return c;
};

// The robot's map. m: {balls, truth, look, plan, option, options, ideas, trail, room}
function drawMap(cv, m) {
  const L = T.length / 2 + RAIL, W = T.width / 2 + RAIL, room = m.room === false ? 40 : ROOM, p = pen(cv, [-L - room, -W - room, L + room, W + room]);
  if (!p) return;
  const {g, X, Y, s} = p, look = m.look;
  if (look && look.eye) {  // what the camera could see from where the robot thinks it stands
    const a = look.facing * Math.PI / 180, half = look.view * Math.PI / 360, far = 5000, [x, y] = look.eye;
    g.beginPath(); g.moveTo(X(x), Y(y)); for (const k of [-half, 0, half]) g.lineTo(X(x + far * Math.cos(a + k)), Y(y + far * Math.sin(a + k))); g.closePath(); g.fillStyle = "rgba(255,255,255,.07)"; g.fill();
  }
  p.table();
  if (look && look.eye) {
    g.save(); g.beginPath(); g.rect(0, 0, p.w, p.h); g.clip();
    const a = look.facing * Math.PI / 180, half = look.view * Math.PI / 360, [x, y] = look.eye, edge = 10;
    for (const k of [-half, half]) p.line([[x, y], [x + 5000 * Math.cos(a + k), y + 5000 * Math.sin(a + k)]], THINKS, 1, [2, 4], .5);
    g.translate(Math.max(edge, Math.min(p.w - edge, X(x))), Math.max(edge, Math.min(p.h - edge, Y(y)))); g.rotate(-a); g.fillStyle = THINKS;  // its head, facing that way
    g.beginPath(); g.arc(0, 0, 8, 0, 7); g.fill(); g.fillStyle = "#2b0d18"; g.beginPath(); g.arc(3.5, -3, 1.9, 0, 7); g.arc(3.5, 3, 1.9, 0, 7); g.fill(); g.restore();
  }
  for (const path of m.ideas || []) p.line(path, THINKS, 1, null, .2);
  const shown = o => { p.line(o.ball_path || [], THINKS, 2.2); p.line(o.path, THINKS, 2, [6, 4]); };
  for (const o of m.options || []) if (o !== m.option) { p.line(o.path, THINKS, 1.2, [4, 4], .55); p.line(o.ball_path || [], THINKS, 1.2, null, .55); }
  if (m.option) {
    for (const [x, y, ok] of m.option.tries || []) ok ? p.dot([x, y], 1.8, "rgba(255,255,255,.75)") : p.cross([x, y], 2.5, "rgba(255,255,255,.9)");
    shown(m.option); p.dot(m.option.stop, Math.max(5, T.ball_r * s), null, THINKS, 2);
  }
  for (const t of m.trail || []) p.line(t, REALLY, 2.6);
  for (const b in m.balls) p.ball(b, m.balls[b]);
  if (m.truth) for (const b in m.truth) {
    const at = m.balls[b], is = m.truth[b];
    if (!at) { g.save(); g.setLineDash([3, 3]); p.dot(is, 9, null, REALLY, 2); g.restore(); continue; }  // it missed this one
    p.arrow(at, [at[0] + (is[0] - at[0]) * MAGNIFY, at[1] + (is[1] - at[1]) * MAGNIFY], REALLY);
  }
  if (m.end) p.ball("white", m.end);
  if (m.end) p.dot(m.end, Math.max(6, T.ball_r * s) + 2, null, REALLY, 2.5);
}

// Close up: where the cue ball should have stopped, where it stopped in the robot's tries, and where it did.
function drawLanding(cv, o, real, balls) {
  const pts = [o.stop, ...(real ? [real] : [])], tries = o.tries || [];
  const far = tries.map(t => Math.hypot(t[0] - o.stop[0], t[1] - o.stop[1])).sort((a, b) => a - b);
  const near = tries.filter(t => Math.hypot(t[0] - o.stop[0], t[1] - o.stop[1]) <= (far[Math.floor(far.length * .9)] || 0));
  pts.push(...near);
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), pad = 75, mid = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
  const hw = Math.max(220, (Math.max(...xs) - Math.min(...xs)) / 2 + pad), hh = Math.max(110, (Math.max(...ys) - Math.min(...ys)) / 2 + pad);
  const p = pen(cv, [mid[0] - hw, mid[1] - hh, mid[0] + hw, mid[1] + hh]); if (!p) return;
  const r = T.ball_r * p.s; p.table();
  for (const b in balls || {}) if (b !== "white") p.ball(b, balls[b], r);
  for (const [x, y, ok] of tries) ok ? p.dot([x, y], 3, "rgba(255,255,255,.7)") : p.cross([x, y], 3.5, "rgba(255,255,255,.9)");
  if (real) p.ball("white", real, r);
  p.g.setLineDash([5, 4]); p.dot(o.stop, r, null, THINKS, 2.5); p.g.setLineDash([]);
  if (real) { p.dot(real, r + 1.5, null, REALLY, 3); p.line([o.stop, real], REALLY, 2.5); }
}
