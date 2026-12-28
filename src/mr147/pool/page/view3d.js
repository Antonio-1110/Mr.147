// The hall, table, balls and robot in 3D (three.js r128, from a CDN).
// make3D(canvas, DATA, ball colours, table colours) gives {draw(state), resize(), view(name), ...}. Lengths are metres, z up.
function make3D(cv3, DATA, ballColours, tableColours) {
  const T = DATA.table, R = DATA.robot, mm = 0.001, Z0 = R ? R.cloth_height : 0.78, br = T.ball_r * mm;
  const L = T.length * mm / 2, W = T.width * mm / 2, RW = R ? R.rail_width : 0.16, HALL = "#210a13";
  const gl = new THREE.WebGLRenderer({canvas: cv3, antialias: true, powerPreference: "high-performance"});
  gl.setPixelRatio(Math.min(window.innerWidth < 901 ? 1.75 : 2, window.devicePixelRatio || 1));
  gl.shadowMap.enabled = true; gl.shadowMap.type = THREE.PCFSoftShadowMap;
  gl.outputEncoding = THREE.sRGBEncoding; gl.toneMapping = THREE.ACESFilmicToneMapping; gl.toneMappingExposure = 0.95;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(HALL); scene.fog = new THREE.Fog(HALL, 5, 11);  // (r128 paints these two as they are)
  const cam = new THREE.PerspectiveCamera(36, 16 / 9, 0.05, 40); cam.up.set(0, 0, 1); cam.position.set(-1.2, -4.4, 2.9);
  const orbit = new THREE.OrbitControls(cam, cv3); orbit.target.set(0, 0, Z0); orbit.minDistance = 0.5; orbit.maxDistance = 7;
  orbit.maxPolarAngle = Math.PI / 2 - 0.03; orbit.enableDamping = false; orbit.enablePan = false;
  const linear = c => new THREE.Color(c).convertSRGBToLinear();
  const paint = (c, rough = 0.6, more = {}) => new THREE.MeshStandardMaterial({color: linear(c), roughness: rough, ...more});
  const add = (geo, mat, parent = scene, cast = true) => { const m = new THREE.Mesh(geo, mat); m.castShadow = cast; m.receiveShadow = true; parent.add(m); return m; };
  const drawn = (w, h, f) => { const c = document.createElement("canvas"); c.width = w; c.height = h; f(c.getContext("2d"), w, h); const t = new THREE.CanvasTexture(c); t.encoding = THREE.sRGBEncoding; t.anisotropy = 8; return t; };
  const noise = (w, h, strength, streaks = 1) => drawn(w, h, g => {  // cloth, carpet, wood grain: grey speckle to multiply a colour with
    let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, d = g.createImageData(w, h);
    for (let y = 0; y < h; y++) { let v = 0; for (let x = 0; x < w; x++) { if (x % streaks === 0) v = 255 - rnd() * strength; const i = 4 * (y * w + x); d.data[i] = d.data[i+1] = d.data[i+2] = v; d.data[i+3] = 255; } }
    g.putImageData(d, 0, 0); });
  const tiled = (t, x, y) => { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(x, y); return t; };

  // ---- light: a lamp over the table, a dim hall, and soft boxes that only show as reflections
  scene.add(new THREE.HemisphereLight(0xffe9dc, 0x4a2430, 0.5));
  const lamp = new THREE.SpotLight(0xfff0dc, 1.15, 0, 0.86, 0.65, 0); lamp.position.set(0.2, -0.35, 3.9); lamp.target.position.set(0, 0, Z0);
  lamp.castShadow = true; lamp.shadow.mapSize.set(2048, 2048); lamp.shadow.camera.near = 1; lamp.shadow.camera.far = 6; lamp.shadow.bias = -0.0004; lamp.shadow.radius = 4;
  scene.add(lamp, lamp.target);
  const front = new THREE.DirectionalLight(0xffdcc8, 0.4); front.position.set(-2, -5, 2.6); const back = new THREE.DirectionalLight(0xc9d4ff, 0.45); back.position.set(3, 4, 3); scene.add(front, back);
  {
    const hall = new THREE.Scene(), glow = (x, y, z, w, h, power) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({color: new THREE.Color(power, power * 0.94, power * 0.84), side: THREE.DoubleSide})); m.position.set(x, y, z); m.lookAt(0, 0, 0); hall.add(m); };
    hall.add(new THREE.Mesh(new THREE.SphereGeometry(9, 16, 12), new THREE.MeshBasicMaterial({color: linear("#5d3a44"), side: THREE.BackSide})));
    glow(0, 0, 3, 2.6, 0.9, 9); glow(-6, -3, 2, 1.5, 3, 2.2); glow(5, 5, 2, 1.5, 3, 1.6);
    const pm = new THREE.PMREMGenerator(gl); scene.environment = pm.fromScene(hall, 0.02, 0.1, 20).texture; pm.dispose();
  }
  add(new THREE.CircleGeometry(12, 48), paint("#43182a", 0.95, {map: tiled(noise(256, 256, 90), 60, 60), envMapIntensity: 0.3}), scene, false);

  // ---- table
  const outline = (T.cushions || [[-T.length/2, -T.width/2], [T.length/2, -T.width/2], [T.length/2, T.width/2], [-T.length/2, T.width/2]]).map(p => [p[0] * mm, p[1] * mm]);
  const pockets = T.pockets.map(([x, y], i) => ({x: x * mm, y: y * mm, r: (T.pocket_r ? T.pocket_r[i] : Math.abs(x) < 1 ? T.side_r : T.corner_r) * mm}));
  const nap = tiled(noise(256, 256, 34), 5, 5);
  const deep = new THREE.Color(tableColours.cloth), pale = Math.min(1, 0.4 / (0.3 * deep.r + 0.59 * deep.g + 0.11 * deep.b)); deep.multiplyScalar(pale);  // a pale cloth a bit darker, for the white lines
  const cloth = paint(deep, 0.95, {map: nap, envMapIntensity: 0.2}), nose = paint(deep.clone().multiplyScalar(0.86), 0.95, {envMapIntensity: 0.2});
  const timber = tableColours.rail === "#060606" ? "#1b1512" : tableColours.rail, grain = tiled(noise(256, 256, 60, 64), 1.2, 6);
  const wood = paint(timber, 0.32, {map: grain, envMapIntensity: 0.45}), black = new THREE.MeshBasicMaterial({color: 0x030102}), leather = paint("#17100f", 0.5), brass = paint("#c9a25e", 0.3, {metalness: 0.9});
  const shape = pts => new THREE.Shape(pts.map(p => new THREE.Vector2(p[0], p[1])));
  add(new THREE.ShapeGeometry(shape(outline)), cloth, scene, false).position.z = Z0;
  const opening = [], RAIL_TOP = 0.038, runs = [];  // the hole in the wooden rail: along the cushions, round the back of each pocket
  outline.forEach((p, i) => {
    opening.push(p); const q = outline[(i + 1) % outline.length], mx = (p[0] + q[0]) / 2, my = (p[1] + q[1]) / 2;
    if (Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.06) return;
    const hole = pockets.find(k => Math.hypot(k.x - mx, k.y - my) < 0.045);
    if (!hole) { runs.push([p, q]); return; }
    const a = Math.atan2(p[1] - hole.y, p[0] - hole.x); let turn = Math.atan2(q[1] - hole.y, q[0] - hole.x) - a; while (turn <= 0) turn += 2 * Math.PI;
    const rim = [];
    for (let k = 0; k <= 20; k++) { const at = [hole.x + hole.r * Math.cos(a + turn * k / 20), hole.y + hole.r * Math.sin(a + turn * k / 20)]; if (k && k < 20) opening.push(at); rim.push(new THREE.Vector3(at[0], at[1], Z0 + RAIL_TOP + 0.001)); }
    add(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(rim), 24, 0.008, 8, false), leather);  // the leather lip round the back of the pocket
  });
  const outer = (dx, dy, r) => { const s = new THREE.Shape(); s.moveTo(-dx + r, -dy); s.lineTo(dx - r, -dy); s.quadraticCurveTo(dx, -dy, dx, -dy + r); s.lineTo(dx, dy - r); s.quadraticCurveTo(dx, dy, dx - r, dy); s.lineTo(-dx + r, dy); s.quadraticCurveTo(-dx, dy, -dx, dy - r); s.lineTo(-dx, -dy + r); s.quadraticCurveTo(-dx, -dy, -dx + r, -dy); return s; };
  const slab = (dx, dy, r, deep, top, mat, bevel = 0.012) => { const m = add(new THREE.ExtrudeGeometry(outer(dx - bevel, dy - bevel, r), {depth: deep - 2 * bevel, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 4, curveSegments: 20}), mat); m.position.z = top - deep + bevel; return m; };
  const rail = outer(L + RW, W + RW, 0.09); rail.holes.push(new THREE.Path(opening.map(p => new THREE.Vector2(p[0], p[1]))));
  add(new THREE.ExtrudeGeometry(rail, {depth: RAIL_TOP + 0.05, bevelEnabled: false, curveSegments: 20}), wood).position.z = Z0 - 0.05;
  for (const [p, q] of runs) {  // cloth-covered cushions on top of that opening's edge
    const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < 0.2) continue;
    const n = [(q[1] - p[1]) / d, -(q[0] - p[0]) / d], out = n[0] * p[0] + n[1] * p[1] > 0 ? 1 : -1, w = 0.05 * out;
    add(new THREE.ExtrudeGeometry(shape([p, q, [q[0] + n[0] * w, q[1] + n[1] * w], [p[0] + n[0] * w, p[1] + n[1] * w]]), {depth: RAIL_TOP + 0.001, bevelEnabled: false}), nose).position.z = Z0;
    const lip = add(new THREE.BoxGeometry(d, 0.004, 0.012), nose); lip.position.set((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, Z0 + RAIL_TOP - 0.008); lip.rotation.z = Math.atan2(q[1] - p[1], q[0] - p[0]);
  }
  for (const k of pockets) { const m = add(new THREE.CircleGeometry(k.r, 40), black, scene, false); m.position.set(k.x, k.y, Z0 + 0.0008); m.receiveShadow = false; }
  slab(L + RW, W + RW, 0.09, 0.09, Z0 - 0.045, wood); slab(L + RW - 0.05, W + RW - 0.05, 0.07, 0.17, Z0 - 0.13, wood); slab(L + RW - 0.02, W + RW - 0.02, 0.08, 0.03, Z0 - 0.29, wood);
  const turnedLeg = [[0.055, 0], [0.1, 0], [0.1, 0.05], [0.062, 0.08], [0.058, 0.12], [0.085, 0.22], [0.1, 0.32], [0.092, 0.38], [0.066, 0.41], [0.105, 0.44], [0.105, Z0 - 0.3]].map(p => new THREE.Vector2(...p));
  for (const x of [-L * 0.76, L * 0.76]) for (const y of [-W * 0.66, W * 0.66]) { const m = add(new THREE.LatheGeometry(turnedLeg, 32), wood); m.rotation.x = Math.PI / 2; m.position.set(x, y, 0); }
  const pearl = paint("#f1e7d2", 0.25), diamond = (x, y) => { const m = add(new THREE.CircleGeometry(0.009, 4), pearl, scene, false); m.position.set(x, y, Z0 + RAIL_TOP + 0.0015); };
  for (let i = 1; i < 8; i++) if (i !== 4) for (const s of [-1, 1]) diamond(-L + i * L / 4, s * (W + 0.105));
  for (let i = 1; i < 4; i++) for (const s of [-1, 1]) diamond(s * (L + 0.105), -W + i * W / 2);

  // ---- balls
  const skin = id => drawn(512, 256, g => {
    g.fillStyle = "#f4efe0"; g.fillRect(0, 0, 512, 256);
    if (id === "white") { g.fillStyle = "#c33"; for (const [x, y] of [[128, 128], [384, 128], [0, 128], [512, 128], [256, 128]]) { g.beginPath(); g.arc(x, y, 7, 0, 7); g.fill(); } return; }
    const n = +id; g.fillStyle = ballColours[n > 8 ? n - 8 : n]; if (n > 8) g.fillRect(0, 62, 512, 132); else g.fillRect(0, 0, 512, 256);
    for (const x of [128, 384]) { g.fillStyle = "#fff"; g.beginPath(); g.arc(x, 128, 36, 0, 7); g.fill(); g.fillStyle = "#111"; g.font = "700 48px 'Sofia Sans', Arial, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(id, x, 131); }
  });
  const balls = {}, ballShape = new THREE.SphereGeometry(br, 40, 28);
  const ballFor = id => balls[id] || (balls[id] = add(ballShape, new THREE.MeshStandardMaterial({map: skin(id), roughness: 0.08, envMapIntensity: 0.9})));  // made when first seen: a live page starts empty
  const start = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.7, 0.5, 0));

  // ---- lines on the cloth: white for what the robot thinks, yellow for what happened (each with a dark edge)
  const inks = {}, ink = (colour, alpha) => inks[colour + alpha] || (inks[colour + alpha] = new THREE.MeshBasicMaterial({color: linear(colour), transparent: true, opacity: alpha, toneMapped: false, fog: false, depthWrite: false, side: THREE.DoubleSide}));
  function strip(paths, wide, dash) {  // flat ribbons in one piece; drawRange cuts it short to let it grow
    const v = [];
    for (const path of paths) for (let i = 1; i < path.length; i++) {
      const [ax, ay] = path[i-1], [bx, by] = path[i], d = Math.hypot(bx - ax, by - ay) * mm; if (d < 1e-5) continue;
      const n = dash ? Math.max(1, Math.round(d / dash)) : 1, ux = (bx - ax) * mm / d, uy = (by - ay) * mm / d, ox = -uy * wide / 2, oy = ux * wide / 2;
      for (let k = 0; k < n; k++) {
        const s = d * k / n, e = d * (k + (dash ? 0.58 : 1)) / n + (dash ? 0 : wide * 0.3), x1 = ax * mm + ux * s, y1 = ay * mm + uy * s, x2 = ax * mm + ux * e, y2 = ay * mm + uy * e;
        v.push(x1 + ox, y1 + oy, 0, x1 - ox, y1 - oy, 0, x2 + ox, y2 + oy, 0, x2 + ox, y2 + oy, 0, x1 - ox, y1 - oy, 0, x2 - ox, y2 - oy, 0);
      }
    }
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3)); return g;
  }
  const lay = (group, geo, mat, height, order) => { const m = new THREE.Mesh(geo, mat); m.position.z = Z0 + height; m.renderOrder = order; m.frustumCulled = false; group.add(m); return m; };
  function inked(group, paths, colour, wide, dash, order) { lay(group, strip(paths, wide + 0.007, 0), ink("#10040a", 0.3), 0.0012, order); return lay(group, strip(paths, wide, dash), ink(colour, 1), 0.0016, order + 1); }
  const ring = (group, at, colour, order, r = br) => { const m = lay(group, new THREE.RingGeometry(r * 0.8, r * 1.02, 40), ink(colour, 1), 0.0018, order); m.position.x = at[0] * mm; m.position.y = at[1] * mm; return m; };
  const wipe = g => { for (const c of g.children) c.geometry.dispose(); g.clear(); };
  const layer = () => { const g = new THREE.Group(); scene.add(g); return g; };
  const ideas = layer(), others = layer(), chosen = layer(), tries = layer(), trail = layer(), seen = {};
  const changed = (name, key) => { const same = seen[name] && seen[name].length === key.length && seen[name].every((k, i) => k === key[i]); seen[name] = key; return !same; };
  function showLines(s) {
    // state: ideas [[path]], ideasGrown 0..1, options, option, triesShown 0..1, trail [[path]]
    if (changed("ideas", [s.ideas])) { wipe(ideas); if (s.ideas && s.ideas.length) lay(ideas, strip(s.ideas, 0.004, 0), ink("#ffffff", 0.3), 0.001, 1); }
    if (ideas.children[0]) { const g = ideas.children[0].geometry, all = g.attributes.position.count / 6; g.setDrawRange(0, 6 * Math.round(all * (s.ideasGrown ?? 1))); }
    if (changed("others", [s.options, s.option])) { wipe(others); for (const o of s.options || []) if (o !== s.option) { lay(others, strip([o.path], 0.006, 0.05), ink("#ffffff", 0.6), 0.0013, 2); if (o.ball_path) lay(others, strip([o.ball_path], 0.006, 0), ink("#ffffff", 0.6), 0.0013, 2); } }
    if (changed("chosen", [s.option])) { wipe(chosen); wipe(tries); const o = s.option; if (o) {
      if (o.ball_path && o.ball_path.length) inked(chosen, [o.ball_path], "#ffffff", 0.011, 0, 4);
      inked(chosen, [o.path], "#ffffff", 0.010, 0.055, 4); ring(chosen, o.stop, "#ffffff", 6);
      for (const [x, y, ok] of o.tries || []) { const m = ok ? lay(tries, new THREE.CircleGeometry(0.0085, 12), ink("#ffffff", 0.75), 0.0014, 3) : lay(tries, strip([[[-13, -13], [13, 13]], [[-13, 13], [13, -13]]], 0.006, 0), ink("#ffffff", 0.95), 0.0015, 3); m.position.x = x * mm; m.position.y = y * mm; }
    } }
    const n = Math.round(tries.children.length * (s.triesShown ?? 1)); tries.children.forEach((m, i) => { m.visible = i < n; });
    if (changed("trail", [s.trail, s.trailLength || 0])) { wipe(trail); if (s.trail) { inked(trail, s.trail, "#ffd23f", 0.012, 0, 7); if (s.end) ring(trail, s.end, "#ffd23f", 9, br * 1.35); } }
  }

  // ---- robot: the joints are the simulator's, the shells over them are drawn here by name
  const joints = [], base = new THREE.Group(); let eyeLink = null, cueLink = null, tube = null, headLink = null; scene.add(base);
  const shell = paint("#f2efec", 0.28, {metalness: 0.05}), dark = paint("#25191d", 0.42, {metalness: 0.45}), glass = paint("#12080c", 0.06, {metalness: 0.2}), glow = new THREE.MeshBasicMaterial({color: linear("#fff4dc"), toneMapped: false}), rubber = paint("#1b1215", 0.8);
  const turned = (o, xyz, rpy) => { o.position.set(...xyz); o.rotation.set(rpy[0], rpy[1], rpy[2], "ZYX"); return o; };
  const lathe = (pts, mat, parent, flat = 1) => { const g = new THREE.LatheGeometry(pts.map(p => new THREE.Vector2(p[0], p[1])), 44); g.rotateX(Math.PI / 2); if (flat !== 1) { g.scale(flat, 1, 1); g.computeVertexNormals(); } return add(g, mat, parent); };
  const orb = (r, mat, parent, at = [0, 0, 0]) => { const m = add(new THREE.SphereGeometry(r, 32, 24), mat, parent); m.position.set(...at); return m; };
  const barrel = (r, long, mat, parent, axis = "z") => { const g = new THREE.CylinderGeometry(r, r, long, 32); if (axis === "z") g.rotateX(Math.PI / 2); if (axis === "x") g.rotateZ(Math.PI / 2); return add(g, mat, parent); };
  const rod = (a, b, r, mat, parent) => { const p = new THREE.Vector3(...a), q = new THREE.Vector3(...b), m = add(new THREE.CylinderGeometry(r, r, p.distanceTo(q), 14), mat, parent); m.position.copy(p).add(q).multiplyScalar(0.5); m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), q.sub(p).normalize()); orb(r, mat, parent, a); orb(r, mat, parent, b); };
  const waistcoat = () => {
    const map = drawn(1024, 512, (g, w, h) => {  // round the body: x = angle, the front in the middle
      g.fillStyle = "#6e1f38"; g.fillRect(0, 0, w, h); const f = w / 2, y = v => h * (1 - v);
      g.fillStyle = "#f4f1ee"; g.beginPath(); g.moveTo(f - 125, 0); g.lineTo(f, y(0.42)); g.lineTo(f + 125, 0); g.fill();
      g.strokeStyle = "#4a1023"; g.lineWidth = 9; g.beginPath(); g.moveTo(f - 125, 0); g.lineTo(f, y(0.42)); g.lineTo(f + 125, 0); g.moveTo(f, y(0.42)); g.lineTo(f, h); g.stroke();
      g.fillStyle = "#f3d9a4"; for (const v of [0.36, 0.26, 0.16]) { g.beginPath(); g.arc(f + 16, y(v), 7, 0, 7); g.fill(); }
      g.fillStyle = "#f4f1ee"; g.font = "800 120px 'Sofia Sans', Arial, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
      for (const x of [0, w]) g.fillText("147", x, y(0.55));
    });
    map.wrapS = THREE.RepeatWrapping; map.offset.x = 0.25; return new THREE.MeshStandardMaterial({map, roughness: 0.75, envMapIntensity: 0.5});
  };
  const arm = (r1, r2, long, parent) => { lathe([[0.001, 0.005], [r1 * 0.8, 0], [r1, -0.03], [(r1 + r2) / 2 * 1.02, -long * 0.55], [r2, -long + 0.02], [r2 * 0.85, -long], [0.001, -long]], shell, parent); barrel(r1 * 0.9, 0.012, dark, parent).position.z = -long * 0.62; };
  const shells = {
    base: g => { lathe([[0.001, 0.2], [0.09, 0.2], [0.15, 0.185], [0.195, 0.14], [0.205, 0.09], [0.205, 0.045], [0.19, 0.035], [0.001, 0.035]], shell, g); barrel(0.206, 0.018, dark, g).position.z = 0.075; barrel(0.17, 0.04, rubber, g).position.z = 0.02; },
    column: g => { lathe([[0.085, 0.19], [0.062, 0.23], [0.052, 0.34], [0.052, 0.66], [0.066, 0.74], [0.07, 0.8], [0.001, 0.8]], dark, g); barrel(0.054, 0.006, shell, g).position.z = 0.5; },
    waist: g => orb(0.078, dark, g),
    torso: g => {
      lathe([[0.06, 0.03], [0.088, 0.05], [0.098, 0.12], [0.118, 0.22], [0.135, 0.31], [0.132, 0.37], [0.105, 0.42], [0.055, 0.452], [0.001, 0.455]], waistcoat(), g, 0.72);
      barrel(0.036, 0.4, dark, g, "y").position.z = 0.40; lathe([[0.04, 0.44], [0.034, 0.47], [0.034, 0.55], [0.001, 0.55]], dark, g);
      for (const s of [-1, 1]) { const b = new THREE.ConeGeometry(0.019, 0.042, 20); b.rotateX(s * Math.PI / 2); b.scale(0.5, 1, 1); add(b, dark, g).position.set(0.057, s * 0.02, 0.447); } orb(0.009, dark, g, [0.062, 0, 0.447]);
    },
    head: g => {
      const skull = new THREE.SphereGeometry(0.1, 40, 32); skull.scale(0.86, 0.86, 1); add(skull, shell, g).position.z = 0.09;
      const face = new THREE.SphereGeometry(0.1, 36, 24, 0, Math.PI * 2, 0, 0.95); face.rotateZ(-Math.PI / 2); face.scale(0.9, 0.86, 0.74); add(face, glass, g).position.set(0.0005, 0, 0.09);
      for (const s of [-1, 1]) { const e = add(new THREE.SphereGeometry(0.0135, 20, 16), glow, g, false); e.scale.set(0.4, 1, 1.35); e.position.set(0.084, s * 0.03, 0.097); const ear = barrel(0.03, 0.02, dark, g, "y"); ear.position.set(0, s * 0.086, 0.09); }
    },
    hand: g => { const m = add(new THREE.SphereGeometry(0.036, 24, 18), dark, g); m.scale.set(0.75, 1.05, 1.1); m.position.z = -0.042; },
    right_hand: g => { shells.hand(g); for (let i = 0; i < 4; i++) { const f = add(new THREE.TorusGeometry(0.0225, 0.0088, 12, 24), dark, g); f.rotation.x = Math.PI / 2; f.position.set(0, -0.03 + i * 0.02, -0.08); } },
    left_hand: g => { shells.hand(g); for (const [y, l] of [[-0.03, 0.04], [-0.01, 0.048], [0.01, 0.048], [0.03, 0.04]]) rod([0.006, y * 0.8, -0.06], [0.03, y * 1.5, -0.06 - l * 0.75], 0.0082, dark, g); rod([-0.012, 0.012, -0.055], [-0.026, 0.03, -0.088], 0.009, dark, g); },
    cue: g => { const c = new THREE.LatheGeometry([[0.001, -0.27], [0.0145, -0.27], [0.0135, 0.1], [0.0125, 0.2]].map(p => new THREE.Vector2(...p)), 24), s = new THREE.LatheGeometry([[0.0125, 0.2], [0.0088, 0.8], [0.0064, 1.185]].map(p => new THREE.Vector2(...p)), 24);
      for (const k of [c, s]) k.rotateZ(-Math.PI / 2); add(c, paint("#2a1012", 0.25), g); add(s, paint("#e2bd84", 0.35), g);
      for (const [x, r] of [[-0.25, 0.0149], [0.19, 0.0131], [0.1, 0.0139]]) barrel(r, 0.008, brass, g, "x").position.x = x;
      barrel(0.0066, 0.02, shell, g, "x").position.x = 1.183; barrel(0.0066, 0.008, paint("#3f7fb5", 0.9), g, "x").position.x = 1.196; },
  };
  function shellOf(name, g) {
    if (shells[name]) return shells[name](g), true;
    if (/shoulder_a$/.test(name)) return orb(0.062, dark, g), true;
    if (/shoulder_b$/.test(name)) { const m = add(new THREE.SphereGeometry(0.069, 32, 20, 0, Math.PI * 2, 0, 1.5), shell, g); m.rotation.x = Math.PI / 2; return true; }
    if (/upper_arm$/.test(name)) return arm(0.054, 0.042, 0.37, g), true;
    if (/elbow$/.test(name)) { orb(0.047, dark, g); barrel(0.03, 0.1, shell, g, "y"); return true; }
    if (/forearm$/.test(name)) return arm(0.045, 0.029, 0.345, g), true;
    if (/wrist$/.test(name)) return orb(0.031, dark, g), true;
    return false;
  }
  if (R) {
    const groups = {};
    for (const l of R.links) {
      const g = groups[l.name] = new THREE.Group();
      if (!shellOf(l.name, g)) l.shapes.forEach(s => {  // another robot's part: the plain shapes from its description
        const geo = s.kind === "box" ? new THREE.BoxGeometry(...s.size) : new THREE.CylinderGeometry(s.size[0], s.size[0], s.size[1], 28).rotateX(Math.PI / 2);
        turned(add(geo, shell, g), s.xyz, s.rpy); });
      if (l.name === "camera") eyeLink = g; if (l.name === "cue") cueLink = g; if (l.name === "head") headLink = g;
    }
    for (const l of R.links) {
      if (!l.parent) { base.add(groups[l.name]); continue; }
      const frame = turned(new THREE.Group(), l.xyz, l.rpy); groups[l.parent].add(frame); frame.add(groups[l.name]);
      if (l.joint != null) joints[l.joint] = [groups[l.name], new THREE.Vector3(...l.axis)];
    }
  }
  if (cueLink) { tube = new THREE.Group(); tube.position.x = R.cue_butt ?? -0.27; cueLink.add(tube); barrel(0.0155, 1, paint("#8d9299", 0.3, {metalness: 0.7}), tube, "x").position.x = -0.5; }  // pushed onto the butt for far shots
  function pose(p) { base.position.set(p.base[0], p.base[1], 0); base.rotation.z = p.base[2]; if (cueLink) { cueLink.position.x = p.extension || 0; tube.visible = p.extension > 0.01; tube.scale.x = p.extension || 1; }
    p.angles.forEach((a, i) => joints[i][0].quaternion.setFromAxisAngle(joints[i][1], a)); base.updateMatrixWorld(true); }

  // a cue with nobody holding it, for the shots the body can't reach
  const ghost = new THREE.Group(); scene.add(ghost);
  { const g = new THREE.CylinderGeometry(0.0135, 0.0064, 1.47, 20); g.rotateZ(Math.PI / 2); const c = new THREE.Mesh(g, new THREE.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.55, depthWrite: false, toneMapped: false})); c.position.x = -0.735; ghost.add(c); }

  // ---- the camera. "follow" frames each part of the shot like a broadcast; dragging takes over
  let view = "follow", held = false, settled = false;
  const v = new THREE.Vector3(), w = new THREE.Vector3(), goal = {at: new THREE.Vector3(), to: new THREE.Vector3()};
  const corners = []; for (const x of [-1, 1]) for (const y of [-1, 1]) corners.push([x * (L + RW), y * (W + RW), Z0]);
  function frame(points, around, height, margin = 1.06) {  // stand back in this direction until all the points are in the picture
    const dir = new THREE.Vector3(Math.cos(height) * Math.cos(around), Math.cos(height) * Math.sin(around), Math.sin(height)), right = new THREE.Vector3(-Math.sin(around), Math.cos(around), 0), up = new THREE.Vector3().crossVectors(dir, right);
    const ty = Math.tan(cam.fov * Math.PI / 360), tx = ty * cam.aspect, ps = points.map(p => new THREE.Vector3(...p));
    const mid = ps.reduce((m, p) => m.add(p), new THREE.Vector3()).divideScalar(ps.length); let far = 0;
    for (let n = 0; n < 6; n++) {
      far = 0; for (const p of ps) { v.copy(p).sub(mid); far = Math.max(far, v.dot(dir) + margin * Math.max(Math.abs(v.dot(right)) / tx, Math.abs(v.dot(up)) / ty)); }
      let lo = 9, hi = -9, l = 9, r = -9; for (const p of ps) { v.copy(p).sub(mid); const d = far - v.dot(dir); lo = Math.min(lo, v.dot(up) / d); hi = Math.max(hi, v.dot(up) / d); l = Math.min(l, v.dot(right) / d); r = Math.max(r, v.dot(right) / d); }
      mid.addScaledVector(up, (lo + hi) / 2 * far).addScaledVector(right, (l + r) / 2 * far);
    }
    goal.at.copy(mid).addScaledVector(dir, far); goal.to.copy(mid);
  }
  const DEG = Math.PI / 180;
  function direct(s) {
    const r = s.robot && s.robot.base, c = [s.cue[0] * mm, s.cue[1] * mm, Z0];
    if (view === "above") return frame(corners, -90 * DEG, 89.5 * DEG, 1.04);
    if (s.phase === "look" && r) { const a = Math.atan2(r[1], r[0]); return frame([...corners, ...corners.map(p => [p[0], p[1], 0.45]), [r[0], r[1], 1.62]], a + (Math.cos(a) > 0 ? -1 : 1) * 125 * DEG, 24 * DEG); }
    if (s.phase === "aim" && r) {
      const to = s.option ? s.option.path[1] : [s.cue[0] + 500 * Math.cos(s.aim), s.cue[1] + 500 * Math.sin(s.aim)], one = s.aim + 58 * DEG, two = s.aim - 58 * DEG;
      return frame([c, [r[0], r[1], 1.5], [r[0], r[1], 0.7], [c[0] + 0.45 * Math.cos(s.aim), c[1] + 0.45 * Math.sin(s.aim), Z0]], Math.sin(one) < Math.sin(two) ? one : two, 17 * DEG, 1.12);
    }
    if (s.phase === "look" || s.phase === "aim") return frame(corners, -90 * DEG, 38 * DEG);
    frame(corners, -90 * DEG, (s.phase === "shoot" ? 50 : 60) * DEG);
  }
  orbit.addEventListener("start", () => { held = true; });
  function resize() { const wide = cv3.clientWidth, tall = cv3.clientHeight; if (!wide || !tall) return; gl.setSize(wide, tall, false); cam.aspect = wide / tall; cam.fov = cam.aspect < 1.2 ? 44 : 36; cam.updateProjectionMatrix(); settled = false; }
  // state: {at: {ball: [x, y, sunk]}, rolled: {ball: quaternion}, robot: {base, angles}, ghost: {tip, axis} | null, aim, cue, down, phase, + showLines}
  function draw(s, seconds) {  // true while the camera is still moving
    for (const id in balls) balls[id].visible = false;
    for (const id in s.at) { const p = s.at[id], b = ballFor(id); b.visible = true; b.position.set(p[0] * mm, p[1] * mm, Z0 + br - (p[2] || 0)); b.quaternion.copy(s.rolled[id] || start); }
    showLines(s);
    if (R && s.robot) pose(s.robot);
    base.visible = !!(R && s.robot) && (view !== "cue" || s.down);  // standing up it would block the view along the cue
    ghost.visible = !!s.ghost;
    if (s.ghost) { ghost.position.set(...s.ghost.tip); ghost.quaternion.setFromUnitVectors(v.set(1, 0, 0), w.set(...s.ghost.axis)); }
    orbit.enabled = view === "follow"; let moving = false, old = null;
    if ((view === "follow" && !held) || view === "above") {
      direct(s); const k = !settled || seconds === Infinity ? 1 : 1 - Math.exp(-3.4 * seconds); settled = true;
      cam.position.lerp(goal.at, k); orbit.target.lerp(goal.to, k); cam.up.set(0, view === "above" ? 1 : 0, view === "above" ? 0 : 1); cam.lookAt(orbit.target);
      moving = cam.position.distanceTo(goal.at) + orbit.target.distanceTo(goal.to) > 0.004;
    } else if (view !== "follow") {
      old = [cam.position.clone(), cam.quaternion.clone(), cam.fov];
      if (view === "eyes" && eyeLink) { if (headLink) headLink.visible = false; eyeLink.getWorldPosition(cam.position); eyeLink.localToWorld(v.set(1, 0, 0)); cam.lookAt(v); cam.fov = 2 * Math.atan(Math.tan(32.5 * DEG) / Math.min(1.5, cam.aspect)) / DEG; }
      else { const a = s.aim, c = s.cue; cam.position.set((c[0] * mm) - 1.3 * Math.cos(a), (c[1] * mm) - 1.3 * Math.sin(a), Z0 + 0.62); cam.lookAt(v.set(c[0] * mm + 0.5 * Math.cos(a), c[1] * mm + 0.5 * Math.sin(a), Z0)); cam.fov = 50; }
      cam.updateProjectionMatrix();
    }
    gl.render(scene, cam);
    if (headLink) headLink.visible = true;
    if (old) { cam.position.copy(old[0]); cam.quaternion.copy(old[1]); cam.fov = old[2]; cam.updateProjectionMatrix(); }
    return moving;
  }
  return {draw, resize, start, view: name => { if (view === "above" || name === "above") settled = false; view = name; held = false; cam.up.set(0, 0, 1); },
          onOrbit: f => orbit.addEventListener("change", f), held: () => held,
          tip: () => { const p = new THREE.Vector3(1.2, 0, 0); return cueLink.localToWorld(p).toArray(); }};
}
