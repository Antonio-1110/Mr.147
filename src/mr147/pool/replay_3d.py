"""The 3D view on the replay page: hall, table, balls and the robot (three.js, from a CDN).

Used by replay_page.py, which shows the table from above when three.js can't load (no internet).
make3D(canvas, DATA, colours) gives {draw(scene state), resize(), view(name)}.
"""

SCRIPT_3D = r"""
function make3D(cv3, DATA, ballColours, tableColours) {
  const T = DATA.table, R = DATA.robot, mm = 0.001, Z0 = R ? R.cloth_height : 0.78, br = T.ball_r * mm;
  const L = T.length * mm / 2, W = T.width * mm / 2, RW = R ? R.rail_width : 0.16;
  const gl = new THREE.WebGLRenderer({canvas: cv3, antialias: true});
  gl.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  gl.shadowMap.enabled = true; gl.shadowMap.type = THREE.PCFSoftShadowMap; gl.outputEncoding = THREE.sRGBEncoding;
  const scene = new THREE.Scene(); scene.background = new THREE.Color("#2b333a"); scene.fog = new THREE.Fog("#2b333a", 6, 13);
  const cam = new THREE.PerspectiveCamera(42, 16 / 9, 0.05, 40); cam.up.set(0, 0, 1); cam.position.set(-2.1, -3.15, 2.55);
  const orbit = new THREE.OrbitControls(cam, cv3); orbit.target.set(0.05, 0, Z0 + 0.08); orbit.minDistance = 0.5; orbit.maxDistance = 6;
  orbit.maxPolarAngle = Math.PI / 2 - 0.03; orbit.enableDamping = false;
  const paint = (c, rough = 0.6, more = {}) => new THREE.MeshStandardMaterial({color: new THREE.Color(c).convertSRGBToLinear(), roughness: rough, ...more});
  const add = (geo, mat, parent = scene, cast = true) => { const m = new THREE.Mesh(geo, mat); m.castShadow = cast; m.receiveShadow = true; parent.add(m); return m; };

  // ---- light: the hall, and the lamp over the table
  scene.add(new THREE.HemisphereLight(0xdfe8ee, 0x5a544d, 0.75));
  const lamp = new THREE.SpotLight(0xfff2dc, 1.15, 0, 0.95, 0.5, 0); lamp.position.set(0.3, -0.5, 3.6); lamp.target.position.set(0, 0, Z0);
  lamp.castShadow = true; lamp.shadow.mapSize.set(2048, 2048); lamp.shadow.camera.near = 1; lamp.shadow.camera.far = 6; lamp.shadow.bias = -0.0004; lamp.shadow.radius = 3;
  scene.add(lamp, lamp.target);
  const side = new THREE.DirectionalLight(0xbfd4ff, 0.3); side.position.set(-3, -4, 3); scene.add(side);
  add(new THREE.PlaneGeometry(30, 30), paint("#4b4f52", 0.95), scene, false);

  // ---- table
  const outline = (T.cushions || [[-T.length/2, -T.width/2], [T.length/2, -T.width/2], [T.length/2, T.width/2], [-T.length/2, T.width/2]]).map(p => [p[0] * mm, p[1] * mm]);
  const pockets = T.pockets.map(([x, y], i) => ({x: x * mm, y: y * mm, r: (T.pocket_r ? T.pocket_r[i] : Math.abs(x) < 1 ? T.side_r : T.corner_r) * mm}));
  const cloth = paint(tableColours.cloth, 0.95), nose = paint(new THREE.Color(tableColours.cloth).multiplyScalar(0.8), 0.95), wood = paint(tableColours.rail === "#060606" ? "#1b1512" : tableColours.rail, 0.45), black = new THREE.MeshBasicMaterial({color: 0x020202});
  const shape = pts => new THREE.Shape(pts.map(p => new THREE.Vector2(p[0], p[1])));
  add(new THREE.ShapeGeometry(shape(outline)), cloth, scene, false).position.z = Z0;
  const opening = [], RAIL_TOP = 0.038, runs = [];  // the hole in the wooden rail: along the cushions, round the back of each pocket
  outline.forEach((p, i) => {
    opening.push(p); const q = outline[(i + 1) % outline.length], mx = (p[0] + q[0]) / 2, my = (p[1] + q[1]) / 2;
    if (Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.06) return;
    const hole = pockets.find(k => Math.hypot(k.x - mx, k.y - my) < 0.045);
    if (!hole) { runs.push([p, q]); return; }
    const a = Math.atan2(p[1] - hole.y, p[0] - hole.x); let turn = Math.atan2(q[1] - hole.y, q[0] - hole.x) - a; while (turn <= 0) turn += 2 * Math.PI;
    for (let k = 1; k < 20; k++) opening.push([hole.x + hole.r * Math.cos(a + turn * k / 20), hole.y + hole.r * Math.sin(a + turn * k / 20)]);
  });
  const outer = (dx, dy, r) => { const s = new THREE.Shape(); s.moveTo(-dx + r, -dy); s.lineTo(dx - r, -dy); s.quadraticCurveTo(dx, -dy, dx, -dy + r); s.lineTo(dx, dy - r); s.quadraticCurveTo(dx, dy, dx - r, dy); s.lineTo(-dx + r, dy); s.quadraticCurveTo(-dx, dy, -dx, dy - r); s.lineTo(-dx, -dy + r); s.quadraticCurveTo(-dx, -dy, -dx + r, -dy); return s; };
  const rail = outer(L + RW, W + RW, 0.09); rail.holes.push(new THREE.Path(opening.map(p => new THREE.Vector2(p[0], p[1]))));
  add(new THREE.ExtrudeGeometry(rail, {depth: RAIL_TOP + 0.1, bevelEnabled: false}), wood).position.z = Z0 - 0.1;
  for (const [p, q] of runs) {  // cloth-covered cushions on top of that opening's edge
    const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < 0.2) continue;
    const n = [(q[1] - p[1]) / d, -(q[0] - p[0]) / d], out = n[0] * p[0] + n[1] * p[1] > 0 ? 1 : -1, w = 0.05 * out;
    add(new THREE.ExtrudeGeometry(shape([p, q, [q[0] + n[0] * w, q[1] + n[1] * w], [p[0] + n[0] * w, p[1] + n[1] * w]]), {depth: RAIL_TOP + 0.001, bevelEnabled: false}), nose).position.z = Z0;
    add(new THREE.BoxGeometry(d, 0.004, 0.012), nose).position.set((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, Z0 + RAIL_TOP - 0.008);
    scene.children[scene.children.length - 1].rotation.z = Math.atan2(q[1] - p[1], q[0] - p[0]);
  }
  for (const k of pockets) { const m = add(new THREE.CircleGeometry(k.r, 40), black, scene, false); m.position.set(k.x, k.y, Z0 + 0.0008); m.receiveShadow = false; }
  add(new THREE.ExtrudeGeometry(outer(L + RW - 0.03, W + RW - 0.03, 0.08), {depth: 0.2, bevelEnabled: false}), wood).position.z = Z0 - 0.31;
  for (const x of [-L * 0.72, L * 0.72]) for (const y of [-W * 0.62, W * 0.62]) add(new THREE.CylinderGeometry(0.09, 0.07, Z0 - 0.3, 24), wood).rotation.x = Math.PI / 2, scene.children[scene.children.length - 1].position.set(x, y, (Z0 - 0.3) / 2);
  const pearl = paint("#e9dcc0", 0.3);
  const diamond = (x, y) => { const m = add(new THREE.CircleGeometry(0.008, 4), pearl, scene, false); m.position.set(x, y, Z0 + RAIL_TOP + 0.0015); };
  for (let i = 1; i < 8; i++) if (i !== 4) for (const s of [-1, 1]) diamond(-L + i * L / 4, s * (W + 0.105));
  for (let i = 1; i < 4; i++) for (const s of [-1, 1]) diamond(s * (L + 0.105), -W + i * W / 2);

  // ---- balls
  function skin(id) {
    const c = document.createElement("canvas"); c.width = 512; c.height = 256; const g = c.getContext("2d");
    g.fillStyle = "#f4f0e4"; g.fillRect(0, 0, 512, 256);
    if (id === "white") { g.fillStyle = "#c33"; for (const [x, y] of [[128, 128], [384, 128], [0, 128], [512, 128], [256, 128]]) { g.beginPath(); g.arc(x, y, 7, 0, 7); g.fill(); } }
    else {
      const n = +id; g.fillStyle = ballColours[n > 8 ? n - 8 : n]; if (n > 8) g.fillRect(0, 62, 512, 132); else g.fillRect(0, 0, 512, 256);
      for (const x of [128, 384]) { g.fillStyle = "#fff"; g.beginPath(); g.arc(x, 128, 36, 0, 7); g.fill(); g.fillStyle = "#111"; g.font = "700 46px Inter, Arial, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(id, x, 131); }
    }
    const t = new THREE.CanvasTexture(c); t.encoding = THREE.sRGBEncoding; t.anisotropy = 4; return t;
  }
  const balls = {};
  function ballFor(id) {  // made when first seen: a live page starts without any events
    if (balls[id]) return balls[id];
    const m = add(new THREE.SphereGeometry(br, 40, 28), new THREE.MeshStandardMaterial({map: skin(id), roughness: 0.12, metalness: 0.0})); return balls[id] = m;
  }
  const start = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.7, 0.5, 0));

  // ---- plan lines, just above the cloth
  const plan = new THREE.Group(); scene.add(plan); let planOf = null;
  function ribbon(a, b, colour, dash) {
    const d = Math.hypot(b[0] - a[0], b[1] - a[1]) * mm, n = dash ? Math.max(1, Math.round(d / 0.05)) : 1, len = d / n;
    for (let i = 0; i < n; i++) { const m = new THREE.Mesh(new THREE.PlaneGeometry(dash ? len * 0.6 : len, 0.008), new THREE.MeshBasicMaterial({color: colour})), u = (i + 0.5) / n;
      m.position.set((a[0] + (b[0] - a[0]) * u) * mm, (a[1] + (b[1] - a[1]) * u) * mm, Z0 + 0.002); m.rotation.z = Math.atan2(b[1] - a[1], b[0] - a[0]); plan.add(m); }
  }
  function showPlan(p, at) {
    if (planOf === p) return; planOf = p; plan.clear(); if (!p || p.none) return;
    const ball = p.pocket && at[p.onto || p.target]; if (ball) { const way = p.ball_path || [ball, p.pocket]; for (let i = 1; i < way.length; i++) ribbon(way[i - 1], way[i], 0xffa640); }
    if (p.onto && at[p.target]) ribbon(at[p.target], at[p.onto], 0xffa640);
    for (let i = 1; i < p.path.length; i++) ribbon(p.path[i - 1], p.path[i], 0xffffff, true);
    const ring = new THREE.Mesh(new THREE.RingGeometry(br * 0.8, br, 32), new THREE.MeshBasicMaterial({color: 0xffffff})); ring.position.set(p.stop[0] * mm, p.stop[1] * mm, Z0 + 0.002); plan.add(ring);
  }

  // ---- robot, built link by link from its description
  const joints = [], base = new THREE.Group(); let eyeLink = null, cueLink = null; scene.add(base);
  const shell = paint("#dfe4e6", 0.35, {metalness: 0.15}), dark = paint("#2b3238", 0.5, {metalness: 0.3}), glow = new THREE.MeshBasicMaterial({color: 0x53d3ff}), maple = paint("#d9b27a", 0.4), butt = paint("#3a1d12", 0.35);
  const turned = (o, xyz, rpy) => { o.position.set(...xyz); o.rotation.set(rpy[0], rpy[1], rpy[2], "ZYX"); return o; };
  if (R) {
    const groups = {};
    for (const l of R.links) {
      const g = groups[l.name] = new THREE.Group();
      l.shapes.forEach((s, i) => {
        const isCue = l.name === "cue"; let geo;
        if (s.kind === "box") geo = new THREE.BoxGeometry(...s.size);
        else { geo = isCue && s.size[0] < 0.01 ? new THREE.CylinderGeometry(0.0062, 0.0105, s.size[1], 20) : new THREE.CylinderGeometry(s.size[0], s.size[0], s.size[1], 28); geo.rotateX(Math.PI / 2); }
        turned(add(geo, isCue ? (i ? maple : butt) : i || /column|hand|base/.test(l.name) ? dark : shell, g), s.xyz, s.rpy);
      });
      if (/shoulder_b|elbow|wrist$/.test(l.name)) add(new THREE.SphereGeometry(/shoulder/.test(l.name) ? 0.062 : /elbow/.test(l.name) ? 0.05 : 0.036, 24, 18), dark, g);
      if (l.name === "head") add(new THREE.BoxGeometry(0.012, 0.11, 0.035), glow, g, false).position.set(0.071, 0, 0.09);
      if (l.name === "camera") eyeLink = g; if (l.name === "cue") cueLink = g;
    }
    for (const l of R.links) {
      if (!l.parent) { base.add(groups[l.name]); continue; }
      const frame = turned(new THREE.Group(), l.xyz, l.rpy); groups[l.parent].add(frame); frame.add(groups[l.name]);
      if (l.joint != null) joints[l.joint] = [groups[l.name], new THREE.Vector3(...l.axis)];
    }
  }
  function pose(p) { base.position.set(p.base[0], p.base[1], 0); base.rotation.z = p.base[2]; p.angles.forEach((a, i) => joints[i][0].quaternion.setFromAxisAngle(joints[i][1], a)); base.updateMatrixWorld(true); }

  // a cue with nobody holding it, for the shots the body can't reach
  const ghost = new THREE.Group(); scene.add(ghost);
  { const m = new THREE.MeshBasicMaterial({color: 0x9fe4ff, transparent: true, opacity: 0.6, depthWrite: false}), g = new THREE.CylinderGeometry(0.0125, 0.0062, 1.47, 20); g.rotateZ(Math.PI / 2); const c = new THREE.Mesh(g, m); c.position.x = -0.735; ghost.add(c); }

  let view = "room";
  const v = new THREE.Vector3(), w = new THREE.Vector3();
  function resize() { const wide = cv3.clientWidth, tall = cv3.clientHeight; if (!wide) return; gl.setSize(wide, tall, false); cam.aspect = wide / tall; cam.fov = cam.aspect < 1 ? 62 : 42; cam.updateProjectionMatrix(); }
  // state: {at: {ball: [x, y, sunk]}, rolled: {ball: quaternion}, plan, planAt, robot: {base, angles}, ghost: {tip, axis} | null, aim, cue, down}
  function draw(s) {
    for (const id in balls) balls[id].visible = false;
    for (const id in s.at) { const p = s.at[id], b = ballFor(id); b.visible = true; { b.position.set(p[0] * mm, p[1] * mm, Z0 + br - (p[2] || 0)); b.quaternion.copy(s.rolled[id] || start); } }
    showPlan(s.plan, s.planAt); plan.visible = !!s.plan;
    if (R && s.robot) pose(s.robot);
    base.visible = !!(R && s.robot) && (view !== "cue" || s.down);  // standing up it would block the view along the cue
    ghost.visible = !!s.ghost;
    if (s.ghost) { ghost.position.set(...s.ghost.tip); ghost.quaternion.setFromUnitVectors(v.set(1, 0, 0), w.set(...s.ghost.axis)); }
    orbit.enabled = view === "room";
    let old = null;
    if (view !== "room") {
      old = [cam.position.clone(), cam.quaternion.clone(), cam.fov];
      if (view === "eyes" && eyeLink) { eyeLink.getWorldPosition(cam.position); eyeLink.localToWorld(v.set(1, 0, 0)); cam.lookAt(v); cam.fov = 65; }
      else { const a = s.aim, c = s.cue; cam.position.set((c[0] * mm) - 1.25 * Math.cos(a), (c[1] * mm) - 1.25 * Math.sin(a), Z0 + 0.62); cam.lookAt(v.set(c[0] * mm + 0.5 * Math.cos(a), c[1] * mm + 0.5 * Math.sin(a), Z0)); cam.fov = 55; }
      cam.updateProjectionMatrix();
    }
    gl.render(scene, cam);
    if (old) { cam.position.copy(old[0]); cam.quaternion.copy(old[1]); cam.fov = old[2]; cam.updateProjectionMatrix(); }
  }
  return {draw, resize, view: name => { view = name; }, start, onOrbit: f => orbit.addEventListener("change", f),
          tip: () => { const p = new THREE.Vector3(1.2, 0, 0); return cueLink.localToWorld(p).toArray(); }};
}
"""
