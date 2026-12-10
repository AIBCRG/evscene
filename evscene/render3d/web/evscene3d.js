// evscene 3D renderer (three.js). MIT licence.
//
// Builds a realistic 3D scene from a JSON spec and renders, for any time t,
//   (1) a linear luminance image (float), and
//   (2) an object-ID image (uint8, instance id per pixel, exact: no anti-aliasing, no lighting).
// Everything is deterministic: geometry and textures come from a seeded RNG and all
// motion is a pure function of t, so the same spec and t always give the same image.
//
// Units: metres, seconds, radians. Y is up. Characters face +Z in their local frame.

import * as THREE from './three.module.min.js';
import { buildAvatar, buildUR5e, AVATARS, JOINTS } from './assets3d.js';

THREE.ColorManagement.enabled = false;   // linear values everywhere: exact IDs, physical luminance

// ------------------------------------------------------------------ utils
export function rng(seed) {
  let a = (seed >>> 0) || 1;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, u) => a + (b - a) * u;
const col = (c) => new THREE.Color().setRGB(c[0], c[1], c[2]);

function std(c, rough = 0.8, metal = 0.0, extra = {}) {
  return new THREE.MeshStandardMaterial({ color: col(c), roughness: rough, metalness: metal, ...extra });
}
function mesh(geo, mat, cast = true, receive = true) {
  const m = new THREE.Mesh(geo, mat); m.castShadow = cast; m.receiveShadow = receive; return m;
}
// capsule between local origin and (0, -len, 0): a limb hanging from its joint
function limb(len, r0, r1, mat) {
  const g = new THREE.CylinderGeometry(r1, r0, len, 14, 1);
  const m = mesh(g, mat); m.position.y = -len / 2;
  const grp = new THREE.Group(); grp.add(m);
  const capA = mesh(new THREE.SphereGeometry(r0, 14, 10), mat); grp.add(capA);
  const capB = mesh(new THREE.SphereGeometry(r1, 14, 10), mat); capB.position.y = -len; grp.add(capB);
  return grp;
}

// ------------------------------------------------------- canvas textures
function canvasTexture(w, h, draw, repeat = [1, 1]) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(repeat[0], repeat[1]);
  t.anisotropy = 4; return t;
}
function noiseFill(ctx, w, h, base, amp, r, blobs = 2500, size = [1, 6]) {
  ctx.fillStyle = `rgb(${base[0]},${base[1]},${base[2]})`; ctx.fillRect(0, 0, w, h);
  for (let i = 0; i < blobs; i++) {
    const v = (r() - 0.5) * amp, s = size[0] + r() * (size[1] - size[0]);
    ctx.fillStyle = `rgba(${v > 0 ? 255 : 0},${v > 0 ? 255 : 0},${v > 0 ? 255 : 0},${Math.abs(v) / 255})`;
    ctx.fillRect(r() * w, r() * h, s, s);
  }
}
function concreteTexture(r, tint = [128, 128, 126]) {
  return canvasTexture(512, 512, (ctx, w, h) => {
    noiseFill(ctx, w, h, tint, 40, r, 6000, [1, 4]);
    for (let i = 0; i < 30; i++) { ctx.strokeStyle = `rgba(0,0,0,${0.05 + r() * 0.08})`; ctx.lineWidth = 0.5 + r(); ctx.beginPath(); let x = r() * w, y = r() * h; ctx.moveTo(x, y); for (let k = 0; k < 6; k++) { x += (r() - 0.5) * 40; y += (r() - 0.5) * 40; ctx.lineTo(x, y); } ctx.stroke(); }
  }, [8, 8]);
}
function cardboardTexture(r) {
  return canvasTexture(128, 128, (ctx, w, h) => {
    noiseFill(ctx, w, h, [168 + r() * 20, 128 + r() * 15, 86], 25, r, 600, [1, 3]);
    ctx.fillStyle = 'rgba(120,85,50,0.6)'; ctx.fillRect(0, h * 0.46, w, h * 0.08);
    if (r() < 0.6) { ctx.fillStyle = 'rgba(30,30,30,0.7)'; ctx.font = '14px sans-serif'; ctx.fillText('↑↑', w * 0.1, h * 0.25); }
  });
}

// ------------------------------------------------------------- motion
// Waypoint motion on the floor: points [[t, x, z], ...]. Returns pose, speed, heading, travelled distance.
class FloorPath {
  constructor(points) {
    this.p = points; this.d = [0]; this.h = [];
    for (let i = 1; i < points.length; i++) {
      const dx = points[i][1] - points[i - 1][1], dz = points[i][2] - points[i - 1][2];
      const L = Math.hypot(dx, dz); this.d.push(this.d[i - 1] + L);
      this.h.push(L > 1e-6 ? Math.atan2(dx, dz) : null);
    }
    let last = this.h.find(v => v !== null) ?? 0;            // headings for pauses: keep the previous one
    this.h = this.h.map(v => (v === null ? last : (last = v)));
  }
  at(t) {
    const p = this.p, n = p.length;
    if (t <= p[0][0]) return { x: p[0][1], z: p[0][2], speed: 0, heading: this.h[0], dist: 0 };
    if (t >= p[n - 1][0]) return { x: p[n - 1][1], z: p[n - 1][2], speed: 0, heading: this.h[n - 2], dist: this.d[n - 1] };
    let i = 1; while (p[i][0] < t) i++;
    const u = (t - p[i - 1][0]) / (p[i][0] - p[i - 1][0]);
    const seg = this.d[i] - this.d[i - 1];
    // smooth turns: blend heading near segment ends
    let heading = this.h[i - 1];
    const blendT = 0.25;
    if (i - 2 >= 0 && t - p[i - 1][0] < blendT) heading = angLerp(this.h[i - 2], this.h[i - 1], 0.5 + 0.5 * (t - p[i - 1][0]) / blendT);
    if (i < n - 1 && p[i][0] - t < blendT) heading = angLerp(this.h[i - 1], this.h[i], 0.5 - 0.5 * (p[i][0] - t) / blendT);
    return { x: lerp(p[i - 1][1], p[i][1], u), z: lerp(p[i - 1][2], p[i][2], u), speed: seg / (p[i][0] - p[i - 1][0]), heading, dist: this.d[i - 1] + u * seg };
  }
}
function angLerp(a, b, u) { let d = b - a; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return a + d * u; }

// ---------------------------------------------------------------- human
// Procedural, anatomically proportioned human (about 7.5 heads tall) with clothing,
// optional hard hat and high-visibility vest; walking gait and idle motion.
function buildHuman(P, r) {
  const H = P.height ?? 1.75;
  const skin = std(P.skin ?? [0.72, 0.52, 0.42], 0.6);
  const shirt = std(P.shirt ?? [0.2, 0.3, 0.5], 0.85);
  const pants = std(P.pants ?? [0.12, 0.13, 0.16], 0.9);
  const shoe = std([0.05, 0.05, 0.05], 0.6);
  const build = P.build ?? 1.0;                       // girth factor
  const root = new THREE.Group();
  const pelvis = new THREE.Group(); pelvis.position.y = 0.52 * H; root.add(pelvis);
  const hipMesh = mesh(new THREE.SphereGeometry(0.1 * H * build, 18, 12), pants); hipMesh.scale.set(1.25, 0.75, 0.85); pelvis.add(hipMesh);
  const spine = new THREE.Group(); spine.position.y = 0.04 * H; pelvis.add(spine);
  const torsoLen = 0.25 * H;
  const torso = mesh(new THREE.CapsuleGeometry(0.095 * H * build, torsoLen * 0.65, 8, 18), shirt); torso.position.y = torsoLen * 0.5; torso.scale.set(1.35, 1, 0.78); spine.add(torso);
  if (P.vest) {
    const vestMat = std(P.vest_color ?? [0.95, 0.75, 0.05], 0.7, 0, { emissive: col([0.04, 0.03, 0]) });
    const vest = mesh(new THREE.CapsuleGeometry(0.1 * H * build, torsoLen * 0.5, 8, 18), vestMat); vest.position.y = torsoLen * 0.47; vest.scale.set(1.38, 1, 0.82); spine.add(vest);
    const tape = std([0.9, 0.9, 0.9], 0.25, 0.3);
    for (const yy of [0.32, 0.55]) { const b = mesh(new THREE.CylinderGeometry(0.103 * H * build, 0.103 * H * build, 0.022 * H, 20, 1, true), tape); b.position.y = torsoLen * yy; b.scale.set(1.38, 1, 0.82); spine.add(b); }
  }
  const chest = new THREE.Group(); chest.position.y = torsoLen; spine.add(chest);
  const neck = mesh(new THREE.CylinderGeometry(0.03 * H, 0.035 * H, 0.06 * H, 12), skin); neck.position.y = 0.03 * H; chest.add(neck);
  const headG = new THREE.Group(); headG.position.y = 0.065 * H; chest.add(headG);
  const head = mesh(new THREE.SphereGeometry(0.062 * H, 20, 16), skin); head.scale.set(0.88, 1.1, 1.0); head.position.y = 0.06 * H; headG.add(head);
  const nose = mesh(new THREE.SphereGeometry(0.012 * H, 8, 6), skin); nose.position.set(0, 0.055 * H, 0.058 * H); headG.add(nose);
  if (P.hardhat) {
    const hat = std(P.hardhat_color ?? [0.95, 0.85, 0.1], 0.4);
    const dome = mesh(new THREE.SphereGeometry(0.07 * H, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2), hat); dome.position.y = 0.085 * H; dome.scale.set(0.95, 0.9, 1.08); headG.add(dome);
    const brim = mesh(new THREE.CylinderGeometry(0.085 * H, 0.085 * H, 0.008 * H, 24), hat); brim.position.set(0, 0.086 * H, 0.012 * H); brim.scale.set(0.95, 1, 1.12); headG.add(brim);
  } else {
    const hair = std(P.hair ?? [0.08, 0.06, 0.05], 0.9);
    const cap = mesh(new THREE.SphereGeometry(0.064 * H, 20, 10, 0, Math.PI * 2, 0, Math.PI * 0.55), hair); cap.position.y = 0.068 * H; cap.scale.set(0.9, 1.05, 1.03); cap.rotation.x = -0.25; headG.add(cap);
  }
  const arm = (side) => {
    const sh = new THREE.Group(); sh.position.set(side * 0.13 * H * build, torsoLen * 0.88, 0); spine.add(sh);
    const up = limb(0.17 * H, 0.036 * H * build, 0.03 * H * build, P.short_sleeves ? skin : shirt); sh.add(up);
    const el = new THREE.Group(); el.position.y = -0.17 * H; sh.add(el);
    const fo = limb(0.15 * H, 0.028 * H, 0.022 * H, P.long_sleeves === false ? skin : (P.short_sleeves ? skin : shirt)); el.add(fo);
    const hand = mesh(new THREE.SphereGeometry(0.025 * H, 10, 8), skin); hand.scale.set(0.8, 1.3, 0.6); hand.position.y = -0.17 * H; el.add(hand);
    return { sh, el, hand };
  };
  const leg = (side) => {
    const hip = new THREE.Group(); hip.position.set(side * 0.085 * H * build, -0.02 * H, 0); pelvis.add(hip);
    hip.add(limb(0.24 * H, 0.062 * H * build, 0.045 * H * build, pants));
    const knee = new THREE.Group(); knee.position.y = -0.24 * H; hip.add(knee);
    knee.add(limb(0.235 * H, 0.043 * H * build, 0.03 * H, pants));
    const ank = new THREE.Group(); ank.position.y = -0.235 * H; knee.add(ank);
    const foot = mesh(new THREE.BoxGeometry(0.06 * H, 0.035 * H, 0.15 * H), shoe); foot.position.set(0, -0.012 * H, 0.04 * H); ank.add(foot);
    return { hip, knee, ank, foot };
  };
  const L = { arm: arm(1), leg: leg(1) }, R = { arm: arm(-1), leg: leg(-1) };
  const phase0 = r() * 6.28, idleSeed = r() * 100;
  // pose(state, t): state = {speed, dist, heading}
  function pose(st, t) {
    const stride = 0.78 * H;                              // two steps
    const s = clamp(st.speed / (0.8 * H), 0, 1.4);        // gait amplitude from speed
    const ph = phase0 + 2 * Math.PI * st.dist / stride;
    const w = clamp(s * 3, 0, 1);                         // blend walk <-> idle
    const Ah = 0.42 * s, Aa = 0.32 * s;
    for (const [side, P_, off] of [[1, L, 0], [-1, R, Math.PI]]) {
      const p = ph + off;
      P_.leg.hip.rotation.x = -Ah * Math.sin(p) * w;
      P_.leg.knee.rotation.x = w * s * (0.08 + 0.75 * Math.max(0, Math.cos(p - 0.3))) + (1 - w) * 0.03;
      P_.leg.ank.rotation.x = -0.15 * w * s * Math.sin(p);
      P_.arm.sh.rotation.x = Aa * Math.sin(p) * w + (1 - w) * 0.02 * Math.sin(0.6 * t + side);
      P_.arm.sh.rotation.z = side * (0.07 + (1 - w) * 0.03);
      P_.arm.el.rotation.x = -(0.22 + 0.25 * w * s * Math.max(0, -Math.sin(p)));
    }
    pelvis.position.y = 0.52 * H - 0.012 * H * w * s * Math.abs(Math.cos(ph)) + (1 - w) * 0.002 * H * Math.sin(1.3 * t);
    pelvis.rotation.y = 0.07 * w * s * Math.sin(ph);
    spine.rotation.y = -0.1 * w * s * Math.sin(ph);
    spine.rotation.x = 0.05 * w * s;
    pelvis.position.x = (1 - w) * 0.006 * H * Math.sin(0.5 * t + idleSeed);
    headG.rotation.y = (1 - w) * 0.35 * Math.sin(0.23 * t + idleSeed) + 0.05 * Math.sin(ph) * w;
    headG.rotation.x = (1 - w) * 0.08 * Math.sin(0.17 * t + idleSeed * 2);
  }
  function keypoints() {      // world positions used for metric labels
    const v = (o) => { const p = new THREE.Vector3(); o.getWorldPosition(p); return [p.x, p.y, p.z]; };
    return { pelvis: v(pelvis), chest: v(chest), head: v(headG), hand_l: v(L.arm.hand), hand_r: v(R.arm.hand), foot_l: v(L.leg.foot), foot_r: v(R.leg.foot) };
  }
  return { root, pose, keypoints, radius: 0.16 * H * build };
}

// ---------------------------------------------------------------- robot
// Collaborative 6-axis arm in the style of common industrial cobots (UR-like proportions).
function buildRobot(P, r) {
  const s = P.scale ?? 1.0;
  const metal = std(P.color ?? [0.78, 0.8, 0.82], 0.35, 0.5);
  const cap = std(P.cap_color ?? [0.15, 0.4, 0.75], 0.45, 0.2);
  const dark = std([0.12, 0.12, 0.13], 0.5, 0.3);
  const root = new THREE.Group();
  const ped = P.pedestal ?? 0.7;
  const pedestal = mesh(new THREE.BoxGeometry(0.45 * s, ped, 0.45 * s), std([0.3, 0.31, 0.33], 0.6, 0.4)); pedestal.position.y = ped / 2; root.add(pedestal);
  const base = mesh(new THREE.CylinderGeometry(0.09 * s, 0.1 * s, 0.12 * s, 28), metal); base.position.y = ped + 0.06 * s; root.add(base);
  const j1 = new THREE.Group(); j1.position.y = ped + 0.12 * s; root.add(j1);
  const sh = mesh(new THREE.CylinderGeometry(0.075 * s, 0.075 * s, 0.17 * s, 28), cap); sh.rotation.z = Math.PI / 2; sh.position.y = 0.06 * s; j1.add(sh);
  const j2 = new THREE.Group(); j2.position.set(0.0, 0.06 * s, 0); j1.add(j2);
  const L1 = (P.upper ?? 0.61) * s, L2 = (P.fore ?? 0.57) * s;
  const up = mesh(new THREE.CylinderGeometry(0.055 * s, 0.055 * s, L1, 24), metal); up.position.set(0.1 * s, L1 / 2, 0); j2.add(up);
  const j3 = new THREE.Group(); j3.position.set(0.1 * s, L1, 0); j2.add(j3);
  const el = mesh(new THREE.CylinderGeometry(0.06 * s, 0.06 * s, 0.15 * s, 24), cap); el.rotation.z = Math.PI / 2; j3.add(el);
  const fo = mesh(new THREE.CylinderGeometry(0.045 * s, 0.045 * s, L2, 24), metal); fo.position.set(-0.02 * s, L2 / 2, 0); j3.add(fo);
  const j4 = new THREE.Group(); j4.position.set(-0.02 * s, L2, 0); j3.add(j4);
  const w1 = mesh(new THREE.CylinderGeometry(0.045 * s, 0.045 * s, 0.12 * s, 20), cap); w1.rotation.z = Math.PI / 2; j4.add(w1);
  const j5 = new THREE.Group(); j5.position.set(-0.06 * s, 0.06 * s, 0); j4.add(j5);
  const w2 = mesh(new THREE.CylinderGeometry(0.042 * s, 0.042 * s, 0.11 * s, 20), metal); w2.position.y = 0.04 * s; j5.add(w2);
  const j6 = new THREE.Group(); j6.position.y = 0.1 * s; j5.add(j6);
  const flange = mesh(new THREE.CylinderGeometry(0.035 * s, 0.035 * s, 0.03 * s, 20), dark); j6.add(flange);
  const gripBody = mesh(new THREE.BoxGeometry(0.09 * s, 0.05 * s, 0.05 * s), dark); gripBody.position.y = 0.04 * s; j6.add(gripBody);
  const fingers = [-1, 1].map(sd => { const f = mesh(new THREE.BoxGeometry(0.012 * s, 0.07 * s, 0.03 * s), metal); f.position.set(sd * 0.03 * s, 0.095 * s, 0); j6.add(f); return f; });
  const tcp = new THREE.Group(); tcp.position.y = 0.13 * s; j6.add(tcp);
  const M = P.motion ?? {};
  const c = M.center ?? [0, -0.6, 1.3, -0.7, 0.0, 0.0], a = M.amp ?? [0.9, 0.35, 0.45, 0.4, 0.6, 1.0];
  const f = M.freq ?? [0.15, 0.22, 0.27, 0.31, 0.2, 0.4], p0 = M.phase ?? [0, 1, 2, 3, 4, 5];
  const joints = [j1, j2, j3, j4, j5, j6];
  const axes = ['y', 'x', 'x', 'x', 'y', 'y'];
  function pose(t) {
    const q = c.map((ci, i) => ci + a[i] * Math.sin(2 * Math.PI * f[i] * t + p0[i]));
    joints.forEach((j, i) => { j.rotation.set(0, 0, 0); j.rotation[axes[i]] = q[i]; });
    const g = 0.5 + 0.5 * Math.sin(2 * Math.PI * (M.grip_freq ?? 0.3) * t);
    fingers.forEach((fi, k) => { fi.position.x = (k ? 1 : -1) * (0.015 + 0.02 * g) * s; });
    return q;
  }
  function keypoints() {
    const v = (o) => { const p = new THREE.Vector3(); o.getWorldPosition(p); return [p.x, p.y, p.z]; };
    return { base: v(j1), shoulder: v(j2), elbow: v(j3), wrist: v(j4), wrist2: v(j5), tool: v(tcp),
             link_radii: [0.075 * s, 0.06 * s, 0.05 * s, 0.045 * s, 0.05 * s] };
  }
  return { root, pose, keypoints };
}

// -------------------------------------------------------------- forklift
function buildForklift(P, r) {
  const s = (P.length ?? 2.6) / 2.6;
  const body = std(P.color ?? [0.95, 0.65, 0.05], 0.5, 0.2), black = std([0.04, 0.04, 0.04], 0.8), steel = std([0.35, 0.36, 0.38], 0.4, 0.6);
  const root = new THREE.Group(); const g = new THREE.Group(); g.scale.setScalar(s); root.add(g);
  const add = (geo, mat, x, y, z) => { const m = mesh(geo, mat); m.position.set(x, y, z); g.add(m); return m; };
  add(new THREE.BoxGeometry(1.1, 0.7, 1.7), body, 0, 0.55, -0.1);
  add(new THREE.BoxGeometry(1.1, 0.55, 0.45), body, 0, 0.7, -0.95);         // counterweight
  add(new THREE.BoxGeometry(0.5, 0.35, 0.5), black, 0, 1.05, -0.3);          // seat
  for (const [x, z] of [[-0.5, 0.45], [0.5, 0.45], [-0.5, -0.7], [0.5, -0.7]]) add(new THREE.BoxGeometry(0.06, 1.3, 0.06), black, x, 1.55, z);
  add(new THREE.BoxGeometry(1.1, 0.05, 1.25), black, 0, 2.2, -0.12);         // overhead guard
  for (const x of [-0.35, 0.35]) add(new THREE.BoxGeometry(0.09, 2.3, 0.12), steel, x, 1.3, 0.9);  // mast
  const carriage = new THREE.Group(); g.add(carriage);
  const cb = mesh(new THREE.BoxGeometry(0.9, 0.35, 0.06), steel); cb.position.set(0, 0.35, 1.0); carriage.add(cb);
  for (const x of [-0.25, 0.25]) { const f = mesh(new THREE.BoxGeometry(0.1, 0.05, 1.1), steel); f.position.set(x, 0.2, 1.55); carriage.add(f); }
  for (const [x, z, rr] of [[-0.55, 0.55, 0.3], [0.55, 0.55, 0.3], [-0.55, -0.75, 0.25], [0.55, -0.75, 0.25]]) { const w = add(new THREE.CylinderGeometry(rr, rr, 0.22, 20), black, x, rr, z); w.rotation.z = Math.PI / 2; }
  if (P.load) { const box = mesh(new THREE.BoxGeometry(0.9, 0.7, 1.0), std([0.6, 0.45, 0.3], 0.9)); box.position.set(0, 0.6, 1.55); carriage.add(box); }
  function pose(t) { carriage.position.y = (P.lift ?? 0.1) + 0.05 * Math.sin(t); }
  return { root, pose, keypoints: () => { const p = new THREE.Vector3(); root.getWorldPosition(p); return { center: [p.x, p.y, p.z] }; } };
}

// -------------------------------------------------------- environments
function lights(scene, L, r) {
  const out = [];
  scene.add(new THREE.HemisphereLight(0xdfe6ef, 0x3a3631, L.ambient ?? 0.6));
  const key = new THREE.DirectionalLight(0xffffff, L.key ?? 1.4);
  key.position.set(...(L.key_pos ?? [4, 9, 6])); key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024); const sc = key.shadow.camera; sc.left = -10; sc.right = 10; sc.top = 10; sc.bottom = -10; sc.near = 0.5; sc.far = 30; key.shadow.bias = -0.0005;
  scene.add(key); out.push({ light: key, base: key.intensity, flicker: L.key_flicker_hz ?? 0, depth: L.key_flicker_depth ?? 0, phase: 0 });  // key = daylight/skylight: steady unless asked
  for (const lamp of L.lamps ?? []) {
    const pl = new THREE.PointLight(0xfff4e5, lamp.intensity ?? 8, lamp.range ?? 14, 1.6); pl.position.set(...lamp.pos); scene.add(pl);
    const panel = mesh(new THREE.BoxGeometry(1.2, 0.05, 0.3), new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xfff6e8, emissiveIntensity: 1.5 }), false, false);
    panel.position.set(lamp.pos[0], lamp.pos[1] + 0.05, lamp.pos[2]); scene.add(panel);
    out.push({ light: pl, base: pl.intensity, flicker: lamp.flicker_hz ?? L.flicker_hz ?? 0, depth: lamp.flicker_depth ?? L.flicker_depth ?? 0, phase: lamp.phase ?? 0, panel });
  }
  return out;
}

function warehouse(scene, E, r) {
  const floorTex = concreteTexture(r, E.floor_tint ?? [125, 124, 120]);
  const floor = mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.85 }), false, true);
  floor.rotation.x = -Math.PI / 2; scene.add(floor);
  const yellow = new THREE.MeshStandardMaterial({ color: col([0.9, 0.72, 0.05]), roughness: 0.6 });
  for (const x of E.lanes ?? [-2.2, 2.2]) { const l = mesh(new THREE.PlaneGeometry(0.1, 40), yellow, false, true); l.rotation.x = -Math.PI / 2; l.position.set(x, 0.002, 0); scene.add(l); }
  const wall = mesh(new THREE.PlaneGeometry(40, 8), std(E.wall ?? [0.55, 0.57, 0.6], 0.95), false, true); wall.position.set(0, 4, -(E.depth ?? 7)); scene.add(wall);
  const orange = std([0.85, 0.35, 0.05], 0.5, 0.3), blue = std([0.1, 0.25, 0.6], 0.5, 0.3), wood = std([0.55, 0.42, 0.28], 0.9);
  for (const row of E.racks ?? [{ z: -5, x0: -9, x1: 9 }]) {
    const levels = row.levels ?? 4, bay = 2.7, depth = 1.1, hgt = row.height ?? 5.2;
    for (let x = row.x0; x <= row.x1 + 1e-6; x += bay) {
      for (const dz of [-depth / 2, depth / 2]) { const u = mesh(new THREE.BoxGeometry(0.08, hgt, 0.08), orange); u.position.set(x, hgt / 2, row.z + dz); scene.add(u); }
      if (x + bay > row.x1 + 1e-6) break;
      for (let k = 1; k <= levels; k++) {
        const y = k * hgt / (levels + 0.3);
        for (const dz of [-depth / 2, depth / 2]) { const b = mesh(new THREE.BoxGeometry(bay, 0.1, 0.06), blue); b.position.set(x + bay / 2, y, row.z + dz); scene.add(b); }
        for (const px of [0.7, 2.0]) {
          if (r() < 0.15) continue;
          const pal = mesh(new THREE.BoxGeometry(1.1, 0.12, depth * 0.95), wood); pal.position.set(x + px, y + 0.11, row.z); scene.add(pal);
          const n = 1 + Math.floor(r() * 3);
          for (let j = 0; j < n; j++) {
            const bw = 0.35 + r() * 0.5, bh = 0.25 + r() * 0.45, bd = 0.4 + r() * 0.5;
            const bx = mesh(new THREE.BoxGeometry(bw, bh, bd), new THREE.MeshStandardMaterial({ map: cardboardTexture(r), roughness: 0.95 }));
            bx.position.set(x + px + (r() - 0.5) * 0.5, y + 0.17 + bh / 2, row.z + (r() - 0.5) * 0.2); bx.rotation.y = (r() - 0.5) * 0.3; scene.add(bx);
          }
        }
      }
    }
  }
  for (const b of E.floor_boxes ?? []) { const m = mesh(new THREE.BoxGeometry(...b.size), new THREE.MeshStandardMaterial({ map: cardboardTexture(r), roughness: 0.95 })); m.position.set(b.pos[0], b.size[1] / 2, b.pos[1]); m.rotation.y = b.yaw ?? 0; scene.add(m); }
}

function workcell(scene, E, r) {
  const floorTex = concreteTexture(r, E.floor_tint ?? [105, 112, 118]);
  const floor = mesh(new THREE.PlaneGeometry(30, 30), new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.55 }), false, true);
  floor.rotation.x = -Math.PI / 2; scene.add(floor);
  // yellow/black hazard tape square around the robot zone
  const tape = canvasTexture(256, 32, (ctx, w, h) => { ctx.fillStyle = '#e8c010'; ctx.fillRect(0, 0, w, h); ctx.fillStyle = '#111'; for (let x = -h; x < w; x += 2 * h) { ctx.beginPath(); ctx.moveTo(x, h); ctx.lineTo(x + h, 0); ctx.lineTo(x + 2 * h, 0); ctx.lineTo(x + h, h); ctx.fill(); } }, [6, 1]);
  const tmat = new THREE.MeshStandardMaterial({ map: tape, roughness: 0.6 });
  const [cx, cz] = E.zone_center ?? [0, 0], hs = E.zone_half ?? 1.6;
  for (const [x, z, w, rot] of [[cx, cz - hs, 2 * hs, 0], [cx, cz + hs, 2 * hs, 0], [cx - hs, cz, 2 * hs, Math.PI / 2], [cx + hs, cz, 2 * hs, Math.PI / 2]]) {
    const m = mesh(new THREE.PlaneGeometry(w, 0.1), tmat, false, true); m.rotation.x = -Math.PI / 2; m.rotation.z = rot; m.position.set(x, 0.003, z); scene.add(m);
  }
  const wall = mesh(new THREE.PlaneGeometry(30, 7), std(E.wall ?? [0.62, 0.64, 0.66], 0.95), false, true); wall.position.set(0, 3.5, -(E.depth ?? 6)); scene.add(wall);
  const bench = mesh(new THREE.BoxGeometry(1.6, 0.9, 0.8), std([0.35, 0.36, 0.4], 0.6, 0.3)); bench.position.set(cx + (E.bench_dx ?? 1.2), 0.45, cz - 0.3); scene.add(bench);
  const top = mesh(new THREE.BoxGeometry(1.65, 0.04, 0.85), std([0.75, 0.7, 0.6], 0.8)); top.position.set(bench.position.x, 0.92, bench.position.z); scene.add(top);
  for (let i = 0; i < 4; i++) { const p = mesh(new THREE.BoxGeometry(0.12, 0.08, 0.12), std([0.2 + r() * 0.6, 0.2 + r() * 0.4, 0.2], 0.6, 0.3)); p.position.set(bench.position.x - 0.5 + i * 0.3, 0.98, bench.position.z + (r() - 0.5) * 0.3); scene.add(p); }
  // fence panels at the back (frames + mesh wires)
  const frame = std([0.95, 0.75, 0.05], 0.5, 0.2), wire = new THREE.LineBasicMaterial({ color: 0x222222 });
  for (let k = -3; k <= 3; k++) {
    const x = cx + k * 1.0, z = cz - (E.fence_dz ?? 2.6);
    const post = mesh(new THREE.BoxGeometry(0.05, 1.9, 0.05), frame); post.position.set(x, 0.95, z); scene.add(post);
    if (k < 3) { const rail = mesh(new THREE.BoxGeometry(1.0, 0.04, 0.04), frame); rail.position.set(x + 0.5, 1.88, z); scene.add(rail); const rail2 = rail.clone(); rail2.position.y = 0.15; scene.add(rail2);
      const pts = []; for (let i = 1; i < 10; i++) { pts.push(new THREE.Vector3(x + i * 0.1, 0.15, z), new THREE.Vector3(x + i * 0.1, 1.88, z)); } for (let j = 1; j < 17; j++) { pts.push(new THREE.Vector3(x, 0.15 + j * 0.1, z), new THREE.Vector3(x + 1, 0.15 + j * 0.1, z)); }
      scene.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), wire)); }
  }
  const shelf = mesh(new THREE.BoxGeometry(2.0, 1.8, 0.5), std([0.3, 0.33, 0.38], 0.7, 0.3)); shelf.position.set(cx - 2.8, 0.9, cz - 3.5); scene.add(shelf);
}

// ---------------------------------------------------------------- world
class World {
  static async create(spec) {
    const w = new World(spec);
    await w.addActors();
    return w;
  }
  constructor(spec) {
    this.spec = spec; const C = spec.camera; this.W = C.width; this.H = C.height;
    const r = rng(spec.seed ?? 1);
    this.renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: false, powerPreference: 'high-performance' });
    this.renderer.setSize(this.W, this.H, false); this.renderer.setPixelRatio(1);
    this.renderer.shadowMap.enabled = spec.shadows !== false; this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.scene = new THREE.Scene();
    const E = spec.environment ?? { type: 'warehouse' };
    this.scene.background = col(E.sky ?? [0.06, 0.065, 0.075]);
    if (E.fog) this.scene.fog = new THREE.Fog(col(E.sky ?? [0.06, 0.065, 0.075]), E.fog[0], E.fog[1]);
    if (E.type === 'workcell') workcell(this.scene, E, r); else warehouse(this.scene, E, r);
    this.lights = lights(this.scene, spec.lighting ?? {}, r);
    this.camera = new THREE.PerspectiveCamera(C.fov ?? 60, this.W / this.H, 0.05, 60);
    this.camBase = { pos: new THREE.Vector3(...C.position), target: new THREE.Vector3(...C.target) };
    this.actors = [];
    this.black = new THREE.MeshBasicMaterial({ color: 0x000000, fog: false });
    this.blackLine = new THREE.LineBasicMaterial({ color: 0x000000, fog: false });
    this.rtLum = new THREE.WebGLRenderTarget(this.W, this.H, { type: THREE.FloatType });
    this.rtId = new THREE.WebGLRenderTarget(this.W, this.H, { type: THREE.UnsignedByteType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    this.bufF = new Float32Array(this.W * this.H * 4); this.bufU = new Uint8Array(this.W * this.H * 4);
    this.exposure = spec.exposure ?? 100;
  }
  async addActors() {
    for (const A of this.spec.actors ?? []) {
      const ar = rng((this.spec.seed ?? 1) * 7919 + A.id * 104729);
      const idColor = new THREE.Color(A.id / 255, 0, 0);
      let obj;
      if (A.kind === 'human') obj = buildHuman(A.params ?? {}, ar);
      else if (A.kind === 'avatar') obj = await buildAvatar(A.params ?? {}, idColor);
      else if (A.kind === 'robot') obj = buildRobot(A.params ?? {}, ar);
      else if (A.kind === 'ur5e') obj = await buildUR5e(A.params ?? {});
      else if (A.kind === 'forklift') obj = buildForklift(A.params ?? {}, ar);
      else throw new Error('unknown actor kind ' + A.kind);
      obj.spec = A; obj.path = A.path ? new FloorPath(A.path) : null;
      if (A.position) obj.root.position.set(A.position[0], 0, A.position[1]);
      if (A.yaw !== undefined) obj.root.rotation.y = A.yaw;
      this.scene.add(obj.root); this.actors.push(obj);
      const idc = new THREE.MeshBasicMaterial({ color: idColor, fog: false });
      obj.root.traverse(o => { if (o.isMesh && !(obj.ownIdMaterials && o.userData.idMat)) o.userData.idMat = idc; });
    }
  }
  update(t) {
    for (const a of this.actors) {
      if (a.path) { const st = a.path.at(t); a.root.position.set(st.x, 0, st.z); a.root.rotation.y = st.heading; a.state = st; a.pose(st, t); }
      else { a.state = null; a.pose(t); }
    }
    for (const L of this.lights) {
      if (!L.flicker || !L.depth) continue;
      const m = 1 + L.depth * Math.sin(2 * Math.PI * L.flicker * t + L.phase);
      L.light.intensity = L.base * m; if (L.panel) L.panel.material.emissiveIntensity = 1.5 * m;
    }
    const C = this.spec.camera, sh = C.shake ?? 0;
    this.camera.position.copy(this.camBase.pos); this.camera.lookAt(this.camBase.target);
    if (sh) { this.camera.rotation.x += sh * Math.sin(2 * Math.PI * (C.shake_hz ?? 12) * t); this.camera.rotation.y += sh * Math.sin(2 * Math.PI * (C.shake_hz ?? 12) * 1.37 * t + 1.1); }
    this.scene.updateMatrixWorld(true);
  }
  renderFrame(t) {
    this.update(t);
    const R = this.renderer, N = this.W * this.H;
    R.setRenderTarget(this.rtLum); R.render(this.scene, this.camera);
    R.readRenderTargetPixels(this.rtLum, 0, 0, this.W, this.H, this.bufF);
    const lum = new Float32Array(N), f = this.bufF, W = this.W, H = this.H, k = this.exposure;
    for (let y = 0; y < H; y++) { const src = (H - 1 - y) * W, dst = y * W; for (let x = 0; x < W; x++) { const i = (src + x) * 4; lum[dst + x] = k * (0.2126 * f[i] + 0.7152 * f[i + 1] + 0.0722 * f[i + 2]); } }
    // ID pass: swap materials, no shadows, no fog
    const swapped = [];
    this.scene.traverse(o => { if (o.isMesh) { swapped.push([o, o.material]); o.material = o.userData.idMat ?? this.black; } else if (o.isLineSegments) { swapped.push([o, o.material]); o.material = this.blackLine; } });
    const bg = this.scene.background, fog = this.scene.fog; this.scene.background = new THREE.Color(0, 0, 0); this.scene.fog = null;
    const sm = R.shadowMap.enabled; R.shadowMap.enabled = false;
    R.setRenderTarget(this.rtId); R.render(this.scene, this.camera);
    R.readRenderTargetPixels(this.rtId, 0, 0, this.W, this.H, this.bufU);
    R.shadowMap.enabled = sm; this.scene.background = bg; this.scene.fog = fog;
    for (const [o, m] of swapped) o.material = m;
    R.setRenderTarget(null);
    const ids = new Uint8Array(N), u = this.bufU;
    for (let y = 0; y < H; y++) { const src = (H - 1 - y) * W, dst = y * W; for (let x = 0; x < W; x++) ids[dst + x] = u[(src + x) * 4]; }
    return { lum, ids };
  }
  states(t) {
    this.update(t);
    const out = [];
    for (const a of this.actors) {
      const kp = a.keypoints();
      const p = new THREE.Vector3(); a.root.getWorldPosition(p);
      const proj = p.clone().project(this.camera);
      out.push({ id: a.spec.id, kind: a.spec.kind, cls: a.spec.cls, world: [p.x, p.y, p.z],
                 image: [(proj.x + 1) / 2 * this.W, (1 - proj.y) / 2 * this.H], in_front: proj.z < 1,
                 speed: a.state ? a.state.speed : 0, heading: a.state ? a.state.heading : (a.spec.yaw ?? 0),
                 radius: a.radius ?? null, keypoints: kp });
    }
    return out;
  }
}

// ------------------------------------------------------------------ API
function b64(u8) { let s = ''; const C = 0x8000; for (let i = 0; i < u8.length; i += C) s += String.fromCharCode.apply(null, u8.subarray(i, i + C)); return btoa(s); }
let world = null;
window.evscene = {
  async init(spec) { world = await World.create(spec); const gl = world.renderer.getContext(); const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    return { ok: true, width: world.W, height: world.H, gl: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER), three: THREE.REVISION }; },
  renderBatch(times) {
    const N = world.W * world.H, lum = new Float32Array(N * times.length), ids = new Uint8Array(N * times.length);
    times.forEach((t, k) => { const fr = world.renderFrame(t); lum.set(fr.lum, k * N); ids.set(fr.ids, k * N); });
    return { lum: b64(new Uint8Array(lum.buffer)), ids: b64(ids) };
  },
  states(t) { return world.states(t); },
  snapshot(t) { world.update(t); world.renderer.setRenderTarget(null); world.renderer.toneMapping = THREE.ACESFilmicToneMapping; world.renderer.render(world.scene, world.camera); world.renderer.toneMapping = THREE.NoToneMapping; return world.renderer.domElement.toDataURL('image/png'); },
};
window.evscene.avatars = Object.keys(AVATARS);
window.evscene.joints = JOINTS;
window.evsceneReady = true;
