// Realistic assets for the evscene 3D renderer. MIT licence (code); see assets/CREDITS.md for asset licences.
//
//  * Rocketbox avatars (MIT) animated with motion-capture clips on the shared Bip01 skeleton.
//    Root motion is removed from the clips; walk playback is driven by the distance travelled,
//    so feet do not slide at any walking speed. All clip times are set explicitly from t, which
//    keeps rendering deterministic.
//  * Universal Robots UR5e meshes and kinematic chain from MuJoCo Menagerie (BSD-3), with a
//    two-finger gripper modelled in code.

import * as THREE from './three.module.min.js';
import { FBXLoader } from './jsm/loaders/FBXLoader.js';

export const AVATARS = {
  Construction_Male_01: { female: false, tex: ['body', 'head', 'helmet', 'tools', 'opacity'], label: 'worker, male, plaid shirt, ear defenders' },
  Construction_Female_01: { female: true, tex: ['body', 'head', 'helmet'], label: 'worker, female, hi-vis vest' },
  Business_Male_01: { female: false, tex: ['body', 'head', 'opacity'], label: 'engineer, male, dark suit' },
};
export const JOINTS = ['Bip01_Head', 'Bip01_Neck', 'Bip01_Spine2', 'Bip01_Pelvis', 'Bip01_L_UpperArm', 'Bip01_L_Forearm', 'Bip01_L_Hand',
  'Bip01_L_Finger2', 'Bip01_R_UpperArm', 'Bip01_R_Forearm', 'Bip01_R_Hand', 'Bip01_R_Finger2', 'Bip01_L_Thigh', 'Bip01_L_Calf',
  'Bip01_L_Foot', 'Bip01_R_Thigh', 'Bip01_R_Calf', 'Bip01_R_Foot'];

const loader = new FBXLoader();
const cache = { buf: {}, tex: {}, alpha: {}, clips: null, ur5e: null };

async function fetchBuf(url) {
  if (!cache.buf[url]) {
    const r = await fetch(url);
    if (!r.ok) throw new Error('missing asset ' + url);
    cache.buf[url] = await r.arrayBuffer();
  }
  return cache.buf[url];
}

async function texture(url, srgb = true) {
  if (!cache.tex[url]) {
    const t = await new THREE.TextureLoader().loadAsync(url);
    t.anisotropy = 4; t.flipY = true;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    cache.tex[url] = t;
  }
  return cache.tex[url];
}

// alpha channel -> luminance texture, for exact cut-outs in the ID pass (alphaMap reads green)
function alphaAsMap(tex) {
  const key = tex.uuid;
  if (!cache.alpha[key]) {
    const img = tex.image, c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0);
    const d = ctx.getImageData(0, 0, c.width, c.height);
    for (let i = 0; i < d.data.length; i += 4) { const a = d.data[i + 3]; d.data[i] = d.data[i + 1] = d.data[i + 2] = a; d.data[i + 3] = 255; }
    ctx.putImageData(d, 0, 0);
    const t = new THREE.CanvasTexture(c); t.flipY = tex.flipY; t.needsUpdate = true;
    cache.alpha[key] = t;
  }
  return cache.alpha[key];
}

// Remove root motion (as in the RCSY testbed): returns forward speed (m/s) for walk clips.
function stripRootMotion(clip, walk) {
  const tr = clip.tracks.find(k => k.name === 'Bip01.position');
  if (!tr) return 0;
  const v = tr.values, n = tr.times.length, T = tr.times[n - 1] - tr.times[0];
  const x0 = v[0], z0 = v[2], dz = v[3 * (n - 1) + 2] - z0;
  let xm = 0; for (let i = 0; i < n; i++) xm += v[3 * i] / n;
  for (let i = 0; i < n; i++) {
    if (walk) { v[3 * i] -= xm; v[3 * i + 2] -= z0 + dz * (tr.times[i] - tr.times[0]) / T; }
    else { v[3 * i] -= x0; v[3 * i + 2] -= z0; }
  }
  clip.tracks = clip.tracks.filter(k => !k.name.startsWith('Bip01_Footsteps'));
  return walk ? dz / 100 / T : 0;     // clips are in centimetres
}

export async function loadClips() {
  if (cache.clips) return cache.clips;
  const get = async (n) => loader.parse(await fetchBuf('assets/anim/' + n + '.fbx'), '').animations[0];
  const [walkM, walkF, idle, work, look] = await Promise.all(['m_walk_neutral', 'f_walk_neutral', 'm_idle_neutral_01', 'm_work_table', 'm_idle_look_around_01'].map(get));
  const C = { walkM, walkF, idle, work, look };
  C.walkMv = stripRootMotion(walkM, true); C.walkFv = stripRootMotion(walkF, true);
  stripRootMotion(idle, false); stripRootMotion(work, false); stripRootMotion(look, false);
  cache.clips = C;
  return C;
}

export async function buildAvatar(P, idColor) {
  const name = P.avatar ?? 'Construction_Male_01';
  const meta = AVATARS[name];
  if (!meta) throw new Error('unknown avatar ' + name);
  const clips = await loadClips();
  const model = loader.parse(await fetchBuf('assets/av/' + name + '.fbx'), '');
  model.children.filter(o => o.isLight).forEach(o => model.remove(o));
  const pending = [];
  model.traverse(o => {
    if (!o.isMesh) return;
    o.castShadow = o.receiveShadow = true; o.frustumCulled = false;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    const lit = [], ids = [];
    for (const m of mats) {
      const key = meta.tex.find(k => m.name.toLowerCase().endsWith('_' + k)) || 'body';
      const url = `assets/av/${name}/${key}.${key === 'opacity' ? 'png' : 'jpg'}`;
      const mat = new THREE.MeshStandardMaterial({ name: m.name, roughness: key === 'helmet' ? 0.45 : 0.75, metalness: 0 });
      const idm = new THREE.MeshBasicMaterial({ color: idColor, fog: false });
      if (key === 'opacity') { mat.alphaTest = 0.45; mat.side = THREE.DoubleSide; idm.alphaTest = 0.45; idm.side = THREE.DoubleSide; }
      if (P.tint && key === 'body') mat.color = new THREE.Color().setRGB(...P.tint);
      pending.push(texture(url).then(t => { mat.map = t; mat.needsUpdate = true; if (key === 'opacity') { idm.alphaMap = alphaAsMap(t); idm.needsUpdate = true; } }));
      lit.push(mat); ids.push(idm);
    }
    o.material = Array.isArray(o.material) ? lit : lit[0];
    o.userData.idMat = Array.isArray(o.userData.idMatSrc = o.material) ? ids : ids[0];
  });
  await Promise.all(pending);
  model.scale.setScalar(0.01 * (P.height ? P.height / (meta.female ? 1.77 : name === 'Business_Male_01' ? 1.81 : 1.85) : 1));
  const root = new THREE.Group(); root.add(model);
  const mixer = new THREE.AnimationMixer(model);
  const walk = meta.female ? clips.walkF : clips.walkM, walkV = meta.female ? clips.walkFv : clips.walkMv;
  const still = { idle: clips.idle, work: clips.work, look: clips.look }[P.behaviour ?? 'idle'] ?? clips.idle;
  const A = { walk: mixer.clipAction(walk), still: mixer.clipAction(still) };
  for (const a of Object.values(A)) { a.play(); a.setEffectiveWeight(0); }
  const bones = JOINTS.map(n => model.getObjectByName(n));
  const offset = (P.phase ?? 0);
  function pose(st, t) {
    const w = THREE.MathUtils.clamp(st.speed / 0.25, 0, 1);
    const scale = model.scale.x / 0.01;
    A.walk.time = ((st.dist / (walkV * scale)) + offset) % walk.duration;
    A.still.time = (t + offset * 3.7) % still.duration;
    A.walk.setEffectiveWeight(w); A.still.setEffectiveWeight(1 - w);
    A.walk.setEffectiveTimeScale(0); A.still.setEffectiveTimeScale(0);
    mixer.update(0);
  }
  function keypoints() {
    const v = (o) => { const p = new THREE.Vector3(); o.getWorldPosition(p); return [p.x, p.y, p.z]; };
    const J = {}; JOINTS.forEach((n, i) => { if (bones[i]) J[n.replace('Bip01_', '')] = v(bones[i]); });
    return { pelvis: J.Pelvis, chest: J.Spine2, head: J.Head, hand_l: J.L_Hand, hand_r: J.R_Hand, foot_l: J.L_Foot, foot_r: J.R_Foot, joints: J };
  }
  return { root, pose, keypoints, radius: 0.18, ownIdMaterials: true };
}

// --------------------------------------------------------------- UR5e
const CHAIN = [
  { pos: [0, 0, 0.163], quat: [1, 0, 0, 0], axis: [0, 0, 1], link: 'shoulder' },
  { pos: [0, 0.138, 0], quat: [1, 0, 1, 0], axis: [0, 1, 0], link: 'upperarm' },
  { pos: [0, -0.131, 0.425], quat: [1, 0, 0, 0], axis: [0, 1, 0], link: 'forearm' },
  { pos: [0, 0, 0.392], quat: [1, 0, 1, 0], axis: [0, 1, 0], link: 'wrist1' },
  { pos: [0, 0.127, 0], quat: [1, 0, 0, 0], axis: [0, 0, 1], link: 'wrist2' },
  { pos: [0, 0, 0.1], quat: [1, 0, 0, 0], axis: [0, 1, 0], link: 'wrist3' },
];
const BASE_QUAT = [0, 0, 0, -1], SITE = { pos: [0, 0.1, 0], quat: [-1, 1, 0, 0] }, TOOL_Z = 0.205;
const quat = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]).normalize();   // MuJoCo (w, x, y, z)
const UR_COLOURS = { black: 0x141414, jointgray: 0x4a4a4a, linkgray: 0xd2d2d2, urblue: 0x7dadcc };

// arrays are stored as base64-encoded little-endian binary
function b64array(s, Type) {
  const bin = atob(s), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Type(u8.buffer);
}

export async function loadUR5e() {
  if (cache.ur5e) return cache.ur5e;
  const r = await fetch('assets/robot/ur5e.json');
  if (!r.ok) throw new Error('missing robot model');
  const data = await r.json(), out = {};
  for (const [link, parts] of Object.entries(data)) {
    out[link] = parts.map(p => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(b64array(p.pos, Float32Array), 3));
      g.setAttribute('normal', new THREE.BufferAttribute(b64array(p.nrm, Float32Array), 3));
      g.setIndex(new THREE.BufferAttribute(b64array(p.idx, Uint32Array), 1));
      return { g, m: p.mat };
    });
  }
  cache.ur5e = out;
  return out;
}

export async function buildUR5e(P) {
  const geo = await loadUR5e();
  const mats = {};
  for (const [k, c] of Object.entries(UR_COLOURS)) mats[k] = new THREE.MeshStandardMaterial({ color: c, roughness: k === 'linkgray' ? 0.35 : 0.5, metalness: k === 'linkgray' ? 0.6 : 0.2 });
  const root = new THREE.Group();
  const ped = P.pedestal ?? 0.75;
  if (ped > 0) {
    const pm = new THREE.Mesh(new THREE.BoxGeometry(0.42, ped, 0.42), new THREE.MeshStandardMaterial({ color: 0x4d5054, roughness: 0.6, metalness: 0.4 }));
    pm.position.y = ped / 2; pm.castShadow = pm.receiveShadow = true; root.add(pm);
  }
  const zup = new THREE.Group(); zup.rotation.x = -Math.PI / 2; zup.position.y = ped; root.add(zup);
  const base = new THREE.Group(); base.quaternion.copy(quat(BASE_QUAT)); zup.add(base);
  const addLink = (grp, name) => { for (const p of geo[name]) { const m = new THREE.Mesh(p.g, mats[p.m] ?? mats.linkgray); m.castShadow = m.receiveShadow = true; grp.add(m); } };
  addLink(base, 'base');
  const joints = [], axes = [];
  let parent = base;
  for (const c of CHAIN) {
    const fixed = new THREE.Group(); fixed.position.set(...c.pos); fixed.quaternion.copy(quat(c.quat)); parent.add(fixed);
    const j = new THREE.Group(); fixed.add(j); addLink(j, c.link);
    joints.push(j); axes.push(new THREE.Vector3(...c.axis)); parent = j;
  }
  const site = new THREE.Group(); site.position.set(...SITE.pos); site.quaternion.copy(quat(SITE.quat)); parent.add(site);
  const dark = new THREE.MeshStandardMaterial({ color: 0x1d1f22, roughness: 0.45, metalness: 0.3 });
  const steel = new THREE.MeshStandardMaterial({ color: 0xb8bcc2, roughness: 0.3, metalness: 0.9 });
  const box = (w, h, d, m, x, y, z, par) => { const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); b.position.set(x, y, z); b.castShadow = b.receiveShadow = true; par.add(b); return b; };
  const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.037, 0.037, 0.02, 24), steel); flange.rotation.x = Math.PI / 2; flange.position.z = 0.01; site.add(flange);
  box(0.075, 0.09, 0.1, dark, 0, 0, 0.07, site);
  const fingers = [-1, 1].map(sd => { const f = new THREE.Group(); box(0.016, 0.032, 0.085, dark, 0, 0, 0.155, f); box(0.005, 0.028, 0.035, steel, -sd * 0.009, 0, 0.182, f); site.add(f); f.userData.s = sd; return f; });
  const tcp = new THREE.Group(); tcp.position.z = TOOL_Z; site.add(tcp);
  const M = P.motion ?? {};
  const c0 = M.center ?? [0, -1.3, 1.7, -1.97, -1.57, 0];
  const amp = M.amp ?? [0.9, 0.35, 0.45, 0.4, 0.5, 1.0], fr = M.freq ?? [0.15, 0.22, 0.27, 0.31, 0.2, 0.4], ph = M.phase ?? [0, 1, 2, 3, 4, 5];
  function pose(t) {
    for (let i = 0; i < 6; i++) joints[i].quaternion.setFromAxisAngle(axes[i], c0[i] + amp[i] * Math.sin(2 * Math.PI * fr[i] * t + ph[i]));
    const g = 0.5 + 0.5 * Math.sin(2 * Math.PI * (M.grip_freq ?? 0.3) * t);
    for (const f of fingers) f.position.x = f.userData.s * (0.012 + 0.05 * g);
  }
  function keypoints() {
    const v = (o) => { const p = new THREE.Vector3(); o.getWorldPosition(p); return [p.x, p.y, p.z]; };
    return { base: v(base), shoulder: v(joints[1]), elbow: v(joints[2]), wrist: v(joints[3]), wrist2: v(joints[4]), tool: v(tcp),
             link_radii: [0.075, 0.06, 0.05, 0.045, 0.045] };
  }
  return { root, pose, keypoints };
}
