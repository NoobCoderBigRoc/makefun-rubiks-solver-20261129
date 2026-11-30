// Length-optimising two-phase (Kociemba-style) Rubik's Cube solver.
//
// Design notes:
// - Cubie model and move definitions follow the competition's cube (the
//   cubejs conventions the kit's checker uses): corners URF,UFL,ULB,UBR,
//   DFR,DLF,DBL,DRB; edges UR,UF,UL,UB,DR,DF,DL,DB,FR,FL,BL,BR; a move
//   number is face*3+power (power 0/1/2 = quarter/half/counter-quarter),
//   faces ordered U,R,F,D,L,B.
// - All lookup tables are generated at startup in memory (nothing but this
//   source ships in the repository). Phase 1 coordinates: corner twist
//   (3^7), edge flip (2^11), UD-slice position (C(12,4)). Phase 2
//   coordinates: corner permutation (8!), UD-edge permutation (8!),
//   slice-edge permutation (4!). Pruning tables are exact BFS distances
//   over coordinate pairs.
// - The search is deterministic: it is bounded by fixed node budgets,
//   never by the clock, so two executions write identical bytes. For each
//   cube it finds a first solution, then repeatedly tries to prove/find
//   strictly shorter ones (over the cube and its inverse) until the
//   budget is spent or no shorter two-phase solution exists.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cubie model
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];
const FACES = 'URFDLB';
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const invMove = (m) => m - (m % 3) + (2 - (m % 3));

function identityCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}
function cloneCube(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}
// c = c * b (cubie multiplication, the checker's convention)
function multiplyInto(c, b, tmp) {
  const cp = c.cp, co = c.co, ep = c.ep, eo = c.eo;
  const tcp = tmp.cp, tco = tmp.co, tep = tmp.ep, teo = tmp.eo;
  for (let i = 0; i < 8; i++) { const f = b.cp[i]; tcp[i] = cp[f]; tco[i] = (co[f] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const f = b.ep[i]; tep[i] = ep[f]; teo[i] = (eo[f] + b.eo[i]) % 2; }
  for (let i = 0; i < 8; i++) { cp[i] = tcp[i]; co[i] = tco[i]; }
  for (let i = 0; i < 12; i++) { ep[i] = tep[i]; eo[i] = teo[i]; }
}
const _tmp = { cp: new Array(8), co: new Array(8), ep: new Array(12), eo: new Array(12) };
function applyMove(c, m) {
  const b = BASIC[(m / 3) | 0];
  for (let k = 0, t = (m % 3) + 1; k < t; k++) multiplyInto(c, b, _tmp);
}

// ------------------------------------------------------------- facelet parsing
const CORNER_FACELET = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EDGE_FACELET = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
function fromFacelets(s) {
  const c = identityCube();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    c.cp[i] = j; c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    c.ep[i] = j; c.eo[i] = o;
  }
  return c;
}
function inverseCube(c) {
  const inv = identityCube();
  for (let i = 0; i < 8; i++) inv.cp[c.cp[i]] = i;
  for (let i = 0; i < 8; i++) inv.co[i] = (3 - c.co[inv.cp[i]]) % 3;
  for (let i = 0; i < 12; i++) inv.ep[c.ep[i]] = i;
  for (let i = 0; i < 12; i++) inv.eo[i] = c.eo[inv.ep[i]];
  return inv;
}

// ------------------------------------------------- whole-cube rotation views
// Rotating the whole cube in space by 120 degrees about the URF-DLB diagonal
// (and relabelling colours so the centres sit in the fixed scheme again) is
// a group automorphism that changes which axis the two-phase subgroup is
// built on. Solving such a rotated view can be far cheaper than solving the
// original orientation, so the solver tries all three axis views, each also
// inverted. The transform is computed on facelets: every facelet has a 3D
// position and outward normal; the rotation maps (x, y, z) to (z, x, y).
const FACE_GEOM = [
  (r, c) => [[c - 1, 1, r - 1], [0, 1, 0]],   // U: rows back->front, cols left->right
  (r, c) => [[1, 1 - r, 1 - c], [1, 0, 0]],   // R: rows top->bottom, cols front->back
  (r, c) => [[c - 1, 1 - r, 1], [0, 0, 1]],   // F: rows top->bottom, cols left->right
  (r, c) => [[c - 1, -1, 1 - r], [0, -1, 0]], // D: rows front->back, cols left->right
  (r, c) => [[-1, 1 - r, c - 1], [-1, 0, 0]], // L: rows top->bottom, cols back->front
  (r, c) => [[1 - c, 1 - r, -1], [0, 0, -1]], // B: rows top->bottom, cols right->left
];
const FPOS = [], FNRM = [];
for (let f = 0; f < 6; f++) for (let k = 0; k < 9; k++) {
  const [p, n] = FACE_GEOM[f]((k / 3) | 0, k % 3);
  FPOS.push(p); FNRM.push(n);
}
const _key3 = (v) => v.join(',');
const _faceletByPN = new Map();
for (let i = 0; i < 54; i++) _faceletByPN.set(_key3(FPOS[i]) + '|' + _key3(FNRM[i]), i);
const _rotVec = (v) => [v[2], v[0], v[1]];
function rotationPerm(power) {
  let img = FPOS.map((_, i) => i);
  for (let t = 0; t < power; t++) {
    const next = new Array(54);
    for (let i = 0; i < 54; i++) next[i] = _faceletByPN.get(_key3(_rotVec(FPOS[img[i]])) + '|' + _key3(_rotVec(FNRM[img[i]])));
    img = next;
  }
  return img;
}
function permuteString(s, img) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[img[i]] = s[i];
  return out.join('');
}
function toFacelets(c) {
  const s = new Array(54);
  for (let f = 0; f < 6; f++) s[f * 9 + 4] = FACES[f];
  for (let i = 0; i < 8; i++) {
    const cols = CORNER_COLOR[c.cp[i]];
    for (let k = 0; k < 3; k++) s[CORNER_FACELET[i][(c.co[i] + k) % 3]] = cols[k];
  }
  for (let i = 0; i < 12; i++) {
    const cols = EDGE_COLOR[c.ep[i]];
    s[EDGE_FACELET[i][c.eo[i]]] = cols[0];
    s[EDGE_FACELET[i][1 - c.eo[i]]] = cols[1];
  }
  return s.join('');
}
const IDSTR = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
function transformCube(cube, power) {
  const img = rotationPerm(power);
  const rotId = permuteString(IDSTR, img);
  const map = {};
  for (let f = 0; f < 6; f++) map[rotId[f * 9 + 4]] = FACES[f];
  const s = permuteString(toFacelets(cube), img).split('').map((ch) => map[ch]).join('');
  return fromFacelets(s);
}
// Face permutations of the two transforms (image of each face under the
// transform), measured against the move tables: T1 sends U->F, R->U, F->R,
// D->B, L->D, B->L; T2 is its inverse. A solution found in a rotated view is
// mapped back with the inverse transform's face permutation.
const FACE_MAP_T1 = [2, 0, 1, 5, 3, 4];
const FACE_MAP_T2 = [1, 2, 0, 4, 5, 3];
function mapMoves(s, fm) { return s.map((m) => fm[(m / 3) | 0] * 3 + (m % 3)); }
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ----------------------------------------------------------------- coordinates
const Cnk = [];
for (let n = 0; n <= 12; n++) { Cnk.push(new Array(13).fill(0)); for (let k = 0; k <= n; k++) Cnk[n][k] = k === 0 || k === n ? 1 : Cnk[n - 1][k - 1] + Cnk[n - 1][k]; }
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function twistOf(co) { let v = 0; for (let i = 6; i >= 0; i--) v = v * 3 + co[i]; return v; }
function flipOf(eo) { let v = 0; for (let i = 10; i >= 0; i--) v = v * 2 + eo[i]; return v; }
function sliceOf(ep) {
  // combinatorial rank of the set of positions holding slice cubies (8..11)
  let rank = 0, k = 0;
  for (let j = 0; j < 12; j++) if (ep[j] >= 8) { k++; rank += Cnk[j][k]; }
  return rank;
}
const SLICE_GOAL = 494; // positions {8,9,10,11}: C(8,1)+C(9,2)+C(10,3)+C(11,4)
function permIndex(p, n) {
  let idx = 0;
  for (let i = 0; i < n; i++) { let c = 0; for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++; idx = idx * (n - i) + c; }
  return idx;
}
function permDecode(idx, n) {
  // Inverse of permIndex: digits are the mixed-radix counts of later-smaller
  // elements; processing left to right, p[i] is the digits[i]-th smallest of
  // the values not yet placed.
  const digits = new Array(n);
  for (let i = n - 1; i >= 0; i--) { digits[i] = idx % (n - i); idx = ((idx / (n - i)) | 0); }
  const rem = []; for (let i = 0; i < n; i++) rem.push(i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) p[i] = rem.splice(digits[i], 1)[0];
  return p;
}
function sliceSubset(rank) {
  const sub = [];
  let r = rank;
  for (let k = 4; k >= 1; k--) {
    let s = k - 1;
    while (Cnk[s + 1][k] <= r) s++;
    sub.push(s); r -= Cnk[s][k];
  }
  return sub.reverse();
}
function cornerPermOf(cp) { return permIndex(cp, 8); }
function udEdgePermOf(ep) { return permIndex(ep.slice(0, 8), 8); }
function slicePermOf(ep) { return permIndex([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8], 4); }

// ------------------------------------------------------------- table generation
function twistRep(t) {
  const c = identityCube();
  let sum = 0;
  for (let i = 0; i < 7; i++) { c.co[i] = t % 3; sum += c.co[i]; t = (t / 3) | 0; }
  c.co[7] = (3 - (sum % 3)) % 3;
  return c;
}
function flipRep(f) {
  const c = identityCube();
  let sum = 0;
  for (let i = 0; i < 11; i++) { c.eo[i] = (f >> i) & 1; sum += c.eo[i]; }
  c.eo[11] = sum % 2;
  return c;
}
function sliceRep(s) {
  const c = identityCube();
  const sub = sliceSubset(s);
  let ud = 0, sl = 8;
  for (let j = 0; j < 12; j++) c.ep[j] = sub.includes(j) ? sl++ : ud++;
  return c;
}
function cornerRep(x) { const c = identityCube(); c.cp = permDecode(x, 8); return c; }
function udEdgeRep(x) { const c = identityCube(); const p = permDecode(x, 8); for (let i = 0; i < 8; i++) c.ep[i] = p[i]; return c; }
function slicePermRep(x) { const c = identityCube(); const p = permDecode(x, 4); for (let i = 0; i < 4; i++) c.ep[8 + i] = 8 + p[i]; return c; }

const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U,U2,U',D,D2,D',R2,F2,L2,B2
const P2_FACE = P2_MOVES.map((m) => (m / 3) | 0);

function buildMoveTable(size, moves, repFn, coordFn) {
  const table = new Uint16Array(size * moves.length);
  for (let coord = 0; coord < size; coord++) {
    const rep = repFn(coord);
    for (let i = 0; i < moves.length; i++) {
      const c = cloneCube(rep);
      applyMove(c, moves[i]);
      table[coord * moves.length + i] = coordFn(c);
    }
  }
  return table;
}
function bfsPairs(sizeA, sizeB, goalA, goalB, tableA, tableB, movesCount) {
  const prun = new Uint8Array(sizeA * sizeB).fill(255);
  const queue = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  const start = goalA * sizeB + goalB;
  prun[start] = 0; queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const d = prun[cur] + 1;
    const baseA = a * movesCount, baseB = b * movesCount;
    for (let m = 0; m < movesCount; m++) {
      const nidx = tableA[baseA + m] * sizeB + tableB[baseB + m];
      if (prun[nidx] === 255) { prun[nidx] = d; queue[tail++] = nidx; }
    }
  }
  return prun;
}

let twistMove, flipMove, sliceMove, cornerMove, udEdgeMove, slicePermMove;
let prunTS, prunFS, prunTF, prunCS, prunES;
function initTables() {
  twistMove = buildMoveTable(2187, ALL_MOVES, twistRep, (c) => twistOf(c.co));
  flipMove = buildMoveTable(2048, ALL_MOVES, flipRep, (c) => flipOf(c.eo));
  sliceMove = buildMoveTable(495, ALL_MOVES, sliceRep, (c) => sliceOf(c.ep));
  cornerMove = buildMoveTable(40320, P2_MOVES, cornerRep, (c) => cornerPermOf(c.cp));
  udEdgeMove = buildMoveTable(40320, P2_MOVES, udEdgeRep, (c) => udEdgePermOf(c.ep));
  slicePermMove = buildMoveTable(24, P2_MOVES, slicePermRep, (c) => slicePermOf(c.ep));
  prunTS = bfsPairs(2187, 495, 0, SLICE_GOAL, twistMove, sliceMove, 18);
  prunFS = bfsPairs(2048, 495, 0, SLICE_GOAL, flipMove, sliceMove, 18);
  prunTF = bfsPairs(2187, 2048, 0, 0, twistMove, flipMove, 18);
  prunCS = bfsPairs(40320, 24, 0, 0, cornerMove, slicePermMove, 10);
  prunES = bfsPairs(40320, 24, 0, 0, udEdgeMove, slicePermMove, 10);
}
function h1(twist, flip, slice) {
  const a = prunTS[twist * 495 + slice], b = prunFS[flip * 495 + slice], c = prunTF[twist * 2048 + flip];
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}
function h2(corn, ude, sp) {
  const a = prunCS[corn * 24 + sp], b = prunES[ude * 24 + sp];
  return a > b ? a : b;
}

// ---------------------------------------------------------------------- search
const BUDGET_OUT = { budget: true };
// Deterministic alternative child orderings for the two searches. A capped
// attempt fails because its fixed order did not reach a solution in time;
// rotating the order between attempts explores a different subtree first.
const ORD1S = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
  [15, 16, 17, 12, 13, 14, 9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2],
  [1, 4, 7, 10, 13, 16, 0, 3, 6, 9, 12, 15, 2, 5, 8, 11, 14, 17],
];
const ORD2S = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
  [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
  [6, 7, 8, 9, 1, 4, 0, 2, 3, 5],
];
let ord1 = ORD1S[0], ord2 = ORD2S[0];
const path1 = [];
const path2 = [];
let attemptSol = null;

function p2dfs(corn, ude, sp, depth, lastFace, st) {
  if (++st.nodes > st.budget) throw BUDGET_OUT;
  const a = prunCS[corn * 24 + sp], b = prunES[ude * 24 + sp];
  const h = a > b ? a : b;
  if (h > depth) return false;
  if (h === 0) return true;
  const cb = corn * 10, ub = ude * 10, sb = sp * 10;
  for (let oi = 0; oi < 10; oi++) {
    const i = ord2[oi];
    const f = P2_FACE[i];
    if (f === lastFace) continue;
    if (lastFace >= 0 && f % 3 === lastFace % 3 && f < lastFace) continue;
    path2.push(P2_MOVES[i]);
    if (p2dfs(cornerMove[cb + i], udEdgeMove[ub + i], slicePermMove[sb + i], depth - 1, f, st)) return true;
    path2.pop();
  }
  return false;
}

// Phase-1 DFS to an exact depth: `remaining` phase-1 moves left, `totalLeft`
// moves left overall. The phase-1 coordinates are tracked incrementally
// through move tables, so a node costs only a few array lookups. The
// phase-2 coordinates are only defined inside the subgroup, so on reaching
// it (at the exact target depth) they are read off a cubie cube rebuilt
// from the current path - leaves are rare compared with tree nodes.
let attemptBase = null;
function p1dfs(twist, flip, slice, remaining, totalLeft, lastFace, st) {
  if (++st.nodes > st.budget) throw BUDGET_OUT;
  const pa = prunTS[twist * 495 + slice], pb = prunFS[flip * 495 + slice], pc = prunTF[twist * 2048 + flip];
  const h = pa > pb ? (pa > pc ? pa : pc) : (pb > pc ? pb : pc);
  if (h > remaining) return false;
  if (remaining === 0) { // h === 0 here, so the cube is in the subgroup
    const work = cloneCube(attemptBase);
    for (const m of path1) applyMove(work, m);
    const corn = cornerPermOf(work.cp), ude = udEdgePermOf(work.ep), sp = slicePermOf(work.ep);
    const hh = h2(corn, ude, sp);
    if (hh > totalLeft) return false;
    path2.length = 0;
    for (let d2 = hh; d2 <= totalLeft; d2++) {
      if (p2dfs(corn, ude, sp, d2, lastFace, st)) { attemptSol = path1.concat(path2); return true; }
    }
    return false;
  }
  const tb = twist * 18, fb = flip * 18, sb = slice * 18;
  for (let oi = 0; oi < 18; oi++) {
    const m = ord1[oi];
    const f = (m / 3) | 0;
    if (f === lastFace) continue;
    if (lastFace >= 0 && f % 3 === lastFace % 3 && f < lastFace) continue;
    path1.push(m);
    if (p1dfs(twistMove[tb + m], flipMove[fb + m], sliceMove[sb + m],
      remaining - 1, totalLeft - 1, f, st)) return true;
    path1.pop();
  }
  return false;
}

// Find a two-phase solution of total length at most T, or null. Phase-1
// depth is enumerated increasingly (shortest phase 1 first) and capped:
// beyond MAX_PHASE1 the phase-2 part would have to be implausibly short.
const MAX_PHASE1 = 13;
function attempt(cubie, T, st, ordIdx) {
  const oi = ordIdx || 0;
  ord1 = ORD1S[oi % 3]; ord2 = ORD2S[oi % 3];
  const twist = twistOf(cubie.co), flip = flipOf(cubie.eo), slice = sliceOf(cubie.ep);
  attemptBase = cubie;
  const maxD1 = Math.min(T, MAX_PHASE1);
  for (let d1 = h1(twist, flip, slice); d1 <= maxD1; d1++) {
    path1.length = 0; attemptSol = null;
    if (p1dfs(twist, flip, slice, d1, T, -1, st)) return attemptSol;
  }
  return null;
}
// Run one attempt with its own node cap; reports whether the cap was hit.
function attemptCapped(cubie, T, st, cap, ordIdx) {
  st.budget = st.nodes + cap;
  try { return { sol: attempt(cubie, T, st, ordIdx || 0), capped: false }; }
  catch (e) { if (e === BUDGET_OUT) return { sol: null, capped: true }; throw e; }
}

// Merge adjacent same-face turns (the phase boundary can create them).
function mergeMoves(moves) {
  const out = [];
  for (const m of moves) {
    const f = (m / 3) | 0, q = (m % 3) + 1;
    const top = out[out.length - 1];
    if (top && top[0] === f) {
      top[1] = (top[1] + q) % 4;
      if (top[1] === 0) out.pop();
    } else out.push([f, q]);
  }
  return out.map(([f, q]) => f * 3 + (q - 1));
}
function invertSolution(moves) {
  return mergeMoves(moves.slice().reverse().map(invMove));
}

// Solve one cube. Six views of the same cube are searched: the cube, its
// inverse, and the two whole-cube rotations (each also inverted) - the
// two-phase subgroup sits on a different axis in each view, and one view is
// often far cheaper than the others. First every view gets a capped attempt
// at 22 moves and the shortest solution wins. Then strictly-shorter
// attempts cycle through the views, cheapest first (by first-round cost),
// until none improves. Budgets are deterministic node counts, never clock
// readings: a per-attempt cap, a per-level cap (a level where every view
// caps out is the usual place money dies), a per-cube cap, and a fair-share
// slice of the global budget so early cubes cannot starve later ones.
// Proving that no shorter solution exists is far more expensive than
// finding one, so caps, not proofs, end most improvement rounds.
const FIRST_CAP = 4000000;
const IMPROVE_CAPS = [10000000, 5000000, 5000000, 5000000, 5000000, 5000000];
const LEVEL_BUDGET = 19000000;
const PER_CUBE_NODES = 55000000;
function buildVariants(cube) {
  const inv = inverseCube(cube);
  const t1 = transformCube(cube, 1);
  const t2 = transformCube(cube, 2);
  return [
    { state: cube, unmap: (s) => mergeMoves(s) },
    { state: inv, unmap: (s) => invertSolution(s) },
    { state: t1, unmap: (s) => mergeMoves(mapMoves(s, FACE_MAP_T2)) },
    { state: inverseCube(t1), unmap: (s) => mergeMoves(mapMoves(invertSolution(s), FACE_MAP_T2)) },
    { state: t2, unmap: (s) => mergeMoves(mapMoves(s, FACE_MAP_T1)) },
    { state: inverseCube(t2), unmap: (s) => mergeMoves(mapMoves(invertSolution(s), FACE_MAP_T1)) },
  ];
}
function solveCube(cube, gst, ceiling) {
  if (isSolved(cube)) return [];
  const variants = buildVariants(cube);
  const start = gst.nodes;
  const first = [];
  let best = null;
  for (const v of variants) {
    const before = gst.nodes;
    const r = attemptCapped(v.state, 22, gst, FIRST_CAP);
    first.push({ v, used: gst.nodes - before });
    if (r.sol) {
      const s = v.unmap(r.sol);
      if (!best || s.length < best.length) best = s;
    }
  }
  if (!best) return null;
  const ordered = first.slice().sort((a, b) => a.used - b.used).map((f) => f.v);
  let T = best.length - 1;
  let level = 0;
  while (T >= 14) {
    if (gst.nodes - start > PER_CUBE_NODES || gst.nodes > ceiling) break;
    let improved = false;
    let levelSpent = 0;
    level++;
    for (let vi = 0; vi < ordered.length; vi++) {
      if (levelSpent > LEVEL_BUDGET || gst.nodes - start > PER_CUBE_NODES || gst.nodes > ceiling) break;
      const before = gst.nodes;
      const r = attemptCapped(ordered[vi].state, T, gst, IMPROVE_CAPS[vi], level + vi);
      levelSpent += gst.nodes - before;
      if (r.sol) { best = ordered[vi].unmap(r.sol); improved = true; break; }
    }
    if (!improved) break;
    T = best.length - 1;
  }
  return best;
}

// ------------------------------------------------------------------------- main
// Deterministic global budget: the whole run tracks one node counter. If
// earlier cubes used a lot, later cubes skip improvements (the first-
// solution attempts always keep their full cap, so every cube is solved
// regardless). Node counts are exact, so output bytes never vary.
const GLOBAL_NODE_BUDGET = 420000000;
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
initTables();
const gst = { nodes: 0, budget: 0 };
const ids = readdirSync(I).sort();
for (let idx = 0; idx < ids.length; idx++) {
  const id = ids[idx];
  const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  const ceiling = (GLOBAL_NODE_BUDGET * (idx + 1)) / ids.length;
  let sol = solveCube(cube, gst, ceiling);
  if (!sol) { // unreachable in practice: the first attempt is cheap
    const s = attempt(cube, 24, { nodes: 0, budget: 100000000 });
    sol = s ? mergeMoves(s) : [];
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), sol.map(moveName).join(' ') + '\n');
}
