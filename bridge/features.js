/* Observation features for the network, computed in the worker (the state never leaves Node).

   observe(g) evaluates every candidate of the current agent turn on a copy of the state, the
   way the JS KI's planner does (kiPlan): run the candidate, play the combat phase, score with
   kiValue. Candidates that fail on the copy are dropped, so the network only sees legal
   actions. The same evaluation gives the teacher label: the candidate the KI planner would
   take next (one step of kiPlan at level "schwer"), or "end" when nothing is worth it.

   Layout (all float32, sent base64-encoded):
     grid   [GRID_C, h, w]            map planes as big as the map (custom maps up to 48 × 48),
                                      seats relative to the observer
     glob   [GLOB_N]                  game and per-seat vectors
     cand   [n, CAND_F]               one row per candidate, the last row is "end"
     pos    [n, 2] int32              target cell of a candidate (r, c) or (-1, -1)
   Seats: slot 0 is the observer, then the other empires in turn order (up to MAX_PLAYERS = 8).
   The barbarians (events) are no seat: they have their own map planes.
   Every input has a name (dims.names); hochciv_ki/widen.py carries trained weights over to a
   new layout by these names, new inputs start at zero weight.                              */
'use strict';

const NSEAT = 8;
const TERRAINS = ['G', 'W', 'B', 'F', 'M', 'I', 'V', 'X'];
// [nation, abilities]: the base nations, then the experimental ones of v111/v112 (EXP_CIVS)
const FIXED_CIVS = [
  ['griechenland', ['basis', 'gratistech', 'rueckschau']], ['england', ['basis', 'gruenden', 'kuestenstaedte']],
  ['russland', ['basis', 'wachstum', 'siedler']], ['wikinger', ['basis', 'kampfertrag', 'armeemacht']],
  ['rom', ['basis', 'viaappia']], ['venedig', ['basis']], ['azteken', ['basis']], ['aegypten', ['basis']],
  ['deutschland', ['basis']], ['maya', ['basis']], ['china', ['basis']], ['usa', ['basis']]];
const CAND_TYPES = ['tech', 'free', 'back', 'pick', 'copyf', 'copyp', 'gfree', 'grow', 'found',
  'road1', 'road2', 'slave', 'col', 'wonder', 'power', 'strike', 'defend', 'flank', 'end'];

function makeFeatures(E, konst) {
  const fn = name => (typeof E[name] === 'function' ? E[name] : konst(name));
  /* A siege as the nets learned it (counter / 2, two hits in a row): 1/2 when the next hit takes
     the city, 0 before. Since v114 a capital needs three hits (siegeHitsLeft): its first one still
     says 0, so the scale and the meaning stay. Older engines have no siegeHitsLeft: two hits. */
  const HITS_LEFT = fn('siegeHitsLeft');
  const siegeLevel = (S, e, city) => {
    const left = HITS_LEFT ? HITS_LEFT(S, e, city) : 2 - ((S.sieges || {})[e + '|' + city.id] || 0);
    return Math.min(1, Math.max(0, 2 - left) / 2);
  };
  const citiesOf = fn('citiesOf'), armiesOf = fn('armiesOf'), popOf = fn('popOf'),
    worldPop = fn('worldPop'), roadLevel = fn('roadLevel'),
    capitalsTaken = fn('capitalsTaken'), abilitiesOf = fn('abilitiesOf'),
    wonderCost = fn('wonderCost'), hasWonder = fn('hasWonder');
  const claimsLeft = fn('claimsLeft'), copyWaysOpen = fn('copyWaysOpen'),
    freeTechsLeft = fn('freeTechsLeft'), freeTechOptions = fn('freeTechOptions'), isAbil = fn('isAbil');
  const empireCount = S => S.players.filter(p => p.kind !== 'barbar').length;   // barbarians come last
  const TECHS = konst('TECHS');
  const TECH_KEYS = Array.isArray(TECHS) ? TECHS.map(t => t.k) : Object.keys(TECHS);
  const TECH_IDX = Object.fromEntries(TECH_KEYS.map((k, i) => [k, i]));
  const NT = TECH_KEYS.length;
  // Nations and abilities: a fixed list, the same on every engine version (an online Brain keeps
  // its net and dims when it serves a game of an older engine). The experimental nations came
  // with v111; anything else (a later engine's new nation) counts as civ:other / abil:other.
  const CIV_KEYS = FIXED_CIVS.map(c => c[0]);
  const ABILS = [];
  for (const [k, abs] of FIXED_CIVS) for (const a of abs) ABILS.push(k + ':' + a);
  const armyCost = fn('armyCost'), incomeNowOpen = fn('incomeNowOpen'), growPrice = fn('growPrice');
  const KI_W = konst('KI_W'), KI_RESEARCH_TAG = konst('KI_RESEARCH_TAG');
  const WONDER_KEYS = konst('WONDERS').map(w => w.k);
  const WONDER_IDX = Object.fromEntries(WONDER_KEYS.map((k, i) => [k, i]));
  const NW = WONDER_KEYS.length;
  const EVENT_KEYS = konst('EVENT_ROWS').flat().map(e => e.k);
  const NE = EVENT_KEYS.length;

  // ---------------------------------------------------------------- grid
  // [name, planes, integer scale (a plane stores value / scale, the model keeps uint8)]
  const GRID_LAYOUT = [
    ['terrain', 8, 1],                // one-hot
    ['yield', 3, 3],                  // sci, food, coins for the observer
    ['ctrl', NSEAT, 1],               // controlled by seat
    ['city', NSEAT, 5],               // city pop / 5
    ['cap', 1, 1],                    // capital
    ['army', NSEAT, 1],               // armies on the cell
    ['mp', 1, 4],                     // observer's army: movement left / 4
    ['road', 1, 2],                   // road level / 2
    ['bought', NSEAT, 1],             // colony bought by seat
    ['siege', 1, 2],                  // siege on a city: 1/2 when the next hit takes it (siegeLevel)
    ['barbCity', 1, 5],               // barbarian city pop / 5
    ['barbArmy', 1, 1],               // barbarian armies
    ['wonder', 1, 3],                 // wonders in the city / 3
    ['valid', 1, 1],                  // inside the map – must stay the last plane
  ];
  const CH = {}, GRID_NAMES = [], GRID_SCALE = [];
  for (const [k, n, sc] of GRID_LAYOUT) {
    CH[k] = GRID_NAMES.length;
    for (let j = 0; j < n; j++) { GRID_NAMES.push(n > 1 ? k + j : k); GRID_SCALE.push(sc); }
  }
  const GRID_C = GRID_NAMES.length;

  // empires in turn order relative to the observer; the barbarians get -1
  const slotOf = (S, me) => {
    const n = empireCount(S), m = new Array(S.players.length).fill(-1);
    for (let k = 0; k < n; k++) m[(me + k) % n] = Math.min(k, NSEAT - 1);
    return m;
  };

  function grid(S, me) {
    const GRID_H = S.map.rows.length, GRID_W = Math.max(...S.map.rows.map(r => r.length));
    const out = new Float32Array(GRID_C * GRID_H * GRID_W);
    out.h = GRID_H; out.w = GRID_W;
    const at = (ch, r, c) => (ch * GRID_H + r) * GRID_W + c;
    const slot = slotOf(S, me);
    const rows = S.map.rows;
    const pre = { y: {}, cap: fn('capitalOf')(S, me) };
    for (let r = 0; r < Math.min(rows.length, GRID_H); r++) {
      for (let c = 0; c < Math.min(rows[r].length, GRID_W); c++) {
        const t = rows[r][c];
        const ti = TERRAINS.indexOf(t);
        if (ti >= 0) out[at(CH.terrain + ti, r, c)] = 1;
        if (t === 'X') continue;
        out[at(CH.valid, r, c)] = 1;
        const y = E.tileYieldAt(S, me, r, c, pre);
        for (let k = 0; k < 3; k++) out[at(CH.yield + k, r, c)] = y[k] / 3;
        out[at(CH.road, r, c)] = roadLevel(S, r, c) / 2;
      }
    }
    const put = (ch, r, c, v) => { if (r >= 0 && r < GRID_H && c >= 0 && c < GRID_W) out[at(ch, r, c)] += v; };
    S.players.forEach((p, pi) => {
      if (p.dead || slot[pi] < 0) return;
      for (const k of E.controlledTiles(S, pi)) { const [r, c] = k.split(',').map(Number); put(CH.ctrl + slot[pi], r, c, 1); }
      for (const k of (S.bought[pi] || [])) { const [r, c] = k.split(',').map(Number); put(CH.bought + slot[pi], r, c, 1); }
    });
    for (const ct of S.cities) {
      put(slot[ct.owner] < 0 ? CH.barbCity : CH.city + slot[ct.owner], ct.r, ct.c, ct.pop / 5);
      if (ct.cap) put(CH.cap, ct.r, ct.c, 1);
    }
    for (const w of (S.wonders || [])) {
      const ct = S.cities.find(x => x.id === w.cityId);
      if (ct) put(CH.wonder, ct.r, ct.c, 1 / 3);
    }
    for (const a of S.armies) {
      put(slot[a.owner] < 0 ? CH.barbArmy : CH.army + slot[a.owner], a.r, a.c, 1);
      if (a.owner === me) put(CH.mp, a.r, a.c, (a.mp || 0) / 4);
    }
    for (const sk in S.sieges) {
      const [e, cid] = sk.split('|');
      const ct = S.cities.find(x => x.id === +cid);
      if (ct) put(CH.siege, ct.r, ct.c, siegeLevel(S, +e, ct));
    }
    return out;
  }

  // ---------------------------------------------------------------- global
  const SEAT_NAMES = ['present', 'dead', 'cur', 'turnPos', 'resSci', 'resFood', 'resCoins', 'incSci',
    'incFood', 'incCoins', 'power', 'pop', 'econProgress', 'cities', 'armies', 'techs', 'capitalsTaken',
    'freeArmies', 'backPicks', 'wonders', 'powerOf', 'claim',
    ...CIV_KEYS.map(k => 'civ:' + k), 'civ:other', ...ABILS.map(k => 'abil:' + k), 'abil:other',
    ...TECH_KEYS.map(k => 'tech:' + k), ...TECH_KEYS.map(k => 'avail:' + k),
    ...WONDER_KEYS.map(k => 'wonderOwn:' + k), 'wonderCost', 'cultureWin',
    // v101-v105 rules: free claims this round (Kolonialismus), copy ways still open this round,
    // free techs left in the game and whether one can be taken this round (Greece)
    'claimsLeft', 'copyOpen:internet', 'copyOpen:spionage', 'copyOpen:kundschafterei',
    'freeTechsLeft', 'freeTechNow',
    // v111/v112: next army's price (Vikings, Aztecs, Nationalismus/Demokratie), China's income
    // still open, cities can't be founded (Venice), growth free (Venice)
    'armyCost', 'incomeNowOpen', 'noFound', 'growFree'];
  const SEAT_F = SEAT_NAMES.length;
  const GAME_NAMES = ['round', 'players', 'duel', 'marathon', 'wonders', 'events', 'claims', 'worldPop',
    'evEasy', 'nukeBan', 'barbarians', ...EVENT_KEYS.map(k => 'event:' + k),
    ...EVENT_KEYS.map(k => 'eventNext:' + k), ...WONDER_KEYS.map(k => 'wonderPool:' + k),
    ...WONDER_KEYS.map(k => 'wonderBuilt:' + k)];
  const GAME_F = GAME_NAMES.length;
  const GLOB_N = GAME_F + NSEAT * SEAT_F;
  const GLOB_NAMES = GAME_NAMES.concat(...Array.from({ length: NSEAT }, (_, k) => SEAT_NAMES.map(x => 'seat' + k + ':' + x)));

  function seatVec(S, pi, me, out, o) {
    const p = S.players[pi];
    const n = empireCount(S);
    const inc = E.income(S, pi);
    const w = worldPop(S) || 1;
    const opt = E.victoryOption(S, p);
    let i = o;
    out[i++] = 1;                                     // present
    out[i++] = p.dead ? 1 : 0;
    out[i++] = S.cur === pi ? 1 : 0;
    out[i++] = ((pi - (S.startIdx || 0) + n) % n) / n; // position in the round
    out[i++] = p.res.sci / 20; out[i++] = p.res.food / 20; out[i++] = p.res.coins / 20;
    out[i++] = inc.sci / 20; out[i++] = inc.food / 20; out[i++] = inc.coins / 20;
    out[i++] = (p.power || 0) / 20;
    out[i++] = popOf(S, pi) / 20;
    out[i++] = popOf(S, pi) / (w * opt.frac);          // economic victory progress
    out[i++] = citiesOf(S, pi).length / 10;
    out[i++] = armiesOf(S, pi).length / 10;
    out[i++] = Object.keys(p.techs).length / 30;
    out[i++] = capitalsTaken(p);
    out[i++] = (p.freeArmies || 0) / 3;
    out[i++] = (p.backPicks || []).length / 3;
    out[i++] = (S.wonders || []).filter(x => x.owner === pi).length / 3;
    out[i++] = E.powerOf ? E.powerOf(S, pi) / 20 : 0;
    out[i++] = (S.claims || []).some(c => c.pi === pi) ? 1 : 0;
    const ci = CIV_KEYS.indexOf(p.civ); out[i + (ci >= 0 ? ci : CIV_KEYS.length)] = 1; i += CIV_KEYS.length + 1;
    // one ability, or the two drafted ones in the marathon
    for (const a of abilitiesOf(p)) { const ai = ABILS.indexOf(a); out[i + (ai >= 0 ? ai : ABILS.length)] = 1; }
    i += ABILS.length + 1;
    for (const k in p.techs) if (k in TECH_IDX) out[i + TECH_IDX[k]] = 1; i += NT;
    for (const k in p.avail) if (k in TECH_IDX && p.avail[k]) out[i + TECH_IDX[k]] = 1; i += NT;
    for (const x of (S.wonders || [])) if (x.owner === pi && x.k in WONDER_IDX) out[i + WONDER_IDX[x.k]] = 1;
    i += NW;
    out[i++] = S.wo ? wonderCost(S, pi) / 40 : 0;
    out[i++] = p.cultureWin != null ? 1 : 0;
    // engines before v101/v103/v105 don't have these: 0
    out[i++] = claimsLeft ? claimsLeft(S, pi) / 3 : 0;
    const open = copyWaysOpen ? copyWaysOpen(S, pi).map(w => w.k) : [];
    for (const k of ['internet', 'spionage', 'kundschafterei']) out[i++] = open.includes(k) ? 1 : 0;
    out[i++] = freeTechsLeft && isAbil(p, 'gratistech') ? freeTechsLeft(p) / 2 : 0;
    out[i++] = freeTechOptions ? (freeTechOptions(S, pi).length ? 1 : 0) : 0;
    out[i++] = armyCost ? armyCost(S, pi) / 20 : 0;
    out[i++] = incomeNowOpen && incomeNowOpen(p) ? 1 : 0;
    out[i++] = p.civ === 'venedig' ? 1 : 0;        // engine isVenice: foundSiteError refuses
    const c0 = citiesOf(S, pi)[0], gp = growPrice && c0 ? growPrice(S, pi, c0) : null;
    out[i++] = gp && !gp.food && !gp.coins ? 1 : 0;
  }

  // ---------------------------------------------------------------- victory progress
  /* How far every seat is along each victory path, 0..1 (DESIGN_SHAPING.md). Indexed by
     player index (turn order). Barbarians can't win: null; dead seats get dead: true. No
     simulation, so it is cheap. */
  const FIELDS = konst('FIELDS'), wondersOf = fn('wondersOf'), capitalsToWin = fn('capitalsToWin');
  const TECH_BY_K = Object.fromEntries((Array.isArray(TECHS) ? TECHS : Object.values(TECHS)).map(t => [t.k, t]));
  function progress(S) {
    const w = worldPop(S) || 1, toWin = capitalsToWin(S);
    return S.players.map((p, pi) => {
      if (p.kind === 'barbar') return null;
      if (p.dead || !citiesOf(S, pi).length) return { econ: 0, sci: 0, cult: 0, mil: 0, claim: 0, prog: 0, dead: true };
      // economic: share of the world population against the seat's threshold
      const econ = Math.min(1, popOf(S, pi) / w / E.victoryOption(S, p).frac);
      // science: the highest age reached in every field (0..3); one age-3 tech in each field
      // makes the Singularity researchable (0.9), researching it is a claim
      const top = FIELDS.map(() => -1);
      for (const k in p.techs) {
        const t = p.techs[k] && TECH_BY_K[k];
        if (t && t.age > top[t.f]) top[t.f] = t.age;
      }
      const sci = 0.9 * top.reduce((a, g) => a + (g + 1) / 4, 0) / FIELDS.length;
      // culture: the pyramid rule needs 3 wonders of level 1 and 2 of level 2 before a level 3
      let cult = 0;
      if (S.wo) {
        const c = { 1: 0, 2: 0, 3: 0 };
        for (const x of wondersOf(S, pi)) c[x.lvl]++;
        cult = c[3] > 0 ? 1 : 0.9 * (Math.min(c[1], 3) + Math.min(c[2], 2)) / 5;
      }
      // military: captured capitals (the marathon needs two), plus the best running siege of
      // an enemy capital – a capture takes two successful siege turns in a row (since v114 three
      // at a capital, siegeLevel)
      let siege = 0;
      for (const c of S.cities) {
        if (!c.cap || c.owner === pi || S.players[c.owner].kind === 'barbar') continue;
        siege = Math.max(siege, siegeLevel(S, pi, c));
      }
      const mil = Math.min(1, (capitalsTaken(p) + siege) / toWin);
      const claim = (S.claims || []).some(c => c.pi === pi) ? 1 : 0;
      return { econ, sci, cult, mil, claim, prog: Math.max(econ, sci, cult, mil, claim) };
    });
  }

  function glob(S, me) {
    const out = new Float32Array(GLOB_N);
    const n = empireCount(S);
    out[0] = S.round / 15;
    out[1] = n / 8;
    out[2] = S.duel ? 1 : 0;
    out[3] = S.marathon ? 1 : 0;
    out[4] = S.wo ? 1 : 0;
    out[5] = S.ev ? 1 : 0;
    out[6] = (S.claims || []).length ? 1 : 0;
    out[7] = worldPop(S) / 40;
    out[8] = S.ev && S.ev.mode === 'easy' ? 1 : 0;
    out[9] = S.nukeBan ? 1 : 0;
    out[10] = S.players.some(p => p.kind === 'barbar' && !p.dead) ? 1 : 0;
    let i = 11;
    // this round's event, and the next one when the observer may see it (the oracle). Never
    // rolled here: peekNextEvent would roll the dice.
    const ek = e => EVENT_KEYS.indexOf(e.k);
    if (S.event && S.event.round === S.round && S.event.k) out[i + ek(S.event)] = 1;
    i += NE;
    if (S.evNext && S.evNext.k && hasWonder(S, me, 'orakel')) out[i + ek(S.evNext)] = 1;
    i += NE;
    if (S.wo) for (const lvl of [1, 2, 3]) for (const k of ((S.wpool && S.wpool[lvl]) || [])) if (k in WONDER_IDX) out[i + WONDER_IDX[k]] = 1;
    i += NW;
    for (const x of (S.wonders || [])) if (x.k in WONDER_IDX) out[i + WONDER_IDX[x.k]] = 1;
    for (let k = 0; k < Math.min(n, NSEAT); k++) seatVec(S, (me + k) % n, me, out, GAME_F + k * SEAT_F);
    return out;
  }

  // ---------------------------------------------------------------- candidates
  const NUM_NAMES = ['powerN', 'strikeN', 'defendN', 'dv', 'spent', 'ratio', 'gain',
    'dResSci', 'dResFood', 'dResCoins', 'dIncSci', 'dIncFood', 'dIncCoins', 'dPop', 'dCities', 'dArmies',
    'dPower', 'dTechs', 'dEPop', 'dECities', 'dEArmies', 'win', 'lose', 'dvBase'];
  const CAND_NAMES = [...CAND_TYPES.map(k => 'type:' + k), ...TECH_KEYS.map(k => 'tech:' + k), ...NUM_NAMES,
    ...WONDER_KEYS.map(k => 'wonder:' + k)];
  const CAND_F = CAND_NAMES.length;
  const NUM_O = CAND_TYPES.length + NT, WONDER_O = NUM_O + NUM_NAMES.length;

  // since v105 a copy names its way (copyinternet / copyspionage / copykundschafterei): the free
  // one counts as copyf, the paid ones as copyp, the types up to v104
  const COPY_WAY_TYPE = { copyinternet: 'copyf', copyspionage: 'copyp', copykundschafterei: 'copyp' };
  const typeOf = tag => {
    const t = tag.split(':')[0];
    return t === 'road' ? 'road1' : COPY_WAY_TYPE[t] || t;
  };
  // target cell of a candidate, for gathering map features
  function targetOf(S, tag) {
    const parts = tag.split(':');
    const t = parts[0];
    if (t === 'found' || t === 'col') { const [r, c] = parts[1].split(',').map(Number); return [r, c]; }
    if (/^(grow|gfree|slave|strike|defend|road1|road2)$/.test(t)) {
      const ct = S.cities.find(x => x.id === +parts[1]);
      if (ct) return [ct.r, ct.c];
    }
    if (t === 'flank') {
      const a = S.armies.find(x => x.id === +parts[1]);
      if (a) return [a.r, a.c];
    }
    return [-1, -1];
  }

  function summary(S, pi) {
    const p = S.players[pi];
    let ePop = 0, eCities = 0, eArmies = 0;
    S.players.forEach((q, j) => {
      if (j === pi) return;
      ePop += popOf(S, j); eCities += citiesOf(S, j).length; eArmies += armiesOf(S, j).length;
    });
    const inc = E.income(S, pi);
    return {
      res: [p.res.sci, p.res.food, p.res.coins], inc: [inc.sci, inc.food, inc.coins],
      pop: popOf(S, pi), cities: citiesOf(S, pi).length, armies: armiesOf(S, pi).length,
      power: p.power || 0, techs: Object.keys(p.techs).length, ePop, eCities, eArmies,
    };
  }

  function candRow(out, row, tag, ev, base, b0) {
    const o = row * CAND_F;
    const ty = CAND_TYPES.indexOf(typeOf(tag));
    if (ty >= 0) out[o + ty] = 1;
    const parts = tag.split(':');
    if (parts[1] && parts[1] in TECH_IDX) out[o + CAND_TYPES.length + TECH_IDX[parts[1]]] = 1;
    if (parts[0] === 'wonder' && parts[1] in WONDER_IDX) out[o + WONDER_O + WONDER_IDX[parts[1]]] = 1;
    let i = o + NUM_O;
    const num = parts.slice(1).map(Number).filter(x => Number.isFinite(x));
    out[i++] = parts[0] === 'power' ? num[0] / 10 : 0;
    out[i++] = parts[0] === 'strike' ? (num[1] || 0) / 5 : 0;
    out[i++] = parts[0] === 'defend' ? (num[1] || 0) / 5 : 0;
    if (!ev) return;                                   // "end": no change
    out[i++] = ev.dv / 20;
    out[i++] = ev.spent / 20;
    out[i++] = ev.ratio;
    out[i++] = ev.dv > 0.05 ? 1 : 0;
    const a = ev.after;
    for (let k = 0; k < 3; k++) out[i++] = (a.res[k] - b0.res[k]) / 10;
    for (let k = 0; k < 3; k++) out[i++] = (a.inc[k] - b0.inc[k]) / 5;
    out[i++] = (a.pop - b0.pop) / 3;
    out[i++] = (a.cities - b0.cities);
    out[i++] = (a.armies - b0.armies);
    out[i++] = (a.power - b0.power) / 10;
    out[i++] = (a.techs - b0.techs);
    out[i++] = (a.ePop - b0.ePop) / 3;
    out[i++] = (a.eCities - b0.eCities);
    out[i++] = (a.eArmies - b0.eArmies);
    out[i++] = ev.win ? 1 : 0;
    out[i++] = ev.lose ? 1 : 0;
    out[i++] = (ev.v - base) / 50;
    // stored as float16 on disk: keep every value in its range
    for (let k = o; k < o + CAND_F; k++) out[k] = Math.max(-30000, Math.min(30000, out[k]));
  }

  /* Evaluate the candidate list `cands` (kiCandidates entries) for player pi.
     Returns { keep: indices into cands that ran without error, evs, base, teacher } where
     teacher is an index into keep, or keep.length for "end". */
  function evaluate(S, pi, t, cands) {
    const p = S.players[pi];
    const seedOf = () => Math.floor(E.kiRandom(p) * 2147483647);
    const base = E.kiScore(E.kiClone(S, seedOf()), pi, t.K);
    const b0 = summary(S, pi);
    const keep = [], evs = [];
    for (let j = 0; j < cands.length; j++) {
      const c = cands[j];
      const X = E.kiClone(S, seedOf());
      let err;
      try { err = c.run(X); } catch (e) { err = String(e && e.message || e); }
      if (err) { t.failed.add(c.tag); continue; }
      const v = E.kiScore(X, pi, t.K);
      const dv = v - base;
      const spent = E.kiSpent(p.res, X.players[pi].res,
        t.K.emergency || KI_RESEARCH_TAG.test(c.tag) ? 1 : KI_W.sciReserve);
      const winners = X.over ? (X.over.winners || [X.over.winner]) : [];
      keep.push(j);
      evs.push({ dv, v, spent, ratio: dv / (Math.max(0, spent) + 2), after: summary(X, pi),
        win: winners.includes(pi), lose: !!X.over && !winners.includes(pi), c });
    }
    // teacher: one planning step of kiPlan at level schwer
    const scored = evs.map((ev, k) => ({ ev, k, c: ev.c, dv: ev.dv, ratio: ev.ratio })).filter(x => x.dv > 0.05);
    let teacher = keep.length;
    if (scored.length) {
      scored.sort((a, b) => b.ratio - a.ratio);
      let pick = scored[0];
      const top = scored.reduce((a, b) => b.dv > a.dv ? b : a);
      if (top !== pick && top.dv > pick.dv * 2.5 && top.ratio > pick.ratio * 0.45) pick = top;
      const methode = E.kiMethodeZuerst(S, pi, scored, pick);
      if (methode) pick = methode;
      teacher = pick.k;
    }
    return { keep, evs, base, b0, teacher };
  }

  function encodeCands(S, pi, tags, ev) {
    const n = tags.length + 1;
    const cand = new Float32Array(n * CAND_F);
    const pos = new Int32Array(n * 2);
    tags.forEach((tag, k) => {
      candRow(cand, k, tag, ev.evs[k], ev.base, ev.b0);
      const [r, c] = targetOf(S, tag);
      pos[2 * k] = r; pos[2 * k + 1] = c;
    });
    candRow(cand, tags.length, 'end', null, ev.base, ev.b0);
    pos[2 * tags.length] = -1; pos[2 * tags.length + 1] = -1;
    return { cand, pos };
  }

  return {
    grid, glob, evaluate, encodeCands, progress,
    dims: { GRID_C, GLOB_N, CAND_F, NSEAT, NT, CAND_TYPES, TECH_KEYS, GRID_SCALE,
      names: { grid: GRID_NAMES, glob: GLOB_NAMES, cand: CAND_NAMES } },
  };
}

module.exports = { makeFeatures, NSEAT, CAND_TYPES };
