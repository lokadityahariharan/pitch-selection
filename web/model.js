// Scores the exported pitch models in the browser.
// features() MUST mirror pipeline/model.py templates(); test/model.test.mjs checks parity.

export const GROUP = { FF: "F", SI: "F", FC: "F", SL: "B", ST: "B", CU: "B", KC: "B", CH: "O", FS: "O" };
export const ZONES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14];
const MIRROR = { 1: 3, 2: 2, 3: 1, 4: 6, 5: 5, 6: 4, 7: 9, 8: 8, 9: 7, 11: 12, 12: 11, 13: 14, 14: 13 };
const VERT = { 1: "hi", 2: "hi", 3: "hi", 4: "mid", 5: "mid", 6: "mid", 7: "lo", 8: "lo", 9: "lo",
  11: "chase_hi", 12: "chase_hi", 13: "chase_lo", 14: "chase_lo" };
const HORIZ = { 1: "in", 4: "in", 7: "in", 2: "mid", 5: "mid", 8: "mid", 3: "away", 6: "away", 9: "away",
  11: "chase_in", 13: "chase_in", 12: "chase_away", 14: "chase_away" };
const STUFF = ["velo", "ivb", "hb", "dv"];
export const REALISTIC = 0.05; // a zone must get ≥5% of this pitch (in this count) to be recommended

/** Batter-relative zone: 1/4/7/11/13 are always inside. */
export const batterZone = (zone, stand) => (stand === "R" ? zone : MIRROR[zone]);
export const vertOf = (zone, stand) => VERT[batterZone(zone, stand)];
export const horizOf = (zone, stand) => HORIZ[batterZone(zone, stand)];

/**
 * ctx: { pitcher, batter, stand, throws, pt, zone, balls, strikes, outs, bases, tto,
 *        prevPt, prevVert, prevCls, z: {velo, ivb, hb, dv} }
 * Returns [[name, value], ...].
 */
export function features(ctx) {
  const c = `${ctx.balls}-${ctx.strikes}`;
  const { pt, stand, throws } = ctx;
  const grp = GROUP[pt];
  const zone = String(ctx.zone);
  const bz = batterZone(ctx.zone, stand);
  const vert = VERT[bz], horiz = HORIZ[bz];
  const plat = stand === throws ? "same" : "opp";
  const same = ctx.prevPt === pt ? "1" : "0";
  const prevGrp = GROUP[ctx.prevPt] ?? (ctx.prevPt === "none" ? "none" : "UN");
  const f = [
    `c=${c}`,
    `pt=${pt}`,
    `pt=${pt}|c=${c}`,
    `pt=${pt}|pl=${plat}`,
    `z=${zone}|c=${c}|st=${stand}`,
    `pt=${pt}|z=${zone}|st=${stand}|th=${throws}`,
    `pt=${pt}|z=${zone}|c=${c}`,
    `o=${ctx.outs}|b=${ctx.bases}`,
    `tto=${ctx.tto}|g=${grp}`,
    `seq=${ctx.prevPt}>${pt}`,
    `seqv=${prevGrp}>${grp}|${ctx.prevVert}>${vert}`,
    `prev=${ctx.prevCls}|same=${same}|g=${grp}`,
  ].map((n) => [n, 1]);
  for (const s of STUFF) f.push([`${s}|pt=${pt}`, ctx.z[s]]);
  f.push([`ivb|pt=${pt}|v=${vert}`, ctx.z.ivb]);
  if (ctx.pitcher != null) {
    const P = `P=${ctx.pitcher}`;
    f.push([`${P}|pt=${pt}`, 1], [`${P}|pt=${pt}|v=${vert}`, 1], [`${P}|pt=${pt}|h=${horiz}`, 1]);
  }
  if (ctx.batter != null) {
    const B = `B=${ctx.batter}`;
    f.push([`${B}|g=${grp}`, 1], [`${B}|g=${grp}|bz=${bz}`, 1], [`${B}|c=${c}`, 1], [`${B}|th=${throws}`, 1]);
  }
  return f;
}

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Class probabilities for one model. `tables` are coefficient maps to look names up in. */
function score(model, tables, feats) {
  const z = model.b.slice();
  for (const [name, v] of feats) {
    if (!v) continue;
    for (const t of tables) {
      const w = t[name];
      if (w) { for (let k = 0; k < z.length; k++) z[k] += w[k] * v; break; }
    }
  }
  return softmax(z);
}

/**
 * Full prediction for one pitch.
 * core: model.json; pDoc / bDoc: pitcher / batter files (either may be null)
 * Returns { result[6], contact[4], p[9] (outcome probs), v[9] (run values), xrv }.
 */
export function predict(core, pDoc, bDoc, ctx) {
  const feats = features(ctx);
  const tables = (kind) => [core[kind].w, pDoc?.w?.[kind] ?? {}, bDoc?.w?.[kind] ?? {}];
  const result = score(core.result, tables("result"), feats);
  const contact = score(core.contact, tables("contact"), feats);
  const p = [...result.slice(0, 5), ...contact.map((q) => q * result[5])];
  const v = stateValues(core, ctx);
  const xrv = p.reduce((s, q, i) => s + q * v[i], 0);
  return { result, contact, p, v, xrv };
}

export const stateValues = (core, ctx) => core.values[`${ctx.balls}-${ctx.strikes}|${ctx.bases}|${ctx.outs}`];

/** Where this pitcher usually puts this pitch to this side, adjusted for the count. */
export function locationWeights(core, pitch, stand, balls, strikes) {
  const base = pitch.zones[stand];
  const shift = core.locShift[pitch.pt]?.[stand]?.[`${balls}-${strikes}`] ?? base.map(() => 1);
  const w = base.map((b, i) => b * shift[i]);
  const s = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / s);
}

/**
 * Score every pitch in the arsenal at every zone.
 * sit: { stand, balls, strikes, outs, bases, tto, prevPt, prevVert, prevCls }
 * Returns rows sorted best-first (lowest expected run value for the batting team):
 *   { pitch, zones: [{zone, xrv, p}], xrv (at usual locations), best (best zone the pitcher reaches),
 *     bestAny (best zone overall), p (blended outcome probs), usage }
 */
export function plan(core, pDoc, bDoc, sit, { withBatter = true } = {}) {
  const rows = pDoc.arsenal.map((pitch) => {
    const zones = ZONES.map((zone) => {
      const r = predict(core, pDoc, withBatter ? bDoc : null, {
        ...sit, pt: pitch.pt, zone, throws: pDoc.throws, z: pitch.z,
        pitcher: pDoc.id, batter: withBatter && bDoc ? bDoc.id : null,
      });
      return { zone, xrv: r.xrv, p: r.p };
    });
    const w = locationWeights(core, pitch, sit.stand, sit.balls, sit.strikes);
    const xrv = zones.reduce((s, z, i) => s + w[i] * z.xrv, 0);
    const p = zones[0].p.map((_, k) => zones.reduce((s, z, i) => s + w[i] * z.p[k], 0));
    // Best spot among zones this pitcher actually reaches (≥ REALISTIC of the time in this count);
    // bestAny is the best zone overall, which may be one they rarely hit.
    const bestAny = zones.reduce((a, b) => (b.xrv < a.xrv ? b : a));
    const reachable = zones.filter((_, i) => w[i] >= REALISTIC);
    const best = (reachable.length ? reachable : zones).reduce((a, b) => (b.xrv < a.xrv ? b : a));
    const ci = core.counts.indexOf(`${sit.balls}-${sit.strikes}`);
    const thrown = pitch.usage[sit.stand][ci];
    const total = pDoc.totals[sit.stand][ci];
    return { pitch, zones, weights: w, xrv, p, best, bestAny, usage: total ? thrown / total : 0, usageN: total };
  });
  return rows.sort((a, b) => a.xrv - b.xrv);
}
