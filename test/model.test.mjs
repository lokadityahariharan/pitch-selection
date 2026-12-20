// Parity check: the browser scorer must reproduce Python's predictions.
//   node test/model.test.mjs
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { plan, predict } from "../web/model.js";

const root = new URL("..", import.meta.url).pathname;
const read = (p) => JSON.parse(readFileSync(root + p, "utf8"));
const maybe = (p) => (existsSync(root + p) ? read(p) : null);

const core = read("web/data/model.json");
const vectors = read("test/vectors.json");

let worstP = 0, worstX = 0, withPlayers = 0;
for (const { ctx, result, contact, xrv } of vectors) {
  const pDoc = maybe(`web/data/p/${ctx.pitcher}.json`);
  const bDoc = maybe(`web/data/b/${ctx.batter}.json`);
  if (pDoc?.modeled || bDoc?.modeled) withPlayers++;
  const r = predict(core, pDoc, bDoc, ctx);
  result.forEach((v, i) => (worstP = Math.max(worstP, Math.abs(v - r.result[i]))));
  contact.forEach((v, i) => (worstP = Math.max(worstP, Math.abs(v - r.contact[i]))));
  worstX = Math.max(worstX, Math.abs(xrv - r.xrv));
}
console.log(`${vectors.length} vectors (${withPlayers} with player terms): max |Δp| ${worstP.toExponential(2)}, max |ΔxRV| ${worstX.toExponential(2)}`);
assert.ok(worstP < 2e-3, "probabilities diverge from Python");
assert.ok(worstX < 1e-3, "xRV diverges from Python");
assert.ok(withPlayers > vectors.length / 2, "too few vectors exercise player coefficients");

// Plan invariants on a real matchup.
const players = read("web/data/players.json");
const pDoc = read(`web/data/p/${players.pitchers[0][0]}.json`);
const bDoc = read(`web/data/b/${players.batters[0][0]}.json`);
const sit = { stand: bDoc.bats === "S" ? (pDoc.throws === "R" ? "L" : "R") : bDoc.bats, balls: 1, strikes: 1,
  outs: 0, bases: "000", tto: 1, prevPt: "none", prevVert: "none", prevCls: "none" };
const rows = plan(core, pDoc, bDoc, sit);
assert.equal(rows.length, pDoc.arsenal.length);
for (const r of rows) {
  assert.ok(Math.abs(r.weights.reduce((a, b) => a + b, 0) - 1) < 1e-9, "location weights sum to 1");
  assert.ok(Math.abs(r.p.reduce((a, b) => a + b, 0) - 1) < 1e-9, "outcome probabilities sum to 1");
  assert.ok(r.bestAny.xrv <= r.xrv + 1e-12, "best zone is at least as good as the usual mix");
  assert.ok(r.bestAny.xrv <= r.best.xrv + 1e-12, "overall best is at least as good as the reachable best");
  assert.ok(r.weights[r.zones.indexOf(r.best)] >= 0.05 || r.weights.every((w) => w < 0.05), "recommended zone is one the pitcher reaches");
}
for (let i = 1; i < rows.length; i++) assert.ok(rows[i - 1].xrv <= rows[i].xrv, "sorted best-first");
console.log("ok");
