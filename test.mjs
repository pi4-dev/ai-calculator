import { readFileSync } from "node:fs";
import { strict as assert } from "node:assert";
import { runInNewContext } from "node:vm";
import test from "node:test";
const html = readFileSync(new URL("./index.html", import.meta.url), "utf8");
const script = html.split("<script>")[1].split("</script>")[0];
new Function(script); // Parse all browser JS as well.
const estimate = runInNewContext(script.split("// UI")[0] + "\nestimate");
const base = {
  arch: "dense",
  params: 70,
  active: 37,
  tokens: 1000,
  epochs: 1,
  count: 80,
  nv: 8,
  mem: 288,
  peak: 2250,
  mfu: 45,
  scale: 95,
  mode: "plan",
  bytes: 18,
  copies: 1,
  reserve: 30,
  uptime: 100,
  interval: 0,
  io: 100,
  ckpt: 14,
  price: 0,
};
const calc = (changes) => estimate({ ...base, ...changes });
const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-8 * Math.max(1, Math.abs(y)), x + " != " + y);
test("B300 reference scenario", () => {
  const r = calc({});
  assert.equal(r.domains, 10);
  assert.equal(r.total, 23040);
  assert.equal(r.used, 1260);
  close(r.flops, 4.2e23);
  assert.equal((r.hours / 24).toFixed(2), "71.16");
});
test("6ND at 1 PFLOP/s per GPU", () =>
  close(calc({ peak: 2000, mfu: 50, scale: 100 }).hours, 4.2e23 / 8e16 / 3600));
test("doubling domains and partial placement", () => {
  close(calc({ count: 16 }).tps, calc({ count: 8 }).tps * 1.9);
  assert.equal(calc({ count: 9 }).domains, 2);
  close(calc({ nv: 80 }).eff, 45);
});
test("MoE sizes HBM by total parameters and compute by active parameters", () => {
  const r = calc({ arch: "moe", params: 671 });
  close(r.hours, calc({ params: 37 }).hours);
  assert.equal(r.used, 12078);
});
test("reserve and out of memory", () => {
  assert.equal(calc({ params: 896 }).fit, 0);
  assert.equal(calc({ params: 900 }).fit, 1);
  assert.equal(calc({ params: 1300 }).fit, 2);
  assert.equal(calc({ copies: 2 }).used, 2520);
});
test("measured throughput, checkpoints, uptime and reservation cost", () => {
  const r = calc({ mode: "bench", rate: 1e6, tokens: 7.2, interval: 1, uptime: 50, price: 2 });
  assert.equal(r.compute, 2);
  assert.equal(r.saves, 1);
  close(r.write, 9.8 / 3600);
  close(r.hours, (2 + 9.8 / 3600) * 2);
  close(r.cost, r.hours * 160);
});
test("epochs scale compute but not HBM", () => {
  close(calc({ epochs: 2 }).hours, 2 * calc({}).hours);
  assert.equal(calc({ epochs: 2 }).used, 1260);
});

test("English elapsed time uses singular and plural units and rounds once", () => {
  const breakdown = runInNewContext(script.split("// UI")[0] + "\nbreakdown");
  const display = (hours) => breakdown(hours).replaceAll("\u00a0", " ");
  assert.equal(display(24), "1 day");
  assert.equal(display(366 * 24 + 1.5), "1 year 1 day 1 h 30 min");
  assert.equal(display(732 * 24), "2 years 2 days");
  assert.equal(display(59.9 / 3600), "1 min");
  assert.equal(display(0), "0 s");
});

const { layoutError, remoteShare } = runInNewContext(
  script.split("// UI")[0] + "\n({layoutError, remoteShare})",
);
const network = {
  mode: "network",
  profile: "Spectrum-X · 2 × 400G",
  tp: 8,
  pp: 1,
  cp: 1,
  ep: 1,
  seq: 8192,
  hiddenSize: 8192,
  batch: 80,
  micro: 1,
  layers: 80,
  topk: 2,
  moeLayers: 100,
  expertShare: 90,
  kv: 12.5,
  bucket: 256,
  zero: "1",
  speed: 400,
  planes: "2",
  live: 2,
  nic: 1,
  util: 85,
  contention: 0,
  overlap: 65,
  target: 10,
  tiers: "1",
  rail: "yes",
  railCross: 15,
  cross: 80,
  ratio: 1,
  latency: 3,
};
const advanced = (changes) => calc({ ...network, ...changes });
test("80 B300s: DP10 synchronizes BF16 tensors across 10 domains", () => {
  const r = advanced({});
  assert.equal(r.net.dp, 10);
  assert.equal(r.net.accum, 8);
  assert.equal(r.net.nominal, 800);
  close(r.net.effective, 680);
  close(r.net.volume, 31.5e9);
  close(r.used, 5040);
  assert.equal((r.hours / 24).toFixed(2), "62.33");
  assert.equal((advanced({ live: 1 }).hours / 24).toFixed(2), "64.62");
  close(advanced({ scale: 50 }).hours, r.hours);
  close(advanced({ speed: 800, planes: "1", live: 1 }).hours, r.hours);
});
test("local communication is included in domain MFU only", () => {
  const r = advanced({ count: 8 });
  assert.equal(r.net.volume, 0);
  assert.equal(r.net.exposed, 0);
  close(r.eff, 45);
  assert.equal(r.net.required, 0);
});
test("cross-leaf oversubscription, contention and overlap", () => {
  close(advanced({ tiers: "2", railCross: 50, ratio: 3, contention: 25 }).net.effective, 255);
  close(advanced({ ratio: 3 }).net.effective, 680);
  close(advanced({ overlap: 100 }).net.exposed, 0);
  const n = advanced({ overlap: 0 }).net;
  close(n.comm, n.exposed);
  assert.equal(advanced({ latency: 1e6, target: 1 }).net.required, null);
});
test("required bandwidth meets overhead target on both overlap branches", () => {
  for (const overlap of [0, 65, 100])
    for (const target of [5, 55]) {
      const n = advanced({ overlap, target }).net;
      close(advanced({ overlap, target, speed: n.required / 2 }).net.overhead, target);
    }
});
test("ZeRO replication factors and per-microbatch resharding", () => {
  for (const [zero, m] of [
    ["0", 10],
    ["1", 4],
    ["2", 2],
    ["3", 1],
  ])
    close(advanced({ zero }).net.multiplier, m);
  close(advanced({ zero: "3" }).net.volume, 378e9);
});
test("MoE with CP and EP, PP bubbles and cross-domain TP", () => {
  const n = advanced({ arch: "moe", cp: 2, ep: 5 }).net;
  assert.ok(n.rows.find((x) => x.name.startsWith("EP")).bytes > 0);
  assert.ok(n.rows.find((x) => x.name.startsWith("CP")).bytes > 0);
  assert.ok(advanced({ pp: 2 }).net.bubble > 0);
  assert.ok(advanced({ tp: 16 }).net.rows[0].bytes > 0);
});
test("invalid layout combinations produce actionable errors", () => {
  for (const change of [
    { tp: 3 },
    { arch: "moe", ep: 3 },
    { seq: 8191, cp: 2 },
    { live: 3 },
    { batch: 81 },
    { pp: 2, layers: 1 },
  ])
    assert.ok(layoutError({ ...base, ...network, ...change }));
  assert.equal(layoutError({ ...base, ...network }), "");
});
test("packed ranks match explicit enumeration even in partial domains", () => {
  for (const n of [2, 3, 4, 8])
    for (const stride of [1, 2, 3, 5])
      for (const nv of [1, 2, 3, 4, 8, 9, 16, 72]) {
        const count = n * stride * 3;
        for (const pattern of ["line", "ring", "pairs"]) {
          let total = 0,
            outside = 0;
          for (let a = 0; a < count; a++) {
            const pos = Math.floor(a / stride) % n;
            for (let j = 0; j < n; j++) {
              if (
                j === pos ||
                (pattern === "line" && j !== pos + 1) ||
                (pattern === "ring" && j !== (pos + 1) % n)
              )
                continue;
              total++;
              if (Math.floor(a / nv) !== Math.floor((a + (j - pos) * stride) / nv)) outside++;
            }
          }
          close(remoteShare({ count, nv }, n, stride, pattern), outside / total);
        }
      }
});

const { models, modelFields } = runInNewContext(script.split("// UI")[0] + "\n({models,modelFields})");
test("all reference models have consistent dimensions and fit the default parallel layout", () => {
  assert.equal(Object.keys(models).length, 11);
  for (const id of Object.keys(models)) {
    const m = modelFields(id);
    assert.ok(
      m.active > 0 && m.active <= m.params && m.layers > 0 && m.hiddenSize > 0 && m.kv > 0 && m.kv <= 100,
    );
    if (m.arch === "moe")
      assert.ok(
        m.expertShare > 0 && m.expertShare <= 100 && m.moeLayers <= 100 && m.topk <= models[id].experts,
      );
    assert.equal(layoutError({ ...base, ...network, ...m }), "");
    const result = advanced(m);
    assert.ok(Number.isFinite(result.hours) && result.hours > 0);
  }
  close(advanced(modelFields("llama70")).hours, advanced({}).hours);
  assert.equal(advanced(modelFields("llama405")).fit, 2);
  assert.equal(advanced({ ...modelFields("llama405"), zero: "3" }).fit, 0);
});
test("MoE presets distinguish active compute from total state and validate expert placement", () => {
  const m = modelFields("qwen235");
  const result = advanced(m);
  close(result.flops, 6 * 22e9 * 1e12);
  close(result.used, 235 * 18 * 4);
  assert.match(layoutError({ ...base, ...network, ...m, ep: 5 }), /128 routed experts/);
  assert.equal(layoutError({ ...base, ...network, ...m, ep: 2 }), "");
  close(modelFields("deepseek").moeLayers, 95.08197);
  assert.equal(modelFields("mix7").topk, 2);
});

test("Bielik 11B v2.3 uses dense compute and grouped-query attention", () => {
  const m = modelFields("bielik11");
  assert.equal(m.arch, "dense");
  assert.equal(m.active, 11.17);
  assert.equal(m.params, m.active);
  assert.equal(m.layers, 50);
  assert.equal(m.hiddenSize, 4096);
  assert.equal(m.kv, 25);
  close(advanced(m).flops, 6 * 11.17e9 * 1e12);
});

test("expert gradient sync sends only the local 1/EP expert shard", () => {
  const m = { ...modelFields("qwen235"), count: 160, tp: 4, batch: 160 };
  const experts = (ep) => advanced({ ...m, ep }).net.rows.find((x) => x.name.includes("Experts"));
  const p = { ...base, ...network, ...m, ep: 4 };
  const n = (160 / 4) / 4;
  const expected = ((2e9 * p.params * (p.expertShare / 100)) / (4 * 4)) * 2 * (n - 1) / n;
  const row = experts(4);
  close(row.bytes / row.fraction, expected);
  assert.ok(experts(8).bytes < experts(4).bytes && experts(4).bytes < experts(2).bytes);
  assert.ok(advanced({ ...m, ep: 2 }).net.volume < advanced({ ...m, ep: 1 }).net.volume);
});

const { reliabilityProfiles, optimalInterval } = runInNewContext(
  script.split("// UI")[0] + "\n({reliabilityProfiles, optimalInterval})",
);
const failing = (name, changes = {}) => {
  const [mtbf, restart, blocking] = reliabilityProfiles[name] ?? [0, 0, 100];
  return calc({ mtbf, restart, blocking, ckptPolicy: "optimal", interval: 0, ...changes });
};
test("failure-free profile reproduces legacy results", () => {
  for (const changes of [{}, { interval: 24, uptime: 90 }, { ...network }]) {
    const legacy = calc(changes);
    const r = calc({ ...changes, mtbf: 0, restart: 30, blocking: 100, ckptPolicy: "fixed" });
    close(r.hours, legacy.hours);
    assert.equal(r.failures, 0);
  }
});
test("Meta profile reproduces one interruption every ~3.1 hours on 16,384 GPUs", () => {
  const r = failing("Meta Llama 3 405B · H100 (2024)", { count: 16384 });
  close(1 / r.lambda, 50677 / 16384);
  assert.ok(r.goodput > 0 && r.goodput < 100);
  close(r.compute + r.write + r.restarts + r.rework, r.hours);
});
test("goodput falls with GPU count and rises with MTBF", () => {
  const g = (count, mtbf) => failing("Custom", { count, mtbf, restart: 15 }).goodput;
  assert.ok(g(512, 50000) > g(4096, 50000) && g(4096, 50000) > g(32768, 50000));
  assert.ok(g(4096, 100000) > g(4096, 50000));
});
test("Young/Daly interval minimizes expected wall time", () => {
  const p = { mtbf: 50000, restart: 15, blocking: 100, count: 4096, uptime: 100 };
  const opt = failing("Custom", p);
  assert.ok(opt.interval > 0);
  for (const k of [0.5, 0.8, 1.25, 2]) {
    const r = calc({ ...p, ckptPolicy: "fixed", interval: opt.interval * k });
    assert.ok(r.hours >= opt.hours * (1 - 1e-4), k + ": " + r.hours + " < " + opt.hours);
  }
});
test("asynchronous saves are limited by full write time and fixed small rates approach legacy", () => {
  const full = (70 * 14) / 100 / 3600;
  close(optimalInterval(1e-3, 0, full), full);
  const r = calc({ mtbf: 1e12, restart: 15, blocking: 100, ckptPolicy: "fixed", interval: 24 });
  assert.ok(Math.abs(r.hours / calc({ interval: 24 }).hours - 1) < 1e-6);
});
test("runs without checkpoints diverge when failures are frequent", () => {
  const r = calc({ mtbf: 5000, restart: 10, blocking: 100, ckptPolicy: "fixed", interval: 0, count: 16384 });
  assert.equal(r.hours, Infinity);
  assert.ok(Number.isFinite(calc({ mtbf: 5000, restart: 10, ckptPolicy: "optimal", count: 16384 }).hours));
});
