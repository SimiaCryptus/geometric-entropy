#!/usr/bin/env node
// Headless CLI for the Geometric Entropy Lab.
// Usage: node tools/cli.mjs <run|sweep|discover|verify> [options]

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';

import { OptimizerAdam } from '../js/optimizer-adam.js';
import { OptimizerLbfgs } from '../js/optimizer-lbfgs.js';
import { OptimizerQQN } from '../js/optimizer-qqn.js';
import {
  loadConfigInput,
  loadRecipesFile,
  buildConfigEnvelope,
  buildShareUrl,
} from '../../../scripts/lib/experiment-cli-kit.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXP_DIR = path.resolve(__dirname, '..');

let tfReady = false;
async function ensureTf() {
  if (tfReady) return;
  const origWarn = console.warn;
  const origLog = console.log;
  console.warn = () => {};
  console.log = () => {};
  try {
    const tfPath = path.resolve(EXP_DIR, '..', 'mesh', 'js', 'tf.min.js');
    const src = fs.readFileSync(tfPath, 'utf8');
    const req = createRequire(import.meta.url);
    const fn = new Function('exports', 'module', 'require', 'define', src);
    const mod = { exports: {} };
    fn(mod.exports, mod, req, undefined);
    globalThis.tf = mod.exports;
    await globalThis.tf.setBackend('cpu');
    await globalThis.tf.ready();
  } finally {
    console.warn = origWarn;
    console.log = origLog;
  }
  tfReady = true;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function seededGaussianMatrix(n, seed = 42) {
  const rand = mulberry32(seed);
  const arr = new Float32Array(n * 3);
  for (let i = 0; i < arr.length; i += 2) {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    const mag = Math.sqrt(-2 * Math.log(u1));
    arr[i] = mag * Math.cos(2 * Math.PI * u2);
    if (i + 1 < arr.length) arr[i + 1] = mag * Math.sin(2 * Math.PI * u2);
  }
  return arr;
}

const PRESETS = {
  default: {
    geometry: 'sphere',
    innerRadius: 0.5,
    torusR: 0.8,
    torusr: 0.3,
    n: 50,
    optimizerType: 'adam',
    tau: 0.5,
    lr: 0.05,
    calcNeighbors: 0,
    targetMode: 'maximize',
    targetVal: 3.0,
    interaction: 0.0,
  },
  'geodesic-mesh': {
    geometry: 'sphere',
    innerRadius: 0.5,
    torusR: 0.8,
    torusr: 0.3,
    n: 120,
    optimizerType: 'adam',
    tau: 0.35,
    lr: 0.05,
    calcNeighbors: 0,
    targetMode: 'maximize',
    targetVal: 3.0,
    interaction: 0.0,
  },
  'torus-crystal': {
    geometry: 'torus',
    innerRadius: 0.5,
    torusR: 0.85,
    torusr: 0.32,
    n: 80,
    optimizerType: 'qqn',
    tau: 0.4,
    lr: 0.04,
    calcNeighbors: 0,
    targetMode: 'maximize',
    targetVal: 3.0,
    interaction: -0.05,
  },
  'spectral-clusters': {
    geometry: 'shell',
    innerRadius: 0.55,
    torusR: 0.8,
    torusr: 0.3,
    n: 60,
    optimizerType: 'adam',
    tau: 0.45,
    lr: 0.05,
    calcNeighbors: 0,
    targetMode: 'minimize',
    targetVal: 3.0,
    interaction: 0.0,
  },
};

function projectToGeometry(points, type, params) {
  const tf = globalThis.tf;
  const x = points.slice([0, 0], [-1, 1]);
  const y = points.slice([0, 1], [-1, 1]);
  const z = points.slice([0, 2], [-1, 1]);

  if (type === 'sphere') {
    const norms = tf.norm(points, 'euclidean', 1, true);
    return tf.div(points, tf.add(norms, 1e-8));
  }
  if (type === 'shell') {
    const norms = tf.norm(points, 'euclidean', 1, true);
    const clipped = tf.clipByValue(norms, params.innerRadius, 1.0);
    return tf.mul(points, tf.div(clipped, tf.add(norms, 1e-8)));
  }
  if (type === 'cube' || type === 'cube-shell') {
    const abs = tf.abs(points);
    const maxVal = tf.max(abs, 1, true);
    let scale = tf.div(1.0, tf.add(maxVal, 1e-8));
    if (type === 'cube-shell') {
      const targetMax = tf.clipByValue(maxVal, params.innerRadius, 1.0);
      scale = tf.div(targetMax, tf.add(maxVal, 1e-8));
    }
    return tf.mul(points, scale);
  }
  if (type === 'plane') {
    return tf.concat([tf.clipByValue(x, -1, 1), tf.clipByValue(y, -1, 1), tf.zerosLike(z)], 1);
  }
  if (type === 'cylinder') {
    const xz = tf.concat([x, z], 1);
    const norms = tf.norm(xz, 'euclidean', 1, true);
    const xzProj = tf.div(xz, tf.add(norms, 1e-8));
    return tf.concat([xzProj.slice([0, 0], [-1, 1]), tf.clipByValue(y, -1, 1), xzProj.slice([0, 1], [-1, 1])], 1);
  }
  if (type === 'torus' || type === 'torus-shell') {
    const R = params.torusR;
    const r = params.torusr;
    const xy = tf.concat([x, y], 1);
    const xyNorm = tf.norm(xy, 'euclidean', 1, true);
    const xyDir = tf.div(xy, tf.add(xyNorm, 1e-8));
    const center = tf.mul(xyDir, R);
    const diffX = tf.sub(x, center.slice([0, 0], [-1, 1]));
    const diffY = tf.sub(y, center.slice([0, 1], [-1, 1]));
    const diff = tf.concat([diffX, diffY, z], 1);
    const diffLen = tf.norm(diff, 'euclidean', 1, true);
    let targetDist = tf.scalar(r);
    if (type === 'torus-shell') {
      targetDist = tf.clipByValue(diffLen, r * params.innerRadius, r);
    }
    const diffProj = tf.mul(tf.div(diff, tf.add(diffLen, 1e-8)), targetDist);
    return tf.add(tf.concat([center.slice([0, 0], [-1, 1]), center.slice([0, 1], [-1, 1]), tf.zerosLike(z)], 1), diffProj);
  }
  if (type === 'cone' || type === 'cone-shell') {
    const yClamped = tf.clipByValue(y, -1, 1);
    const targetRadius = tf.mul(0.5, tf.sub(1.0, yClamped));
    const xz = tf.concat([x, z], 1);
    const currentRadius = tf.norm(xz, 'euclidean', 1, true);
    let scale = tf.div(targetRadius, tf.add(currentRadius, 1e-8));
    if (type === 'cone-shell') {
      const minR = tf.mul(targetRadius, params.innerRadius);
      scale = tf.div(tf.clipByValue(currentRadius, minR, targetRadius), tf.add(currentRadius, 1e-8));
    }
    return tf.concat([tf.mul(x, scale), yClamped, tf.mul(z, scale)], 1);
  }
  if (type === 'saddle') {
    const xc = tf.clipByValue(x, -0.8, 0.8);
    const yc = tf.clipByValue(y, -0.8, 0.8);
    return tf.concat([xc, yc, tf.sub(tf.square(xc), tf.square(yc))], 1);
  }
  return points;
}

function computeEntropy(points, temperature, kNearest = 0) {
  const tf = globalThis.tf;
  const r = tf.sum(tf.square(points), 1, true);
  const distSq = tf.add(
    tf.sub(r, tf.mul(2, tf.matMul(points, points, false, true))),
    tf.transpose(r),
  );
  let effectiveDistSq = distSq;
  let mask = null;
  if (kNearest > 0 && kNearest < points.shape[0]) {
    const negDist = tf.neg(distSq);
    const { values } = tf.topk(tf.stopGradient(negDist), kNearest + 1);
    const threshold = values.slice([0, kNearest], [-1, 1]);
    mask = tf.greaterEqual(negDist, threshold);
    effectiveDistSq = tf.where(mask, distSq, tf.scalar(1e9));
  }
  const kernel = tf.exp(tf.div(tf.neg(effectiveDistSq), temperature));
  const densities = tf.sum(kernel, 1);
  const probs = tf.div(densities, tf.sum(densities));
  const entropy = tf.neg(tf.sum(tf.mul(probs, tf.log(tf.add(probs, 1e-12)))));
  return { entropy, densities, distSq, mask };
}

function makeOptimizer(kind, lr) {
  if (kind === 'lbfgs') return new OptimizerLbfgs(lr);
  if (kind === 'qqn') return new OptimizerQQN(lr);
  return new OptimizerAdam(lr);
}

export async function runEntropyOpt(opts = {}) {
  await ensureTf();
  const tf = globalThis.tf;

  const base = PRESETS[opts.preset] || PRESETS.default;
  const cfg = {
    ...base,
    ...Object.fromEntries(Object.entries(opts).filter(([, v]) => v !== undefined)),
  };
  const steps = opts.steps ?? 120;
  const seed = opts.seed ?? 42;
  const n = cfg.n;

  const initArr = seededGaussianMatrix(n, seed);
  const initTensor = tf.tidy(() => projectToGeometry(tf.tensor2d(initArr, [n, 3]), cfg.geometry, cfg));
  const points = tf.variable(initTensor, true, 'X');
  initTensor.dispose();

  const opt = makeOptimizer(cfg.optimizerType, cfg.lr);

  const measure = () =>
    tf.tidy(() => {
      const proj = projectToGeometry(points, cfg.geometry, cfg);
      const { entropy, densities, distSq } = computeEntropy(proj, cfg.tau, cfg.calcNeighbors);
      const H = entropy.dataSync()[0];
      const rho = Array.from(densities.dataSync());
      const meanRho = rho.reduce((a, b) => a + b, 0) / rho.length;
      const stdRho = Math.sqrt(rho.reduce((a, b) => a + (b - meanRho) ** 2, 0) / rho.length);
      const dData = distSq.dataSync();
      let minPairDist = Infinity;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const d = Math.sqrt(Math.max(0, dData[i * n + j]));
          if (d < minPairDist) minPairDist = d;
        }
      }
      return { H, meanRho, stdRho, minPairDist };
    });

  const m0 = measure();

  for (let s = 0; s < steps; s++) {
    tf.tidy(() => {
      const lossFn = () => {
        const projected = projectToGeometry(points, cfg.geometry, cfg);
        const { entropy, distSq, mask } = computeEntropy(projected, cfg.tau, cfg.calcNeighbors);
        let loss;
        if (cfg.targetMode === 'maximize') loss = tf.neg(entropy);
        else if (cfg.targetMode === 'minimize') loss = entropy;
        else if (cfg.targetMode === 'neutral') loss = tf.scalar(0);
        else loss = tf.square(tf.sub(entropy, tf.scalar(cfg.targetVal)));

        const force = cfg.interaction || 0;
        if (Math.abs(force) > 1e-5) {
          let interactionMask = tf.sub(tf.onesLike(distSq), tf.eye(n));
          if (mask) interactionMask = tf.mul(interactionMask, tf.cast(mask, 'float32'));
          if (force < 0) {
            const potential = tf.div(1.0, tf.add(distSq, 0.001));
            loss = tf.add(loss, tf.mul(tf.mean(tf.mul(potential, interactionMask)), Math.abs(force)));
          } else {
            loss = tf.add(loss, tf.mul(tf.mean(tf.mul(distSq, interactionMask)), force));
          }
        }
        return loss;
      };
      const { value, grads } = opt.computeGradients(lossFn);
      opt.applyGradients(grads, lossFn);
      if (value) value.dispose();
      tf.dispose(grads);
      const snapped = projectToGeometry(points, cfg.geometry, cfg);
      points.assign(snapped);
    });
  }

  const mf = measure();
  points.dispose();

  const hMax = Math.log(n);
  return {
    preset: opts.preset || 'custom',
    geometry: cfg.geometry,
    n,
    optimizerType: cfg.optimizerType,
    targetMode: cfg.targetMode,
    tau: cfg.tau,
    lr: cfg.lr,
    interaction: cfg.interaction,
    steps,
    seed,
    hMax: Number(hMax.toFixed(4)),
    hInit: Number(m0.H.toFixed(4)),
    hFinal: Number(mf.H.toFixed(4)),
    hRatio: Number((mf.H / hMax).toFixed(5)),
    deltaH: Number((mf.H - m0.H).toFixed(4)),
    stdRhoInit: Number(m0.stdRho.toFixed(4)),
    stdRhoFinal: Number(mf.stdRho.toFixed(4)),
    minPairDistInit: Number(m0.minPairDist.toFixed(4)),
    minPairDistFinal: Number(mf.minPairDist.toFixed(4)),
  };
}

const USAGE = `Geometric Entropy Lab CLI

Usage:
  node tools/cli.mjs <subcommand> [options]

Subcommands:
  run        Run geometric entropy optimization on a 3D manifold
  sweep      Sweep a parameter (tau, optimizerType, geometry, interaction, targetMode)
  discover   Probe presets, clustering, target matching, and manifold curvature regimes
  verify     Check determinism, entropy maximization toward ln(N), minimization, and --recipes

Options:
  --preset <key>       default | geodesic-mesh | torus-crystal | spectral-clusters
  --config <path|url>  Config JSON file, envelope, or share URL
  --geometry <name>    sphere | shell | cube | plane | cylinder | torus | cone | saddle
  --n <int>            Number of points (default 50)
  --optimizer <name>   adam | lbfgs | qqn
  --tau <num>          Gaussian kernel bandwidth
  --lr <num>           Learning rate
  --mode <name>        maximize | minimize | target | neutral
  --targetVal <num>    Target entropy H* when mode=target
  --interaction <num>  Interaction force weight (<0 repel, >0 attract)
  --steps <int>        Optimization steps (default 120)
  --seed <int>         PRNG seed (default 42)
  --param <name>       Parameter to sweep
  --values <list>      Comma-separated sweep values
  --recipes <path>     Path to docs/education/recipes.json for verify
  --out <path>         Optional output file path
  --format <fmt>       json | csv (default json)
  --quiet              Suppress progress logs on stderr
  --help, -h           Show this help message
`;

function numOpt(v) {
  if (v === undefined) return undefined;
  const n = Number(v);
  if (!Number.isFinite(n)) throw new Error(`Expected finite number, got "${v}"`);
  return n;
}

function toCsv(rows) {
  if (!rows.length) return '';
  const keys = Object.keys(rows[0]).filter((k) => typeof rows[0][k] !== 'object');
  const lines = [keys.join(',')];
  for (const r of rows) {
    lines.push(keys.map((k) => JSON.stringify(r[k] ?? '')).join(','));
  }
  return lines.join('\n') + '\n';
}

function writeOutput(data, outPath, format) {
  const text =
    format === 'csv' && Array.isArray(data)
      ? toCsv(data)
      : JSON.stringify(data, null, 2) + '\n';
  if (outPath) {
    const resolved = path.resolve(outPath);
    fs.mkdirSync(path.dirname(resolved), { recursive: true });
    fs.writeFileSync(resolved, text, 'utf8');
  } else {
    process.stdout.write(text);
  }
}

async function cmdDiscover(steps) {
  const probes = [
    { id: 'uniform-sphere-adam', preset: 'default', steps },
    { id: 'geodesic-mesh-120', preset: 'geodesic-mesh', steps },
    { id: 'torus-crystal-qqn', preset: 'torus-crystal', steps },
    { id: 'spectral-clusters-shell', preset: 'spectral-clusters', steps },
    { id: 'target-entropy-lock', preset: 'default', targetMode: 'target', targetVal: 3.6, steps },
    { id: 'saddle-lbfgs-fingerprint', preset: 'default', geometry: 'saddle', n: 50, optimizerType: 'lbfgs', lr: 0.03, steps },
  ];

  const results = [];
  for (const p of probes) {
    const res = await runEntropyOpt(p);
    const url = buildShareUrl({
      baseHref: '../../index.html',
      preset: p.preset,
      autoplay: true,
      params: {
        ...(p.geometry ? { geo: p.geometry } : {}),
        ...(p.optimizerType ? { opt: p.optimizerType } : {}),
        ...(p.targetMode ? { mode: p.targetMode } : {}),
        ...(p.targetVal ? { tval: p.targetVal } : {}),
      },
    });
    const envelope = buildConfigEnvelope({
      experiment: 'geometric-entropy',
      name: p.id,
      preset: p.preset,
      params: p,
    });
    results.push({ id: p.id, ...res, url, envelope });
  }
  return { experiment: 'geometric-entropy', probed: results.length, results };
}

async function cmdVerify(recipesPath, quiet) {
  const checks = [];
  const check = (name, ok, detail = '') => {
    checks.push({ name, ok, detail });
    if (!quiet) {
      process.stderr.write(`[verify] ${ok ? 'PASS' : 'FAIL'} ${name}${detail ? ` (${detail})` : ''}\n`);
    }
  };

  // 1. Determinism check
  const a = await runEntropyOpt({ preset: 'default', steps: 20, seed: 42 });
  const b = await runEntropyOpt({ preset: 'default', steps: 20, seed: 42 });
  check('determinism: identical runs match', JSON.stringify(a) === JSON.stringify(b));

  // 2. Maximize entropy approaches ln(N) ceiling
  const maxRun = await runEntropyOpt({ preset: 'default', steps: 100, seed: 42 });
  check(
    'maximize entropy approaches ln(50) ceiling',
    maxRun.hFinal > maxRun.hInit && maxRun.hRatio > 0.998 && maxRun.stdRhoFinal < maxRun.stdRhoInit,
    `H: ${maxRun.hInit}->${maxRun.hFinal} / ${maxRun.hMax} (ratio=${maxRun.hRatio})`,
  );

  // 3. Minimize entropy drops H and sharpens density contrast
  const minRun = await runEntropyOpt({ preset: 'spectral-clusters', steps: 100, seed: 42 });
  check(
    'minimize entropy creates density contrast',
    minRun.hFinal < minRun.hInit - 0.1 && minRun.stdRhoFinal > minRun.stdRhoInit,
    `H: ${minRun.hInit}->${minRun.hFinal}, stdRho: ${minRun.stdRhoInit}->${minRun.stdRhoFinal}`,
  );

  // 4. Target entropy locks onto H* = 3.60
  const tgtRun = await runEntropyOpt({ preset: 'default', targetMode: 'target', targetVal: 3.6, steps: 120, seed: 42 });
  check(
    'target mode locks onto H* = 3.60',
    Math.abs(tgtRun.hFinal - 3.6) < 0.05,
    `H_final=${tgtRun.hFinal} (target=3.60)`,
  );

  // 5. Optional recipes verification
  const recipeResults = [];
  if (recipesPath) {
    const catalog = loadRecipesFile(recipesPath);
    for (const r of catalog.recipes) {
      const p = r.envelope?.params || {};
      const res = await runEntropyOpt({
        preset: r.preset || 'default',
        geometry: p.geometry,
        innerRadius: p.innerRadius,
        torusR: p.torusR,
        torusr: p.torusr,
        n: p.n,
        optimizerType: p.optimizerType,
        tau: p.tau,
        lr: p.lr,
        targetMode: p.targetMode,
        targetVal: p.targetVal,
        interaction: p.interaction,
        steps: 30,
        seed: 42,
      });
      const ok = Number.isFinite(res.hFinal) && res.hFinal > 0 && res.hFinal <= res.hMax + 1e-3;
      recipeResults.push({ id: r.id, ok, hFinal: res.hFinal, hMax: res.hMax });
      check(`recipe ${r.id}`, ok, `H=${res.hFinal}/${res.hMax}`);
    }
  }

  const failed = checks.filter((c) => !c.ok);
  if (failed.length) {
    throw new Error(`${failed.length} verification check(s) failed`);
  }
  return { ok: true, checks, recipes: recipeResults };
}

async function main() {
  const { values, positionals } = parseArgs({
    args: process.argv.slice(2),
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      preset: { type: 'string' },
      config: { type: 'string' },
      geometry: { type: 'string' },
      n: { type: 'string' },
      optimizer: { type: 'string' },
      tau: { type: 'string' },
      lr: { type: 'string' },
      mode: { type: 'string' },
      targetVal: { type: 'string' },
      interaction: { type: 'string' },
      steps: { type: 'string' },
      seed: { type: 'string' },
      param: { type: 'string' },
      values: { type: 'string' },
      recipes: { type: 'string' },
      out: { type: 'string' },
      format: { type: 'string' },
      quiet: { type: 'boolean' },
    },
  });

  const subcmd = positionals[0];
  if (values.help || !subcmd) {
    process.stdout.write(USAGE);
    process.exit(subcmd ? 0 : 1);
  }

  const format = values.format || 'json';
  const steps = values.steps ? Number(values.steps) : 120;
  const seed = values.seed ? Number(values.seed) : 42;
  const loaded = values.config ? loadConfigInput(values.config) : {};
  const p = loaded.params || {};
  const opts = {
    preset: values.preset || loaded.preset || 'default',
    geometry: values.geometry ?? p.geometry ?? p.geo,
    n: numOpt(values.n) ?? p.n,
    optimizerType: values.optimizer ?? p.optimizerType ?? p.opt,
    tau: numOpt(values.tau) ?? p.tau,
    lr: numOpt(values.lr) ?? p.lr,
    targetMode: values.mode ?? p.targetMode ?? p.mode,
    targetVal: numOpt(values.targetVal) ?? p.targetVal ?? p.tval,
    interaction: numOpt(values.interaction) ?? p.interaction ?? p.force,
    steps,
    seed,
  };

  if (subcmd === 'run') {
    writeOutput(await runEntropyOpt(opts), values.out, format);
    return;
  }

  if (subcmd === 'sweep') {
    const param = values.param || 'tau';
    const vals = (values.values || '0.15,0.35,0.5,1.0,2.0')
      .split(',')
      .map((s) => (Number.isFinite(Number(s.trim())) ? Number(s.trim()) : s.trim()));
    const rows = [];
    for (const v of vals) {
      rows.push(await runEntropyOpt({ ...opts, [param]: v }));
    }
    writeOutput(rows, values.out, format);
    return;
  }

  if (subcmd === 'discover') {
    writeOutput(await cmdDiscover(steps), values.out, format);
    return;
  }

  if (subcmd === 'verify') {
    const report = await cmdVerify(values.recipes, !!values.quiet);
    if (values.out) writeOutput(report, values.out, 'json');
    return;
  }

  throw new Error(`Unknown subcommand "${subcmd}"`);
}

main().catch((err) => {
  process.stderr.write(`Error: ${err?.message ?? String(err)}\n`);
  process.exit(1);
});
