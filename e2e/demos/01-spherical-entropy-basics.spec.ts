import { expect, test } from "@playwright/test";
import {
  demoOrbitCanvas,
  demoSetCheckbox,
  installDemoCursor,
  openLab,
  readEntropy,
  scrollToTop,
  setTraining,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  waitForTrainingSteps,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "Geometric Entropy turns the Erdős distinct-distance problem continuous. Fifty random points sit on a unit sphere, colored cyan where isolated and magenta where crowded.",
  start:
    "Press Start Training to maximize the Shannon entropy of pairwise Gaussian densities. Watch the crowded knots dissolve as entropy climbs toward the natural log of fifty.",
  converged:
    "As local densities equalize across the sphere, the density histogram on the right tightens and the points settle into an even, self-organized packing.",
  triangulation:
    "Enable Spherical Delaunay Triangulation and Solid Fill to reveal the geodesic polyhedral mesh formed by the optimized points.",
  orbit:
    "Drag directly on the canvas to orbit the three-dimensional mesh and inspect its near-uniform triangular facets from every angle.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "01-spherical-entropy-basics",
    title: "Episode 1 — Spherical Entropy & Self-Organization",
    narrationLines: Object.values(NARRATION),
  });
});

test.beforeEach(({}, testInfo) => {
  ep?.demo.startSection(testInfo.title);
});

test.afterEach(async ({ page }, testInfo) => {
  const video = page.video();
  if (video) {
    rawVideoPath = await video.path();
  }
  passed = testInfo.status === "passed";
  ep?.demo.endSection(passed ? "passed" : "failed", testInfo.duration);
});

test.afterAll(async () => {
  await ep?.stopAll(passed, rawVideoPath);
});

test("Episode 1: Spherical entropy maximization and geodesic triangulation", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 1",
    title: "Spherical Entropy & Self-Organization",
    subtitle:
      "Watching 50 random points self-organize on the unit sphere by maximizing pairwise-distance Shannon entropy.",
    commands: ["Sphere (N=50)", "Maximize H → ln N", "Delaunay Mesh"],
  });

  await openLab(page, appUrl);
  const initialEntropy = await readEntropy(page);
  expect(initialEntropy).toBeGreaterThan(3.0);

  await narrator.say(page, NARRATION.intro);
  await demo.capture(
    page,
    "01-initial-sphere",
    "Initial random distribution of 50 points on the unit sphere with uneven local density.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.start, async () => {
    await setTraining(page, true, paced, 300);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 40);
  });

  const trainedEntropy = await readEntropy(page);
  expect(trainedEntropy).toBeGreaterThan(initialEntropy);

  await narrator.say(page, NARRATION.converged);
  await setTraining(page, false, paced, 200);
  await scrollToTop(page);
  await demo.capture(
    page,
    "02-converged-sphere",
    `Optimized spherical packing after maximizing Shannon entropy (H = ${trainedEntropy.toFixed(4)} vs ceiling ln 50 ≈ 3.9120).`,
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.triangulation, async () => {
    await demoSetCheckbox(page, "#chk-triangulation", true, paced, 300);
    await demoSetCheckbox(page, "#chk-solid-fill", true, paced, 300);
    await scrollToTop(page);
  });
  await demo.capture(
    page,
    "03-delaunay-triangulation",
    "Spherical Delaunay triangulation and density-shaded solid fill exposing the geodesic mesh.",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.orbit, async () => {
    await demoOrbitCanvas(page, 0.35, 0.5, 0.52, 0.38, paced, 350);
    await demoOrbitCanvas(page, 0.52, 0.38, 0.25, 0.58, paced, 350);
  });
  await demo.capture(
    page,
    "04-orbited-mesh",
    "Interactive 3D orbit revealing uniform facet spacing across the optimized sphere.",
    { fullPage: false },
  );

  await showOutroSplash(page, narrator);
});
