import { expect, test } from "@playwright/test";
import {
  demoOrbitCanvas,
  demoSelect,
  demoSweepSlider,
  installDemoCursor,
  openLab,
  scrollToTop,
  setNumberInput,
  setTraining,
  setupEpisode,
  showIntroSplash,
  showOutroSplash,
  waitForTrainingSteps,
  type EpisodeContext,
} from "../fixtures/demoHarness";

const NARRATION = {
  intro:
    "Because geometric entropy uses Euclidean pairwise distances, the same objective works on any manifold—spheres, tori, saddles, cubes, and thick shells.",
  torus:
    "Switch Geometry to Torus Surface. Dedicated major and minor radius sliders appear, letting us reshape the donut before starting optimization.",
  torusTrain:
    "Start training on the torus. Points glide around both the major ring and the minor tube until they tile the surface smoothly.",
  saddle:
    "Next, select the Hyperbolic Saddle. Even on this negatively curved Pringles-shaped surface, entropy maximization spreads points evenly from core to boundary.",
  cubeAndShell:
    "Finally, switch to a Spherical Shell and tune its inner radius. Points now organize across a three-dimensional volume between two concentric spheres.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "02-manifolds-and-geometries",
    title: "Episode 2 — Exploring Curved Manifolds",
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

test("Episode 2: Optimizing geometric entropy across curved manifolds", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 2",
    title: "Exploring Curved Manifolds",
    subtitle:
      "Self-organizing point packings across tori, hyperbolic saddles, and 3D spherical shells.",
    commands: ["Torus", "Hyperbolic Saddle", "Spherical Shell"],
  });

  await openLab(page, appUrl);
  await setNumberInput(page, "#val-n", "64", paced, 150);

  await narrator.say(page, NARRATION.intro);

  await narrator.speakDuring(page, NARRATION.torus, async () => {
    await demoSelect(page, page.locator("#geo-select"), "torus", paced, 350);
    await expect(page.locator("#torus-controls")).toBeVisible();
    await demoSweepSlider(page, "#param-torus-R", 1.0, paced, {
      durationMs: 500,
      pauseAfterMs: 200,
    });
    await demoSweepSlider(page, "#param-torus-r", 0.35, paced, {
      durationMs: 500,
      pauseAfterMs: 200,
    });
    await scrollToTop(page);
  });

  await narrator.speakDuring(page, NARRATION.torusTrain, async () => {
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 36);
    await demoOrbitCanvas(page, 0.35, 0.5, 0.45, 0.32, paced, 250);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  await demo.capture(
    page,
    "01-torus-optimized",
    "64 points evenly distributed across a torus surface (R = 1.0, r = 0.35).",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.saddle, async () => {
    await demoSelect(page, page.locator("#geo-select"), "saddle", paced, 350);
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 36);
    await demoOrbitCanvas(page, 0.35, 0.5, 0.48, 0.35, paced, 250);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  await demo.capture(
    page,
    "02-hyperbolic-saddle",
    "Entropy-maximized point cloud on the hyperbolic paraboloid saddle (z = x² - y²).",
    { fullPage: false },
  );

  await narrator.speakDuring(page, NARRATION.cubeAndShell, async () => {
    await demoSelect(page, page.locator("#geo-select"), "shell", paced, 350);
    await demoSweepSlider(page, "#param-inner", 0.45, paced, {
      durationMs: 550,
      pauseAfterMs: 200,
    });
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 36);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  await demo.capture(
    page,
    "03-spherical-shell",
    "Points organizing through a 3D spherical shell with inner radius 0.45.",
    { fullPage: false },
  );

  await showOutroSplash(page, narrator);
});
