import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoSelect,
  demoSweepSlider,
  installDemoCursor,
  openLab,
  readEntropy,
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
    "Here is the lab's most surprising discovery: maximum entropy is wildly underdetermined. Many distinct shapes reach the exact same ceiling, natural log of N.",
  adam:
    "Let's turn on four nearest-neighbor edges and run Adam on sixty points. Adam climbs to the ceiling with a slightly organic, isotropic packing.",
  qqn:
    "Now reset and switch the optimizer to QQN, a quadratic quasi-Newton solver. It reaches the same entropy value, yet carves a noticeably smoother structure.",
  lbfgs:
    "Reset once more and select L-BFGS. Using second-order curvature history, L-BFGS snaps rapidly into a crisp, crystalline arrangement—a visual fingerprint of the optimizer.",
  tau:
    "Adjusting Temperature tau tunes the Gaussian kernel's reach, letting you shift from sharp local neighbor repulsion to broader global symmetry.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "04-optimizer-fingerprinting",
    title: "Episode 4 — Optimizer Fingerprinting (Adam, QQN, L-BFGS)",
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

test("Episode 4: Comparing Adam, QQN, and L-BFGS fingerprints on the same entropy summit", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 4",
    title: "Optimizer Fingerprinting",
    subtitle:
      "Adam, QQN, and L-BFGS all hit the same ln N entropy ceiling—yet each leaves its own geometric signature.",
    commands: ["Adam", "QQN", "L-BFGS", "Temperature τ"],
  });

  await openLab(page, appUrl);
  await setNumberInput(page, "#val-n", "60", paced, 150);

  await narrator.say(page, NARRATION.intro);

  // 1. Adam with 4 nearest neighbors drawn
  await narrator.speakDuring(page, NARRATION.adam, async () => {
    await demoSweepSlider(page, "#param-neighbors", 4, paced, {
      durationMs: 450,
      pauseAfterMs: 150,
    });
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 36);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  const adamEntropy = await readEntropy(page);
  expect(adamEntropy).toBeGreaterThan(4.0);
  await demo.capture(
    page,
    "01-adam-fingerprint",
    `Adam optimizer with k=4 neighbor edges (H = ${adamEntropy.toFixed(4)} vs ln 60 ≈ 4.0943).`,
    { fullPage: false },
  );

  // 2. QQN
  await narrator.speakDuring(page, NARRATION.qqn, async () => {
    await demoClick(page, page.locator("#btn-reset"), paced, 250);
    await demoSelect(page, page.locator("#opt-optimizer"), "qqn", paced, 300);
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 28);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  const qqnEntropy = await readEntropy(page);
  expect(qqnEntropy).toBeGreaterThan(4.0);
  await demo.capture(
    page,
    "02-qqn-fingerprint",
    `QQN optimizer reaching the same entropy summit with smoother curvature alignment (H = ${qqnEntropy.toFixed(4)}).`,
    { fullPage: false },
  );

  // 3. L-BFGS
  await narrator.speakDuring(page, NARRATION.lbfgs, async () => {
    await demoClick(page, page.locator("#btn-reset"), paced, 250);
    await demoSelect(page, page.locator("#opt-optimizer"), "lbfgs", paced, 300);
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 24);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  const lbfgsEntropy = await readEntropy(page);
  expect(lbfgsEntropy).toBeGreaterThan(4.0);
  await demo.capture(
    page,
    "03-lbfgs-fingerprint",
    `L-BFGS snapping into a crisp, crystalline symmetric lattice (H = ${lbfgsEntropy.toFixed(4)}).`,
    { fullPage: false },
  );

  // 4. Temperature tau sweep
  await narrator.speakDuring(page, NARRATION.tau, async () => {
    await demoSweepSlider(page, "#param-tau", 0.2, paced, {
      durationMs: 550,
      pauseAfterMs: 200,
    });
    await setTraining(page, true, paced, 200);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 18);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  await demo.capture(
    page,
    "04-low-temperature-tau",
    "Sharper Gaussian kernel (τ = 0.20) emphasizing local neighbor spacing.",
    { fullPage: false },
  );

  await showOutroSplash(page, narrator);
});
