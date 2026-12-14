import { expect, test } from "@playwright/test";
import {
  demoClick,
  demoSelect,
  demoSweepSlider,
  demoType,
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
    "Maximizing entropy is only one mode. We can also minimize entropy to form tight clusters, dial in an exact target entropy, or layer physical forces.",
  minimize:
    "Switch Optimization Target to Minimize Entropy and start training. Instead of spreading out, points collapse together into dense magenta knots.",
  target:
    "Now choose Match Target Entropy and set the target slider to three point six. The solver balances spread and clustering to hit that exact level.",
  force:
    "Reset the sphere, switch to Neutral mode, and dial Interaction Force negative to add inverse-square Coulomb repulsion without any entropy term.",
  custom:
    "Finally, combine Maximize Entropy with a custom TensorFlow formula that penalizes y squared, herding all fifty evenly spaced points into an equatorial band.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "03-entropy-targets-and-forces",
    title: "Episode 3 — Entropy Targets, Forces & Custom Potentials",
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

test("Episode 3: Entropy targets, interaction forces, and custom TensorFlow potentials", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 3",
    title: "Targets, Forces & Custom Potentials",
    subtitle:
      "Clustering with minimum entropy, matching target entropy, Coulomb repulsion, and live TF.js loss formulas.",
    commands: ["Minimize H", "Target H", "Custom TF.js Potential"],
  });

  await openLab(page, appUrl);
  await narrator.say(page, NARRATION.intro);

  // 1. Minimize Entropy
  await narrator.speakDuring(page, NARRATION.minimize, async () => {
    await demoSelect(page, page.locator("#opt-target"), "minimize", paced, 300);
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 36);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  const minEntropy = await readEntropy(page);
  await demo.capture(
    page,
    "01-minimize-entropy",
    `Minimizing entropy pulls points into dense magenta clusters (H = ${minEntropy.toFixed(4)}).`,
    { fullPage: false },
  );

  // 2. Match Target Entropy
  await narrator.speakDuring(page, NARRATION.target, async () => {
    await demoSelect(page, page.locator("#opt-target"), "target", paced, 300);
    await expect(page.locator("#target-entropy-group")).toBeVisible();
    await demoSweepSlider(page, "#param-target", 3.6, paced, {
      durationMs: 550,
      pauseAfterMs: 200,
    });
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 36);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  const targetEntropy = await readEntropy(page);
  await demo.capture(
    page,
    "02-target-entropy",
    `Matching target entropy settles at an intermediate structure (H = ${targetEntropy.toFixed(4)}).`,
    { fullPage: false },
  );

  // 3. Neutral + Repel Force
  await narrator.speakDuring(page, NARRATION.force, async () => {
    await demoClick(page, page.locator("#btn-reset"), paced, 250);
    await demoSelect(page, page.locator("#opt-target"), "neutral", paced, 300);
    await demoSweepSlider(page, "#param-force", -2.0, paced, {
      durationMs: 550,
      pauseAfterMs: 200,
    });
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 32);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  const interactionText =
    (await page.locator("#metric-interaction").textContent())?.trim() ?? "0";
  expect(parseFloat(interactionText)).toBeGreaterThan(0);
  await demo.capture(
    page,
    "03-coulomb-repulsion",
    `Neutral entropy mode driven purely by inverse-square repulsion (Interaction = ${interactionText}).`,
    { fullPage: false },
  );

  // 4. Custom TF.js Potential (equatorial ring)
  await narrator.speakDuring(page, NARRATION.custom, async () => {
    await demoSweepSlider(page, "#param-force", 0.0, paced, {
      durationMs: 350,
      pauseAfterMs: 150,
    });
    await demoClick(page, page.locator("#btn-reset"), paced, 250);
    await demoSelect(page, page.locator("#opt-target"), "maximize", paced, 250);
    await demoType(
      page,
      page.locator("#param-custom"),
      "tf.mul(tf.square(p.slice([0,0,1],[-1,-1,1])), 0.15)",
      paced,
      250,
    );
    await setTraining(page, true, paced, 250);
    await scrollToTop(page);
    await waitForTrainingSteps(page, 40);
  });
  await setTraining(page, false, paced, 150);
  await scrollToTop(page);
  await demo.capture(
    page,
    "04-custom-equatorial-potential",
    "Custom TensorFlow.js potential herding entropy-maximized points into an equatorial band.",
    { fullPage: false },
  );

  await showOutroSplash(page, narrator);
});
