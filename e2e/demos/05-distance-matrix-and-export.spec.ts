import { expect, test } from "@playwright/test";
import {
  closeSettings,
  demoSelect,
  demoSweepSlider,
  ensureControlVisible,
  installDemoCursor,
  openLab,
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
    "Beyond the density histogram, the lab includes a live point-pair distance matrix that visualizes every pairwise distance from cyan near neighbors to magenta antipodes.",
  matrixUnordered:
    "After optimizing forty-eight points on the sphere, switch the Stats Panel to Point-Pair Distance Matrix. In original random order, distances look like static noise.",
  greedy:
    "Select Greedy Nearest-Neighbor ordering. Reordering rows and columns pulls short cyan distances tightly along the diagonal, exposing local neighborhood structure.",
  spectral:
    "Switch to Spectral Fiedler ordering, computed from the graph Laplacian. Smooth cyan bands and magenta blocks emerge, revealing the global symmetry of the sphere.",
  radiusAndExport:
    "Add a Neighbor Radius wireframe to inspect the spatial graph directly. When you find a favorite structure, copy its JSON coordinates or export a 3D-printable STL mesh.",
} as const;

let ep: EpisodeContext | undefined;
let rawVideoPath: string | undefined;
let passed = false;

test.beforeAll(async () => {
  ep = await setupEpisode({
    slug: "05-distance-matrix-and-export",
    title: "Episode 5 — Distance Matrix Ordering & Mesh Export",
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

test("Episode 5: Point-pair distance matrix permutations and STL export", async ({
  page,
}) => {
  if (!ep) throw new Error("Episode context not initialized");
  const { demo, narrator, appUrl } = ep;
  const paced = narrator.enabled;

  narrator.start();
  await installDemoCursor(page, paced);

  await showIntroSplash(page, narrator, {
    badge: "Episode 5",
    title: "Distance Matrix & Mesh Export",
    subtitle:
      "Uncovering hidden geometric structure with Greedy-NN and Spectral Fiedler matrix orderings, plus STL export.",
    commands: ["Distance Matrix", "Spectral Fiedler", "Export STL"],
  });

  await openLab(page, appUrl);
  await setNumberInput(page, "#val-n", "48", paced, 150);
  await closeSettings(page, paced, 150);

  await narrator.say(page, NARRATION.intro);

  // Train briefly and switch to Distance Matrix (unordered)
  await narrator.speakDuring(page, NARRATION.matrixUnordered, async () => {
    await setTraining(page, true, paced, 200);
    await waitForTrainingSteps(page, 36);
    await setTraining(page, false, paced, 150);
    await demoSelect(page, page.locator("#stats-select"), "matrix", paced, 300);
    await expect(page.locator("#matrix-perm-group")).toBeVisible();
    await closeSettings(page, paced, 180);
  });
  await demo.capture(
    page,
    "01-matrix-unordered",
    "Point-pair distance matrix in original unsorted point index order.",
    { fullPage: false },
  );

  // Greedy Nearest-Neighbor ordering
  await narrator.speakDuring(page, NARRATION.greedy, async () => {
    await demoSelect(
      page,
      page.locator("#matrix-perm-select"),
      "greedy-nn",
      paced,
      350,
    );
    await closeSettings(page, paced, 180);
  });
  await demo.capture(
    page,
    "02-matrix-greedy-nn",
    "Greedy Nearest-Neighbor permutation clustering short distances along the diagonal.",
    { fullPage: false },
  );

  // Spectral (Fiedler) ordering
  await narrator.speakDuring(page, NARRATION.spectral, async () => {
    await demoSelect(
      page,
      page.locator("#matrix-perm-select"),
      "spectral",
      paced,
      350,
    );
    await closeSettings(page, paced, 180);
  });
  await demo.capture(
    page,
    "03-matrix-spectral-fiedler",
    "Spectral Fiedler Laplacian ordering revealing global antipodal and neighborhood blocks.",
    { fullPage: false },
  );

  // Neighbor Radius + verify export buttons
  await narrator.speakDuring(page, NARRATION.radiusAndExport, async () => {
    await demoSweepSlider(page, "#param-radius", 0.65, paced, {
      durationMs: 550,
      pauseAfterMs: 250,
    });
    await ensureControlVisible(page, "#btn-copy", paced);
    await expect(page.locator("#btn-copy")).toBeVisible();
    await expect(page.locator("#btn-stl")).toBeVisible();
    if (paced) {
      await page.waitForTimeout(350);
    }
    await closeSettings(page, paced, 180);
  });
  await demo.capture(
    page,
    "04-radius-graph-and-matrix",
    "Neighbor radius graph (r = 0.65) alongside the spectrally ordered distance matrix, ready for JSON or STL export.",
    { fullPage: false },
  );

  await showOutroSplash(page, narrator);
});
