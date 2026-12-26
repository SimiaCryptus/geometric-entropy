import { createServer, type Server } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { expect, type Locator, type Page } from "@playwright/test";
import { DemoReport, DemoNarrator } from "../../../../packages/e2e-demo-kit/dist/index.js";
import { createSplashHelpers } from "./splash";
import {
  demoClick,
  demoSelect as rawDemoSelect,
  demoType as rawDemoType,
  installDemoCursor,
} from "./uiMotion";

export { demoClick, installDemoCursor };

const PROJECT_NAME = "geometric-entropy";
const REPO_ROOT = path.resolve(import.meta.dirname, "..", "..");
const MATH_ROOT = path.resolve(REPO_ROOT, "..", "..");
export const DEMO_ROOT = path.join(REPO_ROOT, "demo");
export const SERIES_DIR = path.join(DEMO_ROOT, "series");

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
  ".wasm": "application/wasm",
  ".txt": "text/plain; charset=utf-8",
};

const splash = createSplashHelpers({
  brandLabel: "Geometric Entropy Lab",
  repoUrl: "https://math.cognotik.com/experiments/geometric-entropy/index.html",
  installCmd: "cd experiments/geometric-entropy && python3 -m http.server 8080",
});

export const { showIntroSplash, showOutroSplash } = splash;

interface StaticServer {
  url: string;
  stop: () => Promise<void>;
}

async function startStaticAppServer(): Promise<StaticServer> {
  const server: Server = createServer((req, res) => {
    const rawUrl = req.url ?? "/";
    const pathname = decodeURIComponent(rawUrl.split("?")[0] ?? "/");
    const rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    let filePath = path.resolve(MATH_ROOT, rel);

    if (!filePath.startsWith(MATH_ROOT)) {
      res.writeHead(403);
      res.end("Forbidden");
      return;
    }

    if (existsSync(filePath) && statSync(filePath).isDirectory()) {
      filePath = path.join(filePath, "index.html");
    }

    if (!existsSync(filePath) || !statSync(filePath).isFile()) {
      res.writeHead(404);
      res.end(`Not found: ${pathname}`);
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] ?? "application/octet-stream";
    const body = readFileSync(filePath);
    res.writeHead(200, {
      "Content-Type": contentType,
      "Cache-Control": "no-store",
    });
    res.end(body);
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve());
  });

  const addr = server.address() as AddressInfo;
  const url = `http://127.0.0.1:${addr.port}/experiments/${PROJECT_NAME}/index.html`;

  return {
    url,
    stop: () =>
      new Promise<void>((resolve) => {
        server.close(() => resolve());
      }),
  };
}

/**
 * Wait two animation frames so the 2D canvas has rendered the latest state.
 */
export async function waitForRender(page: Page): Promise<void> {
  await page.evaluate(
    () =>
      new Promise<void>((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
      ),
  );
}

/**
 * Scroll the viewport back to the top so the metrics bar and 3D canvas are fully framed.
 */
export async function scrollToTop(page: Page): Promise<void> {
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "instant" }));
  await waitForRender(page);
}

export type SettingsTabId =
  | "tab-sim"
  | "tab-obj"
  | "tab-vis"
  | "tab-analysis"
  | "tab-about";

/**
 * Check whether the centralized Settings popup is currently open.
 */
export async function isSettingsOpen(page: Page): Promise<boolean> {
  return page.locator("#settings-popup").isVisible();
}

/**
 * Open the centralized Settings popup via `#btn-settings`.
 */
export async function openSettings(
  page: Page,
  paced: boolean,
  pauseAfterMs = 200,
): Promise<void> {
  if (!(await isSettingsOpen(page))) {
    await demoClick(page, page.locator("#btn-settings"), paced, pauseAfterMs);
    await expect(page.locator("#settings-popup")).toBeVisible();
    await waitForRender(page);
  }
}

/**
 * Close the centralized Settings popup via `#btn-close-settings` so hero canvas
 * shots and 3D orbiting are completely unobstructed.
 */
export async function closeSettings(
  page: Page,
  paced: boolean,
  pauseAfterMs = 180,
): Promise<void> {
  if (await isSettingsOpen(page)) {
    await demoClick(
      page,
      page.locator("#btn-close-settings"),
      paced,
      pauseAfterMs,
    );
    await expect(page.locator("#settings-popup")).toBeHidden();
    await waitForRender(page);
  }
}

/**
 * Dock or undock the Settings popup to the right side of the stage.
 */
export async function setSettingsDocked(
  page: Page,
  docked: boolean,
  paced: boolean,
  pauseAfterMs = 200,
): Promise<void> {
  await openSettings(page, paced, 140);
  const currentDock =
    (await page.locator("#app").getAttribute("data-dock")) ?? "float";
  const isDocked = currentDock === "right" || currentDock === "left";
  if (isDocked !== docked) {
    await demoClick(page, page.locator("#btn-dock"), paced, pauseAfterMs);
    await waitForRender(page);
  }
}

/**
 * Switch to a tab inside `#settings-popup`, opening Settings first if needed.
 */
export async function selectSettingsTab(
  page: Page,
  tabId: SettingsTabId | string,
  paced: boolean,
  pauseAfterMs = 180,
): Promise<void> {
  await openSettings(page, paced, 150);
  const tab = page.locator(`#${tabId}`);
  const selected = await tab.getAttribute("aria-selected");
  if (selected !== "true") {
    await demoClick(page, tab, paced, pauseAfterMs);
    await expect(tab).toHaveAttribute("aria-selected", "true");
    await waitForRender(page);
  }
}

/**
 * Expand a collapsible `<details class="exp-section">` inside `#settings-popup`.
 */
export async function expandSection(
  page: Page,
  sectionId: string,
  paced: boolean,
  pauseAfterMs = 160,
): Promise<void> {
  const section = page.locator(`details.exp-section[data-section-id="${sectionId}"]`);
  const isOpen = await section.evaluate((el) => (el as HTMLDetailsElement).open);
  if (!isOpen) {
    await demoClick(
      page,
      section.locator(":scope > summary"),
      paced,
      pauseAfterMs,
    );
    await waitForRender(page);
  }
}

/**
 * Ensure any control (by CSS selector or Locator) is visible and interactable:
 * if it lives inside `#settings-popup`, opens Settings, activates its owning
 * `[role="tab"]`, expands its owning `<details class="exp-section">`, and
 * scrolls it into view.
 */
export async function ensureControlVisible(
  page: Page,
  target: string | Locator,
  paced: boolean,
): Promise<Locator> {
  const locator = typeof target === "string" ? page.locator(target) : target;
  const ancestry = await locator.evaluate((el) => {
    const inPopup = Boolean(el.closest("#settings-popup"));
    const panel = el.closest('[role="tabpanel"]');
    const tabId = panel?.getAttribute("aria-labelledby") ?? null;
    const section = el.closest("details.exp-section");
    const sectionId = section?.getAttribute("data-section-id") ?? null;
    const sectionOpen = section ? (section as HTMLDetailsElement).open : true;
    return { inPopup, tabId, sectionId, sectionOpen };
  });

  if (ancestry.inPopup) {
    await openSettings(page, paced, 140);
    if (ancestry.tabId) {
      await selectSettingsTab(page, ancestry.tabId, paced, 150);
    }
    if (ancestry.sectionId && !ancestry.sectionOpen) {
      await expandSection(page, ancestry.sectionId, paced, 150);
    }
  }

  await locator.scrollIntoViewIfNeeded();
  await expect(locator).toBeVisible();
  return locator;
}

/**
 * Select an option on a `<select>`, automatically revealing it if it lives
 * inside the Settings popup.
 */
export async function demoSelect(
  page: Page,
  locator: Locator,
  value: string,
  paced: boolean,
  postPauseMs = 380,
): Promise<void> {
  await ensureControlVisible(page, locator, paced);
  await rawDemoSelect(page, locator, value, paced, postPauseMs);
  await waitForRender(page);
}

/**
 * Type text into an input or textarea, automatically revealing it if it lives
 * inside the Settings popup (including expanding collapsed sections).
 */
export async function demoType(
  page: Page,
  locator: Locator,
  text: string,
  paced: boolean,
  postPauseMs = 300,
): Promise<void> {
  await ensureControlVisible(page, locator, paced);
  await rawDemoType(page, locator, text, paced, postPauseMs);
  await waitForRender(page);
}

/**
 * Navigate to the lab and wait for TensorFlow.js and the experiment UI shell
 * to finish initializing.
 */
export async function openLab(page: Page, appUrl: string): Promise<void> {
  await page.goto(appUrl, { waitUntil: "domcontentloaded" });
  await expect(page.locator("#loading")).toHaveClass(/hidden/, {
    timeout: 30_000,
  });
  await expect(page.locator("#viz-canvas")).toBeVisible();
  await expect(page.locator("#telemetry")).toBeVisible();
  await page.waitForFunction(() => {
    const el = document.getElementById("metric-entropy");
    return Boolean(el && el.textContent && el.textContent.trim() !== "--");
  });
  await waitForRender(page);
}

/**
 * Start or stop training via `#btn-toggle` to reach the desired running state.
 */
export async function setTraining(
  page: Page,
  running: boolean,
  paced: boolean,
  pauseAfterMs = 250,
): Promise<void> {
  const btn = page.locator("#btn-toggle");
  const text = (await btn.textContent())?.trim() ?? "";
  const isRunning = text.toLowerCase().includes("stop");
  if (isRunning !== running) {
    await demoClick(page, btn, paced, pauseAfterMs);
  }
}

/**
 * Wait until `#metric-step` reaches at least `minSteps` (relative to current step).
 */
export async function waitForTrainingSteps(
  page: Page,
  deltaSteps: number,
  timeoutMs = 20_000,
): Promise<number> {
  const startStep = parseInt(
    (await page.locator("#metric-step").textContent()) ?? "0",
    10,
  );
  const target = startStep + deltaSteps;
  await page.waitForFunction(
    (t) => {
      const el = document.getElementById("metric-step");
      return el ? parseInt(el.textContent || "0", 10) >= t : false;
    },
    target,
    { timeout: timeoutMs },
  );
  await waitForRender(page);
  return parseInt(
    (await page.locator("#metric-step").textContent()) ?? "0",
    10,
  );
}

/**
 * Read numeric entropy value from `#metric-entropy` (falls back to HUD `#telemetry`).
 */
export async function readEntropy(page: Page): Promise<number> {
  const raw = (await page.locator("#metric-entropy").textContent())?.trim() ?? "";
  const parsed = parseFloat(raw);
  if (!Number.isNaN(parsed)) return parsed;
  const tel = (await page.locator("#telemetry").textContent()) ?? "";
  const match = tel.match(/H\s+([0-9.+-]+)/);
  return match ? parseFloat(match[1]) : NaN;
}

/**
 * Read the HUD telemetry summary text (`#telemetry`).
 */
export async function readTelemetry(page: Page): Promise<string> {
  return ((await page.locator("#telemetry").textContent()) ?? "").trim();
}

/**
 * Set a numeric value input (e.g. `#val-n`, `#val-tau`) cleanly.
 */
export async function setNumberInput(
  page: Page,
  selector: string,
  value: string,
  paced: boolean,
  pauseAfterMs = 250,
): Promise<void> {
  const input = await ensureControlVisible(page, selector, paced);
  if (paced) {
    await demoClick(page, input, true, 120);
  }
  await input.fill(value);
  await input.dispatchEvent("input");
  await input.dispatchEvent("change");
  await waitForRender(page);
  if (paced) {
    await page.waitForTimeout(pauseAfterMs);
  }
}

/**
 * Smoothly animate a range slider (`<input type="range">`) to `targetValue`,
 * moving the visible cursor along the track when `paced` is true.
 */
export async function demoSweepSlider(
  page: Page,
  selector: string,
  targetValue: number,
  paced: boolean,
  options: { steps?: number; durationMs?: number; pauseAfterMs?: number } = {},
): Promise<void> {
  const { steps = 18, durationMs = 600, pauseAfterMs = 250 } = options;
  const slider = await ensureControlVisible(page, selector, paced);

  const meta = await slider.evaluate((el) => {
    const input = el as HTMLInputElement;
    return {
      min: parseFloat(input.min || "0"),
      max: parseFloat(input.max || "1"),
      cur: parseFloat(input.value || "0"),
    };
  });

  if (!paced) {
    await slider.evaluate((el, val) => {
      const input = el as HTMLInputElement;
      input.value = String(val);
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }, targetValue);
    await waitForRender(page);
    return;
  }

  const box = await slider.boundingBox();
  const fracFor = (v: number) =>
    meta.max === meta.min
      ? 0.5
      : Math.max(0, Math.min(1, (v - meta.min) / (meta.max - meta.min)));

  if (box) {
    const startX = box.x + 8 + (box.width - 16) * fracFor(meta.cur);
    const y = box.y + box.height / 2;
    await page.mouse.move(startX, y, { steps: 12 });
    await page.waitForTimeout(80);
  }

  const stepDelay = Math.max(16, Math.round(durationMs / steps));
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const val = meta.cur + (targetValue - meta.cur) * t;
    if (box) {
      const x = box.x + 8 + (box.width - 16) * fracFor(val);
      const y = box.y + box.height / 2;
      await page.mouse.move(x, y, { steps: 1 });
    }
    await slider.evaluate((el, v) => {
      const input = el as HTMLInputElement;
      input.value = String(v);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }, val);
    await page.waitForTimeout(stepDelay);
  }

  await slider.evaluate((el, v) => {
    const input = el as HTMLInputElement;
    input.value = String(v);
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }, targetValue);
  await waitForRender(page);
  await page.waitForTimeout(pauseAfterMs);
}

/**
 * Toggle a checkbox to a desired boolean state using `demoClick`.
 */
export async function demoSetCheckbox(
  page: Page,
  selector: string,
  checked: boolean,
  paced: boolean,
  pauseAfterMs = 250,
): Promise<void> {
  const input = await ensureControlVisible(page, selector, paced);
  const current = await input.isChecked();
  if (current !== checked) {
    await demoClick(page, input, paced, pauseAfterMs);
    await waitForRender(page);
  }
}

/**
 * Smoothly drag across `#viz-canvas` to orbit the 3D point cloud.
 */
export async function demoOrbitCanvas(
  page: Page,
  fromFx: number,
  fromFy: number,
  toFx: number,
  toFy: number,
  paced: boolean,
  pauseAfterMs = 250,
): Promise<void> {
  const box = await page.locator("#viz-canvas").boundingBox();
  if (!box) throw new Error("#viz-canvas not visible");
  const x0 = box.x + box.width * fromFx;
  const y0 = box.y + box.height * fromFy;
  const x1 = box.x + box.width * toFx;
  const y1 = box.y + box.height * toFy;

  await page.mouse.move(x0, y0, { steps: paced ? 12 : 1 });
  await page.mouse.down();
  await page.mouse.move(x1, y1, { steps: paced ? 24 : 4 });
  await page.mouse.up();
  await waitForRender(page);
  if (paced) {
    await page.waitForTimeout(pauseAfterMs);
  }
}

export interface EpisodeContext {
  slug: string;
  title: string;
  appUrl: string;
  demo: DemoReport;
  narrator: DemoNarrator;
  stopAll: (passed: boolean, rawVideoPath?: string) => Promise<void>;
}

export async function setupEpisode(options: {
  slug: string;
  title: string;
  narrationLines: readonly string[];
}): Promise<EpisodeContext> {
  const episodeDir = path.join(SERIES_DIR, options.slug);
  const demo = new DemoReport({
    demoDir: episodeDir,
    demoRoot: DEMO_ROOT,
    title: options.title,
    projectName: PROJECT_NAME,
    experimentHref: "../../../index.html",
    companionHref: "../../../../../companion/geometric-entropy/index.html",
  });
  const narrator = new DemoNarrator({
    onSpeak: (text) => demo.logNarration(text),
  });

  demo.init();
  await narrator.prerender(options.narrationLines);

  if (process.env.DEMO_THEME?.trim()) {
    demo.setTheme(process.env.DEMO_THEME.trim());
  }

  const server = await startStaticAppServer();

  return {
    slug: options.slug,
    title: options.title,
    appUrl: server.url,
    demo,
    narrator,
    stopAll: async (passed: boolean, rawVideoPath?: string) => {
      try {
        if (passed && narrator.enabled && rawVideoPath) {
          const composed = narrator.composeVideo(
            rawVideoPath,
            demo.demoDir,
            "video",
          );
          demo.setVideo({
            videoRelPath: path.basename(composed.videoPath),
            srtRelPath: path.basename(composed.srtPath),
            vttRelPath: path.basename(composed.vttPath),
            ttsProvider: composed.provider,
            durationSec: composed.durationSec,
            cueCount: composed.cueCount,
          });
        }
      } finally {
        narrator.cleanup();
        demo.write();
        await server.stop();
      }
    },
  };
}
