# Video & Walkthrough Series Plan — Geometric Entropy Lab

This five-episode Playwright curriculum in `e2e/demos/` renders into [../../demo/series/index.html](../../demo/series/index.html) with live configuration links, parameter pills, and narration transcripts.

---

## Episode Map

| Episode | Spec & Walkthrough Report | Focus & Recipes | Linked Lab |
| :---: | :--- | :--- | :---: |
| **1** | [Spherical Entropy & Geodesic Mesh](../../demo/series/01-spherical-entropy-and-triangulation/index.html) | `R1` Uniform sphere (`ln 50`) and `R2` 120-point Delaunay geodesic dome | [Exp 1](04-ui-experiments.md#experiment-1-watching-a-geodesic-dome-self-organize) |
| **2** | [Curved Manifolds & Shell Topology](../../demo/series/02-manifolds-and-curvature/index.html) | `R3` Torus Crystal, `R6` Hyperbolic Saddle, Cube, and Spherical Shell | [Exp 3](04-ui-experiments.md#experiment-3-curvature--repulsive-crystal-packing-on-a-torus) |
| **3** | [Objectives, Forces & Custom Potentials](../../demo/series/03-objectives-forces-and-custom-loss/index.html) | `R4` Minimize clustering, `R5` Target `H* = 3.60`, repulsion, and TF.js custom loss | [Exp 2](04-ui-experiments.md#experiment-2-why-minimizing-entropy-never-collapses-to-one-point) |
| **4** | [Optimizer Fingerprinting (Adam vs. L-BFGS vs. QQN)](../../demo/series/04-optimizer-fingerprinting/index.html) | Tied `H = ln N` plateau and optimizer-dependent trajectories | [Exp 4](04-ui-experiments.md#experiment-4-optimizer-fingerprinting-on-the-hyperbolic-saddle) |
| **5** | [Distance Matrix Ordering & Data Export](../../demo/series/05-distance-matrix-and-export/index.html) | `R4` Fiedler spectral vs. greedy ordering, density histogram, and STL/JSON export | [Exp 5](04-ui-experiments.md#experiment-5-spectral-matrix-ordering--custom-potentials) |

---

## Re-Running the Series

From `experiments/geometric-entropy/e2e/`:

```bash
# Fast report upgrade (preserves existing video.mp4 files)
npm run demo:series:fast

# Full narrated video + WebVTT recording
npm run demo:series
```

Each episode uses `@cognotik/e2e-demo-kit` (`DemoReport` + `DemoNarrator` with `onSpeak` narration logging, `experimentHref: "../../../index.html"`, and `companionHref: "../../../../../companion/geometric-entropy/index.html"`).
