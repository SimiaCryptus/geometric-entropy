# Geometric Entropy Lab — Educational Exploration

Welcome to the **Geometric Entropy Lab** educational exploration. Follow the five-step path from spherical density equalization to geodesic Delaunay domes, torus crystals, entropy-minimization clustering, spectral Fiedler matrices, and optimizer fingerprinting.

## Reading & Exploration Path

| Step | Document | What You'll Learn |
| :---: | :--- | :--- |
| **1** | [01-background.md](01-background.md) | Intuition for kernel-density Shannon entropy, visual vocabulary, gentle math, and control panel decoder. |
| **2** | [02-cli-and-discovery.md](02-cli-and-discovery.md) | Offline Node.js CLI (`tools/cli.mjs`), `tau` bandwidth sweep, and the 6 verified recipes ([recipes.json](recipes.json)). |
| **3** | [03-phenomena-catalog.md](03-phenomena-catalog.md) | Field guide to phenomena `P1`–`P6` with CLI measurements and clickable live URLs. |
| **4** | [04-ui-experiments.md](04-ui-experiments.md) | Five hands-on **Predict → Observe → Explain → Go Further** browser labs. |
| **5** | [05-series-plan.md](05-series-plan.md) | Five-episode narrated walkthrough series and Playwright harness commands. |

*(For the formal mathematical specification, see [../algorithm-and-math.md](../algorithm-and-math.md).)*

---

## Headless CLI Quickstart

Run from `experiments/geometric-entropy/`:

```bash
# Verify determinism, entropy ceiling, clustering contrast, target lock, and all 6 recipes
node tools/cli.mjs verify --recipes docs/education/recipes.json

# Run the Torus Crystal preset
node tools/cli.mjs run --preset torus-crystal --steps 120

# Sweep kernel bandwidth tau
node tools/cli.mjs sweep --preset default --param tau --values 0.15,0.35,0.5,1.0,2.0 --steps 100 --format csv
```

---

## Narrated Video & Walkthrough Series

Open the multi-episode hub at [../../demo/series/index.html](../../demo/series/index.html):

| Episode | Title & Walkthrough Report | Core Phenomena | Live Launch |
| :---: | :--- | :--- | :---: |
| **1** | [Spherical Entropy & Triangulation](../../demo/series/01-spherical-entropy-and-triangulation/index.html) | `H → ln(N)` density equalization and 120-point geodesic dome | [R2](../../index.html?preset=geodesic-mesh&autoplay=1#geo=sphere&n=120&tau=0.35&tri=1&fill=1) |
| **2** | [Manifolds & Curvature](../../demo/series/02-manifolds-and-curvature/index.html) | Repulsion-stabilized Torus Crystal and Hyperbolic Saddle | [R3](../../index.html?preset=torus-crystal&autoplay=1#geo=torus&tR=0.85&tr=0.32&n=80&opt=qqn&force=-0.05&knn=4) |
| **3** | [Objectives, Forces & Custom Loss](../../demo/series/03-objectives-forces-and-custom-loss/index.html) | Minimize clustering, Target `H* = 3.60`, and custom TF.js loss | [R5](../../index.html?preset=default&autoplay=1#geo=sphere&n=50&mode=target&tval=3.6) |
| **4** | [Optimizer Fingerprinting](../../demo/series/04-optimizer-fingerprinting/index.html) | Adam vs. L-BFGS vs. QQN on tied `ln(N)` summits | [R6](../../index.html?preset=default&autoplay=1#geo=saddle&n=50&opt=lbfgs&lr=0.03&mode=maximize) |
| **5** | [Distance Matrix & Export](../../demo/series/05-distance-matrix-and-export/index.html) | Spectral Fiedler cluster blocks (`11.4×` contrast) and export | [R4](../../index.html?preset=spectral-clusters&autoplay=1#geo=shell&inner=0.55&n=60&mode=minimize&stats=matrix&perm=spectral&knn=3) |
