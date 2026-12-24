# Geometric Entropy Lab

> **A continuous analogue of the Erdős distinct-distance problem** — scatter points across a curved 3D manifold and watch TensorFlow.js rearrange them in real time to maximize, minimize, or target the Shannon entropy of their pairwise-distance kernel densities.

Instead of counting discrete distances like Paul Erdős's classic combinatorial puzzle, this interactive lab treats local neighborhood crowdedness as a smooth probability distribution and optimizes its information-theoretic entropy directly on 12 manifolds (sphere, torus, cube, saddle, shells, or any uploaded STL mesh).

---

## What You're Seeing (Quick Visual Guide)

- **3D Manifold & Points:** Each glowing dot is a point constrained to the selected surface or shell. Color encodes relative local kernel density — **cyan** marks isolated points and **magenta** marks crowded hotspots.
- **Geodesic Wireframe & Links:** Optional spherical Delaunay triangulation (`Show Triangulation` / `Solid Fill`) and neighbor edges (`Show k-NN` / `Link Radius`) reveal the emerging lattice symmetry and coordination.
- **Live Stats Panel (Right Side):** Switch between the 20-bin **Density Histogram** (watching crowdedness equalize or split) and the **Point-Pair Distance Matrix** (colored cyan = near, magenta = far, with Spectral Fiedler and Greedy NN reordering to expose cluster blocks).
- **Top HUD Telemetry:** Displays live Shannon entropy $H$ (bounded above by $\ln N$) alongside the optimization step counter.

---

## Try These First (3 Signature Recipes)

Open **⚙ Settings** (`S` or `,`), load a recipe below, and press `Space` (or **▶ Start**):

| Recipe | Settings | What to Watch For |
| --- | --- | --- |
| **Geodesic Dome Relaxation** | `Simulation → Presets → Geodesic Mesh` (`Sphere`, $N=120$, $\tau=0.35$, `Adam`, `Maximize Entropy`, Triangulation + Solid Fill on) | Entropy $H$ climbs smoothly toward $\ln(120) \approx 4.787$ as magenta clumps dissolve and jagged triangles relax into a nearly uniform geodesic mesh. |
| **Optimizer Fingerprinting** | `Sphere`, $N=50$, $\tau=0.5$, `Maximize Entropy`, `Show Triangulation` on — compare `Adam` vs. `L-BFGS` from a fresh **↺ Reset** | Both optimizers hit the exact same entropy ceiling $\ln(50) \approx 3.912$, yet land on visibly distinct point-cloud symmetries because the optimum is wildly degenerate. |
| **Spectral Cluster X-Ray** | `Simulation → Presets → Cluster Matrix` (`Spherical Shell`, $r_{\text{in}}=0.55$, $N=60$, `Minimize Entropy`, Distance Matrix + `Spectral (Fiedler)` ordering) | Points split into dense magenta knots and lonely cyan outliers while the reordered distance matrix snaps into crisp cyan cluster blocks along the diagonal. |

---

## How It Works (Intuition & Core Math)

Given $N$ points $X = [x_1, \dots, x_N]^\top$ projected onto a manifold $\mathcal{M} \subset \mathbb{R}^3$, the lab computes the pairwise squared Euclidean distance matrix $D$ via the Gram matrix $G = X X^\top$:

$$D_{ij} = \|x_i - x_j\|_2^2 = \|x_i\|_2^2 + \|x_j\|_2^2 - 2\, x_i^\top x_j$$

Each point's local crowdedness $\rho_i$ is measured by a Gaussian kernel of temperature $\tau > 0$ (optionally masked to its $k$ nearest neighbors), normalized into a probability vector $p$, and scored by its Shannon entropy $H$:

$$\rho_i = \sum_{j=1}^{N} \exp\!\left(-\frac{D_{ij}}{\tau}\right), \qquad p_i = \frac{\rho_i}{\sum_{m=1}^{N} \rho_m}, \qquad H(X) = -\sum_{i=1}^{N} p_i \ln p_i$$

Because $0 \le H(X) \le \ln N$, maximizing $H$ drives every point toward equal local density ($\rho_1 = \dots = \rho_N$). Crucially, this condition is underdetermined on a 2D surface: a vast continuum of distinct arrangements achieves the identical ceiling $\ln N$, so the optimizer's trajectory (`Adam`, `L-BFGS`, or `QQN`) determines *which* summit it lands on — a phenomenon shared with the sibling **Constrained Mesh Enclosure** and **Dihedral Attractors** labs. Optional pairwise forces ($1/r^2$ repulsion or $r^2$ attraction) and live custom TensorFlow.js potentials can be layered onto the loss at any time.

For step-by-step intuition, UI decoding, and five guided labs, read [docs/education/01-background.md](docs/education/01-background.md). For exact equations, all 12 manifold projections, optimizer internals, and a prose-vs.-code discrepancy audit, see [docs/algorithm-and-math.md](docs/algorithm-and-math.md).

---

## Documentation & Exploration Map

| Resource | Purpose | Link |
| --- | --- | --- |
| **Background & Hands-On Labs** | Plain-language intuition, visual & control-panel decoder, gentle math, and 5 Predict → Observe → Explain labs | [docs/education/01-background.md](docs/education/01-background.md) |
| **Algorithm & Math Specification** | Code-grounded equations, 12 manifold projections, TFJS autodiff/optimizers, parameter table, pseudocode, and discrepancy audit | [docs/algorithm-and-math.md](docs/algorithm-and-math.md) |
| **Narrated Demo Video Series** | 5-episode walkthrough covering spherical entropy, curved manifolds, forces/custom potentials, optimizer fingerprinting, and matrix export | [demo/series/index.html](demo/series/index.html) |
| **Mathematical Glossary** | Site-wide interactive definitions for manifolds, Shannon entropy, Gram matrices, Delaunay triangulation, and spectral ordering | [../../glossary/index.html](../../glossary/index.html) |

---

## Running Locally

The lab runs entirely in the browser with no build step required (TensorFlow.js and `d3-geo-voronoi` load from CDN). Serve the `Math/` root over any static HTTP server so shared stylesheets and scripts (`../../css/`, `../../js/`) resolve cleanly:

```bash
# From Math/
npx serve .
# Then open http://localhost:3000/experiments/geometric-entropy/
```

To run the Playwright E2E demo suite:

```bash
cd experiments/geometric-entropy/e2e
npm install
npx playwright test
```
