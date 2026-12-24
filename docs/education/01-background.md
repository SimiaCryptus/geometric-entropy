# Geometric Entropy Lab — Background & Hands-On Guide

Welcome to the **Geometric Entropy Lab**. This guide builds intuition from the ground up, decodes every visual cue and control in the interface, introduces the gentle math behind the scenes, and walks you through five hands-on browser experiments.

**Prerequisites:** Basic comfort with 3D coordinates and averages — every specialized term (manifold, Gram matrix, Shannon entropy, Delaunay triangulation, graph Laplacian) is explained inline and linked to the [Mathematical Glossary](../../../../glossary/index.html).

---

## 1. The Core Intuition

Imagine scattering 50 fireflies across the surface of a glass globe — or a donut, a cube, or a potato-chip saddle — and giving them a single social rule:

> **Arrange yourselves on the surface so that every firefly feels equally crowded (or as unevenly crowded as possible).**

That simple rule is the engine behind **Geometric Entropy Lab**. Instead of pushing points around with hard-coded springs or electric charges, the lab measures how crowded each point's neighborhood is, turns those crowdedness scores into a probability distribution, and computes its **[Shannon entropy](../../../../glossary/index.html)** — the information-theory measure of how spread-out and uniform a distribution is.

- **Maximizing entropy** nudges points out of clumps and into empty gaps until every point has the exact same local neighborhood density, producing crisp, symmetric, self-organized lattices.
- **Minimizing entropy** does the opposite: it rewards contrast between crowded knots and lonely outliers, pulling points into tight clusters.
- **Matching a target entropy** lets you dial in any intermediate level of order or disorder between total collapse and uniform spread.

### The Unconventional Twist: Erdős Meets "Optimizer Fingerprinting"

In 1946, Paul Erdős asked a famous discrete question: *if you place $N$ points in the plane, what is the fewest distinct pairwise distances they must create?* This lab plays a **continuous, differentiable analogue** of that game on curved 3D [manifolds](../../../../glossary/index.html): instead of counting discrete distances, it extremizes the smooth kernel-density entropy of pairwise distances using TensorFlow.js automatic differentiation.

Here is the twist that makes this system unexpectedly rich: for $N$ points, the maximum possible Shannon entropy is always $\ln N$, reached whenever every point has identical local density. On a curved surface, there isn't just *one* arrangement that hits $\ln N$ — there is a vast, continuous family of tied summits. Because so many shapes tie for the exact same optimal score, **the optimization algorithm's dynamics act as the tiebreaker**, leaving a visible geometric "fingerprint" on the final point cloud.

---

## 2. Visual Vocabulary ("What Am I Looking At?")

| Visual Element | What It Represents | What Changes to Watch For |
| --- | --- | --- |
| **3D Points (Cyan → Magenta)** | The $N$ movable points constrained to the chosen manifold. Color encodes relative local kernel density $\rho_i$: **Cyan** = isolated (low density), **Magenta** = crowded (high density). Clustered points also draw slightly larger; front-facing points glow brighter. | Under *Maximize Entropy*, magenta hotspots fade as points spread out and settle into uniform spacing. Under *Minimize Entropy*, bright magenta knots form against cyan outliers. |
| **Triangulation Wireframe & Solid Fill** | Spherical [Delaunay triangulation](../../../../glossary/index.html) (`d3-geo-voronoi`) connecting neighboring points into a geodesic mesh; *Solid Fill* shades each triangle by the average density of its three corners. | On a sphere with *Maximize Entropy*, jagged, elongated triangles relax into a nearly equilateral geodesic dome (soccer-ball / icosahedral-like mesh). |
| **Neighbor Links (`Show k-NN` / `Link Radius`)** | Faint white edges linking each point to its $k$ nearest neighbors or all pairs within a Euclidean distance cutoff. | Reveals local lattice coordination (squares, pentagons, hexagons) and highlights disconnected clusters. |
| **Right Panel — Density Histogram** | 20-bin histogram of the per-point kernel densities $\rho_1, \dots, \rho_N$. | As entropy approaches $\ln N$, the distribution tightens and shifts as crowdedness equalizes; in *Minimize* mode it stretches into skewed or bimodal peaks. |
| **Right Panel — Distance Matrix** | Heatmap of pairwise Euclidean distances for up to 64 points, colored **Cyan (near)** to **Magenta (far)** (note: inverse of point-cloud color, where magenta means crowded!). | With *Spectral (Fiedler)* or *Greedy Nearest-Neighbor* ordering, tight clusters snap into bright cyan square blocks along the diagonal. |
| **Top HUD Telemetry (`H ... · step ...`)** | Live Shannon entropy $H$ (ceiling $\ln N$, e.g., $\ln 50 \approx 3.912$) and optimization step count. | Watch $H$ climb smoothly toward $\ln N$ in *Maximize* mode, drop in *Minimize* mode, or lock onto $H^*$ in *Match Target* mode. |

---

## 3. Control Panel Decoder

Open the **⚙ Settings** popup (shortcut: `S` or `,`) to explore all five tabs:

### Tab 1 — `Simulation`

- **Presets:** Four one-click starting configurations (`Uniform Sphere`, `Geodesic Mesh`, `Torus Crystal`, `Cluster Matrix`) plus **★ Favorites** to save your own.
- **Manifold & Geometry → `Geometry`:** Choose from 12 constraint surfaces: `Sphere (Surface)`, `Spherical Shell`, `Cube (Surface)`, `Cube Shell`, `Plane (Square)`, `Cylinder`, `Torus (Surface)`, `Torus Shell`, `Cone (Surface)`, `Cone Shell`, `Hyperbolic (Saddle)`, or `Custom STL (Upload)` to drape points over any 3D mesh file.
- **Manifold & Geometry → `Inner Radius`:** Thickness for `-shell` manifolds (`0.0` = solid interior all the way to the center; `0.99` = razor-thin outer skin).
- **Manifold & Geometry → `Torus Major (R)` & `Torus Minor (r)`:** Shown when a torus geometry is active. Large $R$ / small $r$ makes a thin ring; small $R$ / large $r$ makes a plump donut.
- **Points & Optimizer → `Points (N)`:** Population size ($2$ to $5000$, default `50`). Small $N$ ($6$–$30$) shows crisp Platonic/polyhedral symmetries; large $N$ ($100$–$500$) reveals fluid surface textures.
- **Points & Optimizer → `Optimizer`:** Choose `Adam` (adaptive momentum, smooth and forgiving), `L-BFGS` (second-order curvature approximation, fast and crisp), or `QQN` (Quasi-Newton Quadratic wrapper).
- **Points & Optimizer → `Temp (τ)`:** Gaussian kernel bandwidth (`0.1` to `2.0`, default `0.5`). Low $\tau$ makes points only feel their immediate neighbors (sharp local packing); high $\tau$ makes every point feel the entire manifold (broad global smoothness).
- **Points & Optimizer → `Learn Rate`:** Optimizer step size (`0.001` to `0.2`, default `0.05`). Too low creeps slowly; too high causes jitter or oscillation (especially with `L-BFGS` on sharp-edged shapes).
- **Neighborhood Scope → `Calc k-NN`:** Restricts the entropy and force calculation to each point's $k$ nearest neighbors (`0` = global all-pairs). Setting $k \in [4, 8]$ turns the global problem into a local mesh-relaxation rule.

### Tab 2 — `Objective`

- **Entropy Objective → `Target Mode`:** `Maximize Entropy (Spread)`, `Minimize Entropy (Cluster)`, `Match Target Entropy` (unlocks `Target H*`), or `Neutral (No Entropy Force)` (lets you test pure interaction forces or custom formulas alone).
- **Interaction Force → `Force`:** Logarithmic slider from `-4` to `+4` (effective weight $-99.99$ to $+99.99$). Negative values add a $1/r^2$ electrostatic-style repulsion (like the [Thomson problem](../../../../glossary/index.html)); positive values add a quadratic $r^2$ spring attraction.
- **Custom Potential (JS / TFJS) → `Add to Loss (JS/TFJS)`:** Live sandbox to inject any differentiable TensorFlow.js expression using `rho`, `p`, `q`, `D` (squared distances), and `tf` (for example, `tf.mean(tf.square(D))`).

### Tab 3 — `Visuals`

- **Display & Overlays:** Toggle `Auto-Rotate View`, `Show Triangulation` (spherical Delaunay wireframe), `Solid Fill` (density-shaded faces), `Show k-NN` (edges to $k$ neighbors), `Link Radius` (edges shorter than a Euclidean threshold), and `⌖ Reset Camera View`.
- **Color Theme & Immersive (WebXR):** Switch light/dark themes or launch VR/AR sessions on supported headsets.

### Tab 4 — `Analysis`

- **Live Metrics:** High-precision readouts for `Spherical Entropy`, `Interaction`, `Total Fitness` (combined loss), and `Step`.
- **Statistics Overlay → `Stats Panel`:** Switch between `Density Histogram` and `Point-Pair Distance Matrix` (with `Matrix Ordering`: `None`, `Greedy Nearest-Neighbor`, `Spectral (Fiedler)`, `Density Sort`, `PCA Axis Sort`).
- **Export & Data:** `Copy Coordinates` (JSON array of `[x, y, z]` points) or `Export STL` (downloads a 3D-printable triangulated mesh).

### Tab 5 — `About`

Quick math summary, keyboard/pointer shortcuts (`Drag` orbit, `Scroll/Pinch` zoom, `Space` start/stop, `S`/`,` settings, `H` hide HUD, double-click any slider to reset), and links to the companion guide, demo videos, and glossary.

---

## 4. Gentle Math Behind the Curtain

You only need four short equations to understand the entire engine (see [algorithm-and-math.md](../algorithm-and-math.md) for the full code-grounded specification):

1. **Measure squared distances** between every pair of points $x_i, x_j \in \mathbb{R}^3$ using the [Gram matrix](../../../../glossary/index.html) $G_{ij} = x_i^\top x_j$:

   $$D_{ij} = \|x_i - x_j\|_2^2 = \|x_i\|_2^2 + \|x_j\|_2^2 - 2\, x_i^\top x_j$$

2. **Compute local crowdedness** $\rho_i$ by summing a Gaussian bell curve of width $\tau$ over all neighbors:

   $$\rho_i = \sum_{j=1}^{N} \exp\!\left(-\frac{D_{ij}}{\tau}\right)$$

   Points surrounded by close neighbors get a large $\rho_i$ (magenta); isolated points get a $\rho_i$ close to $1$ (cyan).

3. **Turn crowdedness into probabilities** $p_i$ that sum to $1$:

   $$p_i = \frac{\rho_i}{\sum_{m=1}^{N} \rho_m}$$

4. **Measure Shannon entropy** of the crowdedness distribution:

   $$H = -\sum_{i=1}^{N} p_i \ln p_i$$

Because $p$ has $N$ entries, information theory guarantees $0 \le H \le \ln N$. The ceiling $H = \ln N$ is achieved precisely when $p_1 = p_2 = \dots = p_N = 1/N$ — meaning every point has the exact same local density $\rho_i$. TensorFlow.js differentiates $H$ straight through the manifold projection map, sliding points along the curved surface without leaving it.

---

## 5. Five Hands-On Browser Labs

Each lab uses the **Predict → Observe → Explain** cycle. Open the live experiment in your browser and follow along.

### Lab 1 — Watching Uniformity Emerge on the Sphere

- **Setup:** Open `Settings → Simulation → Presets` and click **Geodesic Mesh** (`Sphere`, $N = 120$, $\tau = 0.35$, `Adam`, `Maximize Entropy`, `Show Triangulation` + `Solid Fill` on).
- **Predict:** What is the theoretical ceiling $\ln(120)$? As the points move, what should happen to the jagged triangles and the magenta hotspots?
- **Observe:** Press `Space` (or **▶ Start**) and let it run for ~150 steps. Watch the HUD entropy climb rapidly toward $\ln(120) \approx 4.787$, the magenta clusters dissolve, and the wireframe relax into a nearly uniform geodesic dome.
- **Explain:** Maximizing $H$ equalizes every point's Gaussian neighborhood density $\rho_i$. On a symmetric sphere, equal local density pushes points into nearly equilateral Voronoi/Delaunay cells.
- **Go Further:** Lower `Temp (τ)` from `0.35` to `0.10`, press **↺ Reset**, and restart. Notice how a narrower kernel only couples immediate neighbors, slowing global equalization and leaving subtle local defects.

### Lab 2 — Maximize, Minimize, and Dial-a-Target

- **Setup:** Select **Uniform Sphere** ($N = 50$, $\tau = 0.5$, `Adam`). In `Objective`, switch `Target Mode` to **Minimize Entropy (Cluster)**.
- **Predict:** If maximizing entropy spreads points evenly, will minimizing entropy collapse all 50 points into a single dot, or will it leave some points isolated?
- **Observe:** Press **▶ Start** and run ~200 steps. Watch the density color contrast sharpen: a dense magenta clump forms while a few lonely cyan outliers stay far away (or split into unequal clusters), and $H$ drops well below $\ln(50) \approx 3.912$.
- **Explain:** Entropy is minimized when the probability distribution $p_i$ is as *lopsided* as possible — some points having very high $\rho_i$ and others having very low $\rho_i \approx 1$. A single collapsed dot where all points sit on top of each other would actually give every point the *same* $\rho_i = N$, which has *maximum* entropy $\ln N$!
- **Go Further:** Switch `Target Mode` to **Match Target Entropy** and set `Target H*` to `3.60`. Watch the optimizer hold the cloud in a partial-clumping equilibrium right at $H \approx 3.60$. Then add a slight negative `Force` (`-0.5` on the slider) to see how $1/r^2$ repulsion competes with clustering.

### Lab 3 — Curvature & Topology Across Manifolds

- **Setup:** Click the **Torus Crystal** preset (`Torus`, $N = 80$, `Show k-NN` = `4`, slight repulsive `Force = -0.05`).
- **Predict:** On a torus, the outer equator has positive Gaussian curvature and lots of room, while the inner hole has negative curvature and is tightly pinched. Where will points be denser?
- **Observe:** Press **▶ Start** and orbit the torus by dragging the canvas. Watch the 4-neighbor links stitch into a clean ring-lattice wrapping the donut. Next, switch `Geometry` to **Hyperbolic (Saddle)** and **Cube (Surface)** (press **▶ Start** after each switch) and observe how points behave along the saddle's clipped boundary and the cube's sharp edges and corners.
- **Explain:** Because Euclidean distances are measured in ambient 3D space (not geodesic distance along the surface), points on opposite sides of a thin torus neck or across a cube corner feel each other *through* the interior, sculpting curvature-dependent packings.
- **Go Further:** Switch to **Spherical Shell** and drag `Inner Radius` from `0.95` down to `0.20` while running. Watch the single 2D skin thicken into concentric 3D layers.

### Lab 4 — Optimizer Fingerprinting on the Same Summit

- **Setup:** Choose `Geometry = Sphere`, $N = 50$, $\tau = 0.5$, `Learn Rate = 0.05`, `Target Mode = Maximize Entropy`, `Force = 0.0`, and enable `Show Triangulation` (`Visuals` tab).
- **Predict:** Both `Adam` and `L-BFGS` minimize the exact same loss $-H(X)$ with the exact same ceiling $\ln(50) \approx 3.9120$. Will they produce identical point clouds?
- **Observe:** Run `Adam` for ~250 steps and note both the final entropy $H$ and the visual regularity of the mesh. Now switch `Optimizer` to `L-BFGS`, press **↺ Reset**, and run ~250 steps. Compare the final $H$ values and the visual textures of the two triangulations.
- **Explain:** Both optimizers reach $H \approx 3.9120$, yet `Adam` (diagonal adaptive momentum) and `L-BFGS` (low-rank curvature approximation) follow different trajectories across the high-dimensional plateau of tied optima, landing at distinct solutions with the same entropy.
- **Go Further:** Repeat the comparison on `Torus (Surface)` with $N = 80$ and `Learn Rate = 0.03`. Notice how `L-BFGS` can snap rapidly into crisp rings (or oscillate if `Learn Rate` is pushed too high without a line search).

### Lab 5 — Spectral Cluster X-Ray & Custom Potentials

- **Setup:** Click the **Cluster Matrix** preset (`Spherical Shell`, `Inner Radius = 0.55`, $N = 60$, `Minimize Entropy`, `Stats Panel = Point-Pair Distance Matrix`, `Matrix Ordering = Spectral (Fiedler)`).
- **Predict:** Why does an unordered distance matrix look like random static, and what pattern should appear once rows and columns are sorted by the graph Laplacian's Fiedler vector?
- **Observe:** Press **▶ Start** and run ~200 steps. In `Analysis → Matrix Ordering`, toggle between `None (Original)`, `Spectral (Fiedler)`, and `Greedy Nearest-Neighbor`. Watch the scattered cyan pixels snap into crisp cyan diagonal blocks corresponding to spatial clusters.
- **Explain:** The Fiedler vector (the second-smallest eigenvector of the affinity graph Laplacian $L = D - W$) embeds tightly connected clusters to nearby 1D coordinates, grouping short pairwise distances along the matrix diagonal.
- **Go Further:** Switch `Target Mode` to `Neutral (No Entropy Force)`, open `Objective → Custom Potential (JS / TFJS)`, and paste `tf.mean(tf.square(tf.sub(D, 1.5)))` into `Add to Loss`. Press **↺ Reset** and **▶ Start** — you just invented a custom potential that tries to place every pair of points at squared distance $1.5$!

---

## 6. Where to Go Next

- **Full Mathematical & Code Specification:** [algorithm-and-math.md](../algorithm-and-math.md) — exact TensorFlow.js equations, all 12 manifold projection formulas, optimizer internals, and discrepancy audit.
- **Narrated Video Walkthroughs:** [5-Episode Demo Series](../../demo/series/index.html) — guided video tours of spherical entropy, curved manifolds, forces/custom potentials, optimizer fingerprinting, and distance-matrix ordering.
- **Terminology Reference:** [Mathematical Glossary](../../../../glossary/index.html) — interactive definitions for manifolds, Shannon entropy, Gram matrices, Delaunay triangulation, and spectral graph theory.
