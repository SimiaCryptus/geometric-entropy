# Geometric Entropy Lab — Algorithm & Mathematical Specification

This document provides the code-grounded mathematical formulation, algorithmic pseudocode, complete parameter mapping, complexity/stability analysis, and prose-vs.-code discrepancy audit for the **Geometric Entropy Lab** (`Math/experiments/geometric-entropy/`).

All equations and behaviors below are verified directly against:

- `js/experiments-geometric-entropy-index.js` — manifold projections, kernel density entropy, composite loss, TensorFlow.js training loop, spherical Delaunay triangulation, 2D/3D canvas rendering, and distance-matrix permutations.
- `js/optimizer-adam.js` — TensorFlow.js Adam wrapper (`OptimizerAdam`).
- `js/optimizer-lbfgs.js` — Limited-memory BFGS (`OptimizerLbfgs`).
- `js/optimizer-qqn.js` — Quasi-Newton Quadratic optimizer (`OptimizerQQN`).
- `js/webxr.js` — WebGL/WebXR point-cloud and triangulation renderer (`WebXRViewer`).

---

## 1. Mathematical Formulation

### 1.1 Motivation: Continuous Analogue of the Erdős Distinct-Distance Problem

In combinatorial geometry, the classical Erdős distinct-distance problem asks for the minimum number of distinct Euclidean distances determined by $N$ points in $\mathbb{R}^d$. Rather than counting discrete distance multiplicities, **Geometric Entropy Lab** formulates a smooth, differentiable variational problem on a 3D manifold $\mathcal{M} \subset \mathbb{R}^3$:

Given $N$ points $X = [x_1, \dots, x_N]^\top \in \mathbb{R}^{N \times 3}$ constrained to $x_i \in \mathcal{M}$, each point is assigned a Gaussian kernel density estimate $\rho_i$ from its pairwise squared Euclidean distances to other points. Normalizing $\rho$ into a probability vector $p \in \Delta^{N-1}$ yields a Shannon entropy $H(X) \in [0, \ln N]$ that measures the uniformity of local neighborhood crowdedness across the point cloud.

### 1.2 Pairwise Squared Distances via the Gram Matrix

Implemented in `computeEntropy(points, temperature, kNearest)` (`js/experiments-geometric-entropy-index.js`, lines 402–442).

Let $X \in \mathbb{R}^{N \times 3}$ denote the projected point coordinates, $G = X X^\top \in \mathbb{R}^{N \times N}$ the Gram matrix of inner products $G_{ij} = x_i^\top x_j$, and $r_i = \|x_i\|_2^2$. The pairwise squared Euclidean distance matrix $D \in \mathbb{R}^{N \times N}$ is computed via the Gram identity:

$$D_{ij} = \|x_i - x_j\|_2^2 = r_i + r_j - 2 G_{ij}$$

In TensorFlow.js:

```js
const r = tf.sum(tf.square(points), 1, true);
const distSq = tf.add(
  tf.sub(r, tf.mul(2, tf.matMul(points, points, false, true))),
  tf.transpose(r)
);
```

On the unit sphere $S^2$ ($\|x_i\|_2 = 1$), $r_i = r_j = 1$, so $D_{ij} = 2 - 2 G_{ij}$.

### 1.3 Optional $k$-Nearest-Neighbor Masking

When `calcNeighbors` ($k$) satisfies $0 < k < N$, the kernel and pairwise interaction terms are restricted to each point's $k$ nearest Euclidean neighbors (plus itself):

1. Compute $-D_{ij}$ and apply `tf.topk(tf.stopGradient(-D), k + 1)` row-wise. Because `topk` selection indices are non-differentiable, gradients are stopped through the threshold selection while remaining active through the selected $D_{ij}$ entries.
2. Let $\theta_i$ be the $(k+1)$-th largest entry of row $i$ of $-D$ (i.e., the negative squared distance to the $k$-th nearest distinct neighbor). Define the binary mask:

$$M_{ij} = \mathbb{1}\!\left[-D_{ij} \ge \theta_i\right]$$

3. Construct the masked distance matrix:

$$D^{\text{eff}}_{ij} = \begin{cases} D_{ij} & \text{if } M_{ij} = 1, \\ 10^9 & \text{if } M_{ij} = 0. \end{cases}$$

When $k = 0$ (default, global scope), $D^{\text{eff}} = D$ and $M$ is `null`.

### 1.4 Gaussian Kernel Density & Shannon Entropy

With kernel temperature (bandwidth) $\tau > 0$:

$$K_{ij} = \exp\!\left(-\frac{D^{\text{eff}}_{ij}}{\tau}\right)$$

The local kernel density $\rho_i$ of point $i$ is the row sum (including the self-term $K_{ii} = \exp(0) = 1$):

$$\rho_i = \sum_{j=1}^{N} K_{ij} \ge 1$$

Normalizing across all $N$ points defines a discrete probability distribution $p \in \Delta^{N-1}$:

$$p_i = \frac{\rho_i}{\sum_{m=1}^{N} \rho_m}$$

The **Geometric (Spherical) Shannon Entropy** is:

$$H(X) = -\sum_{i=1}^{N} p_i \ln\!\left(p_i + \varepsilon\right), \qquad \varepsilon = 10^{-12}$$

#### Upper Bound & Degeneracy ("Optimizer Fingerprinting")

By Gibbs' inequality,

$$0 \le H(X) \le \ln N$$

with equality $H(X) = \ln N$ (up to the $\varepsilon = 10^{-12}$ floor) if and only if $p_i = 1/N$ for all $i$, i.e., **every point experiences the exact same local kernel density**:

$$\rho_1 = \rho_2 = \dots = \rho_N$$

Because this is $N - 1$ scalar equality constraints on $d_{\mathcal{M}} N$ degrees of freedom (e.g., $2N$ coordinates on a 2D surface $\mathcal{M}$), the maximizing set $\{X \in \mathcal{M}^N : H(X) = \ln N\}$ is typically a high-dimensional manifold of solutions rather than an isolated global optimum. Consequently, different optimizers and step dynamics converge to visibly distinct geometric arrangements that all share the identical entropy ceiling $\ln N$.

### 1.5 Composite Loss Objective

Implemented in `trainStep` → `lossFunction` (`js/experiments-geometric-entropy-index.js`, lines 450–521).

$$\mathcal{L}(X) = \mathcal{L}_{\text{ent}}(X) + \mathcal{L}_{\text{int}}(X) + \mathcal{L}_{\text{custom}}(X)$$

#### Entropy Term $\mathcal{L}_{\text{ent}}$

Controlled by `targetMode` (`opt-target`):

| `targetMode` | UI Label | $\mathcal{L}_{\text{ent}}(X)$ | Effect |
| --- | --- | --- | --- |
| `maximize` | Maximize Entropy (Spread) | $-H(X)$ | Equalizes $\rho_i$, spreading points over $\mathcal{M}$ |
| `minimize` | Minimize Entropy (Cluster) | $+H(X)$ | Concentrates density contrast, creating clusters/outliers |
| `target` | Match Target Entropy | $(H(X) - H^*)^2$ | Steers $H(X)$ toward user target `targetVal` ($H^*$) |
| `neutral` | Neutral (No Entropy Force) | $0$ | Disables entropy gradient; only force / custom terms act |

#### Pairwise Interaction Force $\mathcal{L}_{\text{int}}$

The UI slider `param-force` ($v \in [-4, 4]$) maps logarithmically to the effective interaction weight $f = \text{state.params.interaction}$ (`js/experiments-geometric-entropy-index.js`, lines 1636–1658):

$$f(v) = \operatorname{sign}(v)\cdot\left(10^{|v|} - 1\right)\cdot 0.01 \in [-99.99,\; +99.99]$$

Let $\widetilde{M}_{ij} = (1 - \delta_{ij})\, M_{ij}$ (off-diagonal mask, further intersected with the $k$-NN mask $M_{ij}$ when $k > 0$). Whenever $|f| > 10^{-5}$:

- **Repulsion ($f < 0$):**

$$\mathcal{L}_{\text{int}}(X) = |f|\cdot \frac{1}{N^2}\sum_{i=1}^{N}\sum_{j=1}^{N} \frac{\widetilde{M}_{ij}}{D_{ij} + 10^{-3}}$$

- **Attraction ($f > 0$):**

$$\mathcal{L}_{\text{int}}(X) = f\cdot \frac{1}{N^2}\sum_{i=1}^{N}\sum_{j=1}^{N} \widetilde{M}_{ij}\, D_{ij}$$

#### Custom Potential $\mathcal{L}_{\text{custom}}$

When `customFormula` (`param-custom`) is non-empty, it is compiled once via `new Function('rho', 'p', 'q', 'D', 'tf', 'return ' + customFormula)` and evaluated with:

- `rho`: density tensor $\rho$ of shape `[N]`
- `p`: expanded points `projected.expandDims(1)` of shape `[N, 1, 3]`
- `q`: expanded points `projected.expandDims(0)` of shape `[1, N, 3]`
- `D`: squared distance matrix $D$ of shape `[N, N]`
- `tf`: global TensorFlow.js namespace

If the result is a `tf.Tensor`, `tf.sum(res)` is added to $\mathcal{L}$; if it is a JavaScript `number`, it is added directly. Runtime errors inside the user formula are silently caught.

---

## 2. Manifold Projection Constraints

Implemented in `projectToGeometry(points, type, params, applyStlConstraint)` (`js/experiments-geometric-entropy-index.js`, lines 291–396). Every point $p = (x, y, z) \in \mathbb{R}^3$ is projected onto the chosen manifold $\mathcal{M}$ with stabilizing offset $\epsilon = 10^{-8}$ in denominators. Let $r_{\text{in}} = \text{innerRadius} \in [0, 0.99]$.

| `geometry` | UI Label | Projection Map $\Pi_{\mathcal{M}}(x, y, z)$ | Differentiable in TFJS? |
| --- | --- | --- | --- |
| `sphere` | Sphere (Surface) | $p / \|p\|_2$ | Yes |
| `shell` | Spherical Shell | $p \cdot \frac{\operatorname{clip}(\|p\|_2,\, r_{\text{in}},\, 1)}{\|p\|_2 + \epsilon}$ | Yes |
| `cube` | Cube (Surface) | $p / (\|p\|_\infty + \epsilon)$ where $\|p\|_\infty = \max(\|x\|, \|y\|, \|z\|)$ | Yes (piecewise) |
| `cube-shell` | Cube Shell | $p \cdot \frac{\operatorname{clip}(\|p\|_\infty,\, r_{\text{in}},\, 1)}{\|p\|_\infty + \epsilon}$ | Yes (piecewise) |
| `plane` | Plane (Square) | $(\operatorname{clip}(x, -1, 1),\; \operatorname{clip}(y, -1, 1),\; 0)$ | Yes (piecewise) |
| `cylinder` | Cylinder | $\left(\frac{x}{\sqrt{x^2+z^2}+\epsilon},\; \operatorname{clip}(y, -1, 1),\; \frac{z}{\sqrt{x^2+z^2}+\epsilon}\right)$ | Yes (piecewise) |
| `torus` | Torus (Surface) | Let $c = R \frac{(x,y,0)}{\sqrt{x^2+y^2}+\epsilon}$, $d = p - c$; return $c + r \frac{d}{\|d\|_2 + \epsilon}$ | Yes |
| `torus-shell` | Torus Shell | Same $c, d$; return $c + \operatorname{clip}(\|d\|_2, r\cdot r_{\text{in}}, r)\frac{d}{\|d\|_2 + \epsilon}$ | Yes (piecewise) |
| `cone` | Cone (Surface) | $y' = \operatorname{clip}(y, -1, 1)$, $R(y') = \frac{1}{2}(1 - y')$, $(x', z') = \frac{R(y')}{\sqrt{x^2+z^2}+\epsilon}(x, z)$ | Yes (piecewise) |
| `cone-shell` | Cone Shell | Same $y', R(y')$; clamp radial distance to $[r_{\text{in}} R(y'),\, R(y')]$ | Yes (piecewise) |
| `saddle` | Hyperbolic (Saddle) | $x' = \operatorname{clip}(x, -0.8, 0.8)$, $y' = \operatorname{clip}(y, -0.8, 0.8)$, $z' = x'^2 - y'^2$ | Yes (piecewise) |
| `custom-stl` | Custom STL (Upload) | Brute-force closest point on triangle mesh (`closestPointTriangle` / `projectPointsToStl`); if $r_{\text{in}} < 0.98$, radially clamps distance to origin into $[r_{\text{in}}\|c\|_2, \|c\|_2]$ | **No** (CPU post-step only) |

For `custom-stl`, `parseStl(buffer)` (lines 141–218) supports both Binary and ASCII STL files, auto-centers the bounding box at the origin, and scales the largest bounding-box extent to `2.0` (so coordinates fit in $[-1, 1]^3$).

---

## 3. TensorFlow.js Automatic Differentiation & Optimizers

### 3.1 Differentiable Projection + Hard Re-Projection Loop

In each call to `trainStep` (`js/experiments-geometric-entropy-index.js`, lines 444–560):

1. Inside `lossFunction()`, points are passed through `projectToGeometry(state.points, geometry, params, false)`. For all 11 analytic manifolds, TensorFlow.js records the projection ops on the tape and applies the chain rule automatically:

   $$\nabla_X \mathcal{L}\big(\Pi_{\mathcal{M}}(X)\big) = \left(\frac{\partial \Pi_{\mathcal{M}}}{\partial X}\right)^\top \nabla_{\Pi}\mathcal{L}$$

   This projects the gradient onto the tangent space of $\mathcal{M}$ automatically.
2. The active optimizer updates `state.points` in ambient $\mathbb{R}^{N \times 3}$.
3. A hard post-step projection `state.points.assign(projectToGeometry(state.points, geometry, params, true))` snaps points back onto $\mathcal{M}$ (and enforces the CPU mesh constraint for `custom-stl`).
4. Metrics (`entropy`, `densities`, `interaction`) are re-evaluated on the post-projection points; `loss` records the pre-update value returned by `computeGradients`.

```mermaid
flowchart LR
    A["state.points (tf.Variable [N,3])"] --> B["projectToGeometry(..., applyStl=false)"]
    B --> C["computeEntropy (Gram -> D -> Gaussian KDE -> H)"]
    C --> D["Composite Loss (Entropy + Force + Custom)"]
    D --> E["computeGradients (TFJS Autodiff)"]
    E --> F["optimizer.applyGradients (Adam / L-BFGS / QQN)"]
    F --> G["Hard Re-Projection (applyStl=true)"]
    G --> H["state.points.assign & Update Metrics"]
    H --> A
```

### 3.2 Optimizer Implementations

Three optimizers are selectable via `optimizerType` (`opt-optimizer`):

1. **Adam (`OptimizerAdam`, `js/optimizer-adam.js`)**
   - Thin wrapper around `tf.train.adam(lr)` (TFJS defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-7}$).
   - Changing `lr` re-instantiates `tf.train.adam(lr)`, resetting first/second moment buffers.

2. **L-BFGS (`OptimizerLbfgs`, `js/optimizer-lbfgs.js`)**
   - Flattens trainable variables into $x_t \in \mathbb{R}^{3N}$ and gradients into $g_t \in \mathbb{R}^{3N}$.
   - Maintains a ring buffer of at most $m = 10$ curvature pairs $(s_k, y_k, \rho_k)$ where $s_k = x_t - x_{t-1}$, $y_k = g_t - g_{t-1}$, $\rho_k = 1 / (y_k^\top s_k)$, pushed only when $y_k^\top s_k > 10^{-8}$.
   - Runs standard two-loop L-BFGS recursion with initial inverse-Hessian scaling $\gamma = (s_{\text{last}}^\top y_{\text{last}}) / (y_{\text{last}}^\top y_{\text{last}})$ to obtain $r \approx H_t g_t$.
   - Applies a fixed-step update $x_{t+1} = x_t - \eta\, r$ (where $\eta = \text{lr}$, no line search).

3. **QQN — Quasi-Newton Quadratic (`OptimizerQQN`, `js/optimizer-qqn.js`)**
   - Computes the same two-loop L-BFGS descent vector $d_{\text{lbfgs}} = -\eta r$ (history $m = 10$, curvature guard $10^{-8}$) and steepest-descent vector $d_{\text{sd}} = -\eta g_t$.
   - Defines a quadratic curve parameterized by $t \in [0, 1]$ blending steepest descent and L-BFGS:

     $$\Delta x(t) = t(1 - t)\, d_{\text{sd}} + t^2\, d_{\text{lbfgs}}$$

   - When a `lossFunction` callback is supplied to `applyGradients(grads, lossFunction)`, runs 10 iterations of golden-section search on $[0, 1]$ to pick $t^*$. When `lossFunction` is omitted, defaults to $t^* = 1.0$ (see Section 7 Discrepancy Audit).

---

## 4. Visualization, Triangulation & Matrix Analysis

### 4.1 3D Projection & Point Rendering

Implemented in `project3D` and `draw` (`js/experiments-geometric-entropy-index.js`, lines 576–841):

- Rotates each point around $Y$ (`rotation.y`) then $X$ (`rotation.x`), followed by perspective projection $p = 4 / (4 - z_2)$.
- Painter's algorithm sorts points by $z_2$ ascending.
- Point color encodes normalized density $\hat{\rho}_i = (\rho_i - \rho_{\min}) / (\rho_{\max} - \rho_{\min} + 10^{-4})$ linearly from **Cyan** `rgb(0, 210, 255)` ($\hat{\rho}_i = 0$, isolated) to **Magenta** `rgb(255, 0, 255)` ($\hat{\rho}_i = 1$, clustered). Point radius scales as $3 p + 2\hat{\rho}_i$.

### 4.2 Spherical Delaunay Triangulation & STL Export

Implemented in `getTriangles(pointsArr)` (lines 602–623):

- Converts each 3D point $(x, y, z)$ to spherical geographic coordinates $(\lambda, \phi)$ in degrees:

  $$\phi = \arcsin\!\left(\operatorname{clip}\!\left(\frac{z}{\|p\|_2}, -1, 1\right)\right)\frac{180}{\pi}, \qquad \lambda = \operatorname{atan2}(y, x)\frac{180}{\pi}$$

- Computes the spherical Delaunay triangulation via `d3.geoDelaunay(pointsLonLat)` (`d3-geo-voronoi@2`), returning index triples `[i, j, k]`.
- Used for:
  1. Canvas wireframe (`Show Triangulation`) and density-shaded faces (`Solid Fill`), depth-sorted by triangle centroid $z$.
  2. WebXR line overlay (`js/webxr.js`, only when `geometry === 'sphere'`).
  3. ASCII STL mesh export (`btn-stl`, lines 1392–1439), computing outward face normals via $(v_2 - v_1) \times (v_3 - v_1)$.

### 4.3 Density Histogram & Point-Pair Distance Matrix

Rendered in the right-hand (or bottom, on narrow portrait screens) chart panel:

- **Density Histogram** (`drawDensityHistogram`, lines 843–889): 20 equal-width bins across $[\rho_{\min}, \rho_{\max} + 10^{-4}]$.
- **Point-Pair Distance Matrix** (`drawDistanceMatrix`, lines 1081–1176): displays the first $\min(N, 64)$ points colored linearly from Cyan (minimum off-diagonal distance) to Magenta (maximum off-diagonal distance), reordered by `computeMatrixPermutation` (lines 898–1079):
  - `none`: original index order $0, 1, \dots, N-1$.
  - `greedy-nn`: greedy nearest-neighbor path starting from point `0`.
  - `density`: sorted ascending by $\rho_i$.
  - `pca`: 30 iterations of power iteration on the $3 \times 3$ covariance matrix to extract the principal axis, then sorted by scalar projection.
  - `spectral`: Fiedler vector of the Gaussian-affinity graph Laplacian $L = D_{\text{deg}} - W$, with $W_{ij} = \exp(-d_{ij}^2 / (2\sigma^2))$ where $\sigma$ is the mean nearest-neighbor distance. Approximated via 100 steps of shifted power iteration on $(\text{shift}\cdot I - L)$ with $\text{shift} = 2\max_i (D_{\text{deg}})_{ii} + 10^{-6}$ and constant-vector deflation at each step.

---

## 5. Complete Symbol & Parameter Table

All defaults match `state` and `CONFIG_SCHEMA` in `js/experiments-geometric-entropy-index.js` (lines 15–49, 1755–1839) and `index.html`.

| Symbol | Code Key / URL Key | UI Tab → Label | Default | Valid Range / Options | Meaning |
| --- | --- | --- | --- | --- | --- |
| $\mathcal{M}$ | `params.geometry` / `geo` | Simulation → Geometry | `sphere` | 12 manifolds (see §2) | Manifold projection constraint |
| $r_{\text{in}}$ | `params.innerRadius` / `ir` | Simulation → Inner Radius | `0.7` | `[0, 0.99]` | Inner radius fraction for shell manifolds |
| $R$ | `params.torusR` / `tR` | Simulation → Torus Major (R) | `0.8` | `[0.1, 2.0]` | Major radius of torus / torus-shell |
| $r$ | `params.torusr` / `tr` | Simulation → Torus Minor (r) | `0.3` | `[0.05, 1.0]` | Tube radius of torus / torus-shell |
| $N$ | `params.n` / `n` | Simulation → Points (N) | `50` | `[2, 5000]` (int) | Number of points optimized on $\mathcal{M}$ |
| — | `params.optimizerType` / `opt` | Simulation → Optimizer | `adam` | `adam`, `qqn`, `lbfgs` | Gradient optimization algorithm |
| $\tau$ | `params.tau` / `tau` | Simulation → Temp ($\tau$) | `0.5` | UI `[0.1, 2.0]`, schema `[0.01, 10.0]` | Gaussian kernel temperature (bandwidth) |
| $\eta$ | `params.lr` / `lr` | Simulation → Learn Rate | `0.05` | UI `[0.001, 0.2]`, schema `[0.0001, 2.0]` | Optimizer step size |
| $k_{\text{calc}}$ | `params.calcNeighbors` / `cknn` | Simulation → Calc k-NN | `0` | `[0, N-1]` (`0` = all) | Neighborhood cutoff for KDE & interaction |
| — | `params.targetMode` / `mode` | Objective → Target Mode | `maximize` | `maximize`, `minimize`, `target`, `neutral` | Entropy optimization objective |
| $H^*$ | `params.targetVal` / `tval` | Objective → Target $H^*$ | `3.0` | `[0, 10]` | Desired Shannon entropy in `target` mode |
| $f$ | `params.interaction` / `force` | Objective → Force | `0.0` | Slider `[-4, 4]` → `[-99.99, 99.99]` | Pairwise repel ($f<0$) / attract ($f>0$) weight |
| $\mathcal{L}_{\text{custom}}$ | `params.customFormula` / `expr` | Objective → Add to Loss (JS/TFJS) | `""` | JS expression string | Custom differentiable potential term |
| — | `autoRotate` / `arot` | Visuals → Auto-Rotate View | `true` | boolean | Slowly increments `rotation.y += 0.002` per frame |
| — | `showTriangulation` / `tri` | Visuals → Show Triangulation | `false` | boolean | Spherical Delaunay wireframe overlay |
| — | `showSolidFill` / `fill` | Visuals → Solid Fill | `false` | boolean | Density-shaded Delaunay triangles |
| $k_{\text{vis}}$ | `neighbors` / `knn` | Visuals → Show k-NN | `0` | `[0, N-1]` | Draw edges to $k$ neighbors per point |
| $r_{\text{link}}$ | `neighborRadius` / `nrad` | Visuals → Link Radius | `0.0` | UI `[0, 2.0]`, schema `[0, 4.0]` | Draw edges for Euclidean pairs with $d < r_{\text{link}}$ |
| — | `statsMode` / `stats` | Analysis → Stats Panel | `histogram` | `histogram`, `matrix` | Right-side chart mode |
| — | `matrixPerm` / `perm` | Analysis → Matrix Ordering | `none` | `none`, `greedy-nn`, `spectral`, `density`, `pca` | Row/column permutation for distance matrix |
| — | `camera` | Canvas drag / scroll | `{rotX:0, rotY:0, zoom:1}` | `zoom ∈ [0.1, 5.0]` | 3D camera orbit and zoom |

---

## 6. Algorithm Pseudocode & Complexity

### 6.1 Per-Frame Update Loop (`animate` & `trainStep`)

```text
function INIT():
    X ← projectToGeometry(Normal(0, 1, shape=[N, 3]), geometry, params, true)
    optimizer ← createOptimizer(optimizerType, lr)
    step ← 0

function ANIMATE_FRAME():
    if isTraining:
        repeat 2 times:
            TRAIN_STEP()
    if autoRotate and not isDragging:
        rotation.y ← rotation.y + 0.002
    DRAW(X, densities, statsMode, matrixPerm)
    UPDATE_UI(entropy, interaction, loss, step)

function TRAIN_STEP():
    (loss, grads) ← optimizer.computeGradients(() => {
        P ← projectToGeometry(X, geometry, params, applyStl=false)
        D ← rowNormSq(P) - 2 * (P @ P^T) + rowNormSq(P)^T
        (D_eff, M) ← applyTopKMask(D, calcNeighbors)     // stopGradient on topk
        K ← exp(-D_eff / tau)
        rho ← rowSum(K)
        p ← rho / sum(rho)
        H ← -sum(p * log(p + 1e-12))
        L ← entropyLoss(H, targetMode, targetVal)
          + interactionLoss(D, M, interaction)
          + customLoss(rho, P, D, customFormula)
        return L
    })
    optimizer.applyGradients(grads)
    X ← projectToGeometry(X, geometry, params, applyStl=true)
    recomputeMetrics(X)
    step ← step + 1
```

### 6.2 Computational Complexity (Per Step / Frame)

- **Forward & backward entropy pass:** $O(N^2)$ time and $O(N^2)$ memory (dominated by the $N \times N$ Gram/distance matrix `tf.matMul` and elementwise kernel ops). Two training steps execute per animation frame (`for (let i = 0; i < 2; i++) trainStep()`).
- **$k$-NN masking (`calcNeighbors > 0`):** $O(N^2 \log k)$ row-wise `tf.topk`.
- **Custom STL projection:** $O(N \cdot T)$ on CPU per step, where $T$ is the number of triangles in the uploaded mesh (no spatial acceleration structure).
- **Spherical Delaunay triangulation (when enabled):** $O(N \log N)$ on CPU per frame via `d3.geoDelaunay`.
- **Distance matrix & permutations (when `statsMode === 'matrix'`):** capped at $M = \min(N, 64)$, so $O(M^2)$ per frame (100 iterations of $O(M^2)$ matrix-vector products in `spectral` mode).

### 6.3 Numerical Stability & Determinism Notes

- **Singularities at the origin:** `sphere` divides by `tf.norm(points, 'euclidean', 1, true)` without an additive epsilon, whereas `shell`, `cube`, `cylinder`, `torus`, and `cone` add `1e-8`. Because `resetPoints` draws from `tf.randomNormal([N, 3])`, exact zeros occur with probability 0, though `sphere` could produce `NaN` if a point ever landed identically at $(0, 0, 0)$.
- **Entropy log guard:** `tf.log(tf.add(probs, 1e-12))` prevents $\ln(0)$ underflow when `minimize` mode drives some $p_i \to 0$.
- **Repulsion singularity guard:** `1 / (distSq + 0.001)` caps the maximum pairwise repulsive potential at $1000$ when two points coincide.
- **L-BFGS / QQN stability:** Curvature pairs are skipped if $y^\top s \le 10^{-8}$. However, because there is no line search active in `trainStep` (see §7), large learning rates (`lr > 0.1`) or stiff repulsive forces can cause L-BFGS / QQN to overshoot and oscillate, especially on manifolds with sharp creases (`cube`, `cone`, `plane`, `saddle`).
- **Randomness & Determinism:** `resetPoints()` uses unseeded `tf.randomNormal([N, 3])`, so each Reset produces a fresh random initial configuration. All subsequent optimization steps are deterministic given the initial tensor (up to WebGL floating-point non-associativity).

---

## 7. Discrepancy Audit (Prose / UI vs. Code)

The following implementation details differ subtly from shorthand descriptions in the UI or informal prose and are documented here for full transparency:

1. **About-tab formula (`exp(G / τ)`) vs. actual kernel (`exp(-D / τ)`):**
   - `index.html` (`#panel-about`) displays `G = X · Xᵀ`, `ρ = Σ exp(G / τ)`.
   - `computeEntropy` (`js/experiments-geometric-entropy-index.js`, lines 407–427) actually computes squared Euclidean distance $D_{ij} = \|x_i - x_j\|_2^2$ via the Gram identity and evaluates $K_{ij} = \exp(-D_{ij}/\tau)$ so the objective generalizes cleanly to non-spherical manifolds. On the unit sphere, $D_{ij} = 2 - 2 G_{ij}$, which equals $\exp(2 G_{ij}/\tau)$ up to a constant factor $e^{-2/\tau}$ that cancels upon normalization — an effective temperature rescaling by a factor of $2$.
2. **QQN line search is bypassed in `trainStep`:**
   - `OptimizerQQN.applyGradients(grads, lossFunction)` (`js/optimizer-qqn.js`, line 29) implements a 10-step golden-section line search along $\Delta x(t) = t(1-t)d_{\text{sd}} + t^2 d_{\text{lbfgs}}$ when `lossFunction` is provided, and defaults to `bestT = 1.0` otherwise.
   - `trainStep` (`js/experiments-geometric-entropy-index.js`, line 529) calls `state.optimizer.applyGradients(grads)` without passing `lossFunction`. As a result, `QQN` currently executes at $t = 1.0$ (pure L-BFGS step), matching `OptimizerLbfgs` behavior.
3. **Visual `Show k-NN` uses inner product rather than Euclidean distance:**
   - `Calc k-NN` (`computeEntropy`, lines 416–420) selects neighbors by smallest squared Euclidean distance (`-distSq`).
   - Visual `Show k-NN` (`draw`, lines 789–791) ranks neighbors by largest dot product `xi*xj + yi*yj + zi*zj`. On the unit sphere this is identical to Euclidean nearest neighbors, but on non-spherical geometries (torus, cube, plane, saddle, shells) outer/high-radius points can be favored over geometrically closer interior points.
4. **Repulsion comment vs. formula:**
   - The inline comment at line 473 says `Repel: Minimize 1/distance`, while the code computes `1.0 / (distSq + 0.001)` ($1 / (r^2 + 10^{-3})$), which matches the UI label `Repel (1/r²)`.
5. **Custom STL gradients are unconstrained:**
   - Inside `lossFunction`, `projectToGeometry` is called with `applyStlConstraint = false` (line 451), so `custom-stl` computes unconstrained $\mathbb{R}^3$ gradients and relies purely on post-step hard projection (`applyStlConstraint = true`, line 532) to keep points on the uploaded mesh.
6. **STL Export uses spherical Delaunay triangulation:**
   - `btn-stl` (lines 1392–1439) triangulates points via `getTriangles(pointsArr)` (`d3.geoDelaunay` on spherical $(\lambda, \phi)$ coordinates). This produces watertight meshes for star-shaped surfaces around the origin (like `sphere` and `cube`), but can produce self-intersecting or stretched triangles on non-star-shaped manifolds such as `torus` or `plane`.
