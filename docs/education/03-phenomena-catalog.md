# Phenomena Catalog — Geometric Entropy Lab

This field guide catalogs six empirically verified phenomena (`P1`–`P6`) on curved 3D manifolds under differentiable Gaussian-kernel Shannon entropy optimization.

---

## P1 — Density Equalization on the Unit Sphere

- **Recipe:** `R1-uniform-sphere-adam` — [Open live in simulator](../../index.html?preset=default&autoplay=1#geo=sphere&n=50&opt=adam&tau=0.5&lr=0.05&mode=maximize)
- **Visual signature:** Magenta hotspots dissolve into evenly colored cyan-blue points across `S²` while the density histogram collapses into a single narrow spike.
- **CLI measurements (`120` steps):** `H: 3.9043 → 3.9120` (`ln 50`), `stdRho: 0.8314 → 0.0032` (`260×` reduction).
- **Why it happens:** Shannon entropy `H = -Σ p_i ln p_i` attains its unique global maximum `ln N` whenever `p_i = 1/N`, forcing every point's Gaussian neighborhood density `ρ_i` to equalize.

---

## P2 — Self-Organized Geodesic Delaunay Dome

- **Recipe:** `R2-geodesic-mesh-120` — [Open live in simulator](../../index.html?preset=geodesic-mesh&autoplay=1#geo=sphere&n=120&tau=0.35&tri=1&fill=1)
- **Visual signature:** Jagged initial triangles relax smoothly into a nearly equilateral spherical Delaunay mesh with uniform face shading.
- **CLI measurements (`120` steps):** `H: 4.7729 → 4.7875` (`ln 120`), `stdRho: 1.9421 → 0.0085`.
- **Why it happens:** Equalizing `ρ_i` with `τ = 0.35` spreads `120` vertices uniformly over the sphere, maximizing Voronoi cell regularity.

---

## P3 — Repulsion-Stabilized Torus Crystal

- **Recipe:** `R3-torus-crystal-qqn` — [Open live in simulator](../../index.html?preset=torus-crystal&autoplay=1#geo=torus&tR=0.85&tr=0.32&n=80&opt=qqn&force=-0.05&knn=4)
- **Visual signature:** 4-nearest-neighbor links stitch into a crisp ring-lattice wrapping the donut surface without overlapping pairs.
- **CLI measurements (`120` steps):** `H = 4.3818 / 4.3820` (`99.994%`), `minPairDistFinal = 0.3027` (compared to `< 0.01` under pure entropy maximization).
- **Why it happens:** Adding mild `1/r²` repulsion (`force = -0.05`) breaks the tied-density degeneracy of pure entropy maximization, enforcing hard pairwise spacing across both positive and negative Gaussian curvature zones of the torus.

---

## P4 — Entropy Minimization & Spectral Cluster X-Ray

- **Recipe:** `R4-spectral-clusters-shell` — [Open live in simulator](../../index.html?preset=spectral-clusters&autoplay=1#geo=shell&inner=0.55&n=60&mode=minimize&stats=matrix&perm=spectral&knn=3)
- **Visual signature:** Dense magenta knots form opposite isolated cyan outliers; in the Fiedler-sorted distance matrix, scattered pixels snap into bright cyan diagonal blocks.
- **CLI measurements (`120` steps):** `H: 4.0823 → 3.7851`, `stdRho: 1.1917 → 13.5617` (`11.4×` contrast amplification).
- **Why it happens:** Minimizing `H` maximizes inequality in `p_i` (a single collapsed dot would have equal `ρ_i = N` and *maximum* entropy!), driving bimodal cluster-vs.-outlier separation.

---

## P5 — Controlled Target-Entropy Equilibrium

- **Recipe:** `R5-target-entropy-lock` — [Open live in simulator](../../index.html?preset=default&autoplay=1#geo=sphere&n=50&mode=target&tval=3.6)
- **Visual signature:** The cloud settles into a stable, partially clumped state with persistent magenta/cyan contrast neither fully uniform nor maximally collapsed.
- **CLI measurements (`120` steps):** `H = 3.6220` (target `3.60`), `stdRho = 11.2241`.
- **Why it happens:** Minimizing `(H - H*)²` halts gradient flow on the iso-entropy level set `H(X) = H*`.

---

## P6 — Negative-Curvature Saddle & L-BFGS Fingerprinting

- **Recipe:** `R6-saddle-lbfgs-fingerprint` — [Open live in simulator](../../index.html?preset=default&autoplay=1#geo=saddle&n=50&opt=lbfgs&lr=0.03&mode=maximize)
- **Visual signature:** Points spread across the clipped hyperbolic paraboloid `z = x² - y²` with crisp boundary-hugging spacing shaped by second-order L-BFGS curvature steps.
- **CLI measurements (`120` steps):** `H: 3.8951 → 3.9120`, `stdRho: 1.5934 → 0.0261`.
- **Why it happens:** Because the `H = ln N` plateau has many tied optima, L-BFGS's secant curvature updates steer points along a distinct trajectory compared to Adam's diagonal momentum.
