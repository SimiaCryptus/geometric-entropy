# Hands-On UI Experiments — Geometric Entropy Lab

Each browser lab below follows **Predict → Observe → Explain → Go Further** and links directly to a verified configuration.

---

## Experiment 1: Watching a Geodesic Dome Self-Organize

- **Launch:** [Open Geodesic Mesh (`N = 120`, `tau = 0.35`)](../../index.html?preset=geodesic-mesh&autoplay=1#geo=sphere&n=120&tau=0.35&tri=1&fill=1)
- **Predict:** As `H` climbs toward `ln(120) ≈ 4.7875`, what will happen to the jagged triangles and magenta hotspots?
- **Observe:** Watch the HUD telemetry (`H ...`) climb to `4.787` while the spherical Delaunay wireframe relaxes into nearly equilateral triangles.
- **Explain:** Equalizing per-point Gaussian density `ρ_i` pushes points out of crowded regions and into empty gaps across `S²`.
- **Go Further:** Lower `Temp (τ)` to `0.15` vs. `2.00` and compare how wide vs. narrow kernels change local spacing (`d_min` increases `7.5×` at `τ = 2.0`).

---

## Experiment 2: Why Minimizing Entropy Never Collapses to One Point

- **Launch:** [Open Spectral Clusters (`shell`, `N = 60`, `minimize`)](../../index.html?preset=spectral-clusters&autoplay=1#geo=shell&inner=0.55&n=60&mode=minimize&stats=matrix&perm=spectral&knn=3)
- **Predict:** Will `Minimize Entropy` pull all 60 points into one single dot, or leave isolated outliers?
- **Observe:** Dense magenta knots form while lonely cyan outliers remain separated; `H` drops from `4.08` toward `3.78` and the Fiedler-sorted distance matrix snaps into cyan diagonal blocks.
- **Explain:** Collapsing all points to one location would make every `ρ_i = N` identical — which gives *maximum* entropy `ln N`! Minimizing `H` demands maximum contrast between crowded and isolated points.
- **Go Further:** Switch to [Target Entropy (`H* = 3.60`)](../../index.html?preset=default&autoplay=1#geo=sphere&n=50&mode=target&tval=3.6) to hold a partial-clumping equilibrium.

---

## Experiment 3: Curvature & Repulsive Crystal Packing on a Torus

- **Launch:** [Open Torus Crystal (`torus`, `N = 80`, `QQN`, `force = -0.05`)](../../index.html?preset=torus-crystal&autoplay=1#geo=torus&tR=0.85&tr=0.32&n=80&opt=qqn&force=-0.05&knn=4)
- **Predict:** How does adding a tiny `1/r²` repulsion (`force = -0.05`) change minimum pairwise separation on the torus?
- **Observe:** Orbit the torus by dragging the canvas. The 4-neighbor links form a regular ring-lattice (`dMin ≈ 0.303`) while `H` stays at `99.99%` of `ln(80)`.
- **Explain:** Ambient 3D repulsion breaks tied-density degeneracies and prevents close pairs across the pinched inner hole of the torus.
- **Go Further:** Set `Force` to `0.0` and click **Reset** to compare pure entropy maximization against repulsive crystal packing.

---

## Experiment 4: Optimizer Fingerprinting on the Hyperbolic Saddle

- **Launch:** [Open Saddle L-BFGS (`saddle`, `N = 50`, `L-BFGS`)](../../index.html?preset=default&autoplay=1#geo=saddle&n=50&opt=lbfgs&lr=0.03&mode=maximize)
- **Predict:** If both `L-BFGS` and `Adam` reach `H = 3.9120 = ln(50)`, will they produce identical point arrangements?
- **Observe:** Run `L-BFGS` for 100 steps, inspect the saddle layout, then switch `Optimizer` to `Adam`, click **Reset**, and run 100 steps.
- **Explain:** Because `H = ln N` is a high-dimensional plateau of tied optima, each optimizer's trajectory selects a different geometric representative.
- **Go Further:** Try `QQN` on the same saddle and compare convergence speed.

---

## Experiment 5: Spectral Matrix Ordering & Custom Potentials

- **Launch:** [Open Uniform Sphere (`N = 50`)](../../index.html?preset=default&autoplay=1#geo=sphere&n=50&opt=adam&tau=0.5&lr=0.05&mode=maximize)
- **Predict:** What happens if you turn off entropy (`Neutral`) and enter a custom TF.js loss `tf.mean(tf.square(tf.sub(D, 1.5)))`?
- **Observe:** In **Settings → Objective**, set `Target Mode = Neutral` and paste `tf.mean(tf.square(tf.sub(D, 1.5)))` into `Add to Loss (JS/TFJS)`. Points self-arrange to drive squared pairwise distances toward `1.5`.
- **Explain:** TensorFlow.js automatically differentiates arbitrary user expressions of `D`, `rho`, `p`, and `q` directly through the manifold projection.
- **Go Further:** Open **Analysis → Stats Panel → Point-Pair Distance Matrix** and toggle between `None`, `Spectral (Fiedler)`, and `Greedy Nearest-Neighbor`.
