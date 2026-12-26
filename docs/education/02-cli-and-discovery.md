# Headless CLI & Empirical Discovery — Geometric Entropy Lab

This guide documents `tools/cli.mjs`, an offline Node.js TensorFlow.js runner for **Geometric Entropy Lab**. It shares the exact manifold projection maps, Gram-matrix Gaussian kernel entropy, interaction potentials, and `Adam` / `L-BFGS` / `QQN` optimizers used in the live browser app.

---

## 1. Quickstart Commands

Run from `experiments/geometric-entropy/`:

```bash
# Verify determinism, entropy ceiling, clustering contrast, target lock, and all 6 recipes
node tools/cli.mjs verify --recipes docs/education/recipes.json

# Run the Torus Crystal preset for 120 steps
node tools/cli.mjs run --preset torus-crystal --steps 120

# Sweep Gaussian kernel bandwidth tau across [0.15, 0.35, 0.5, 1.0, 2.0]
node tools/cli.mjs sweep --preset default --param tau --values 0.15,0.35,0.5,1.0,2.0 --steps 100 --format csv

# Probe all 6 dynamical regimes with share URLs and config envelopes
node tools/cli.mjs discover --steps 120
```

---

## 2. Subcommands & Flag Reference

| Subcommand | Purpose | Key Options |
| :--- | :--- | :--- |
| `run` | Optimize a point cloud on a 3D manifold and emit entropy & density metrics | `--preset`, `--config`, `--geometry`, `--n`, `--optimizer`, `--tau`, `--lr`, `--mode`, `--targetVal`, `--interaction`, `--steps`, `--seed` |
| `sweep` | Sweep a parameter across a comma-separated list of values | `--param tau\|optimizerType\|geometry\|interaction\|targetMode`, `--values v1,v2,...`, `--format json\|csv` |
| `discover` | Probe 6 curated regimes and emit metrics, envelopes, and live URLs | `--steps`, `--out` |
| `verify` | Check determinism, `H -> ln(N)`, `minimize` contrast, `target` lock, and `--recipes` | `--recipes docs/education/recipes.json`, `--quiet` |

---

## 3. Empirical Parameter-Space Findings

### Kernel Bandwidth (`tau`) Sweep on the Unit Sphere (`N = 50`, `Adam`, `100` steps)

Every bandwidth reaches the exact Shannon entropy ceiling `ln(50) = 3.9120`, yet wider kernels enforce much larger minimum pairwise separation:

| `tau` | `H_init` | `H_final` | `std(rho)_init` | `std(rho)_final` | `d_min` (final) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.15` | `3.8711` | `3.9120` | `0.7726` | `0.0017` | `0.0089` |
| `0.35` | `3.8981` | `3.9120` | `0.8218` | `0.0021` | `0.0083` |
| `0.50` | `3.9043` | `3.9120` | `0.8314` | `0.0045` | `0.0051` |
| `1.00` | `3.9095` | `3.9120` | `0.8956` | `0.0146` | `0.0389` |
| `2.00` | `3.9112` | `3.9120` | `0.8623` | `0.0138` | `0.0670` |

This confirms the "tied summit" property: pure entropy maximization equalizes local densities `rho_i` without strictly penalizing close pairs unless `tau` is large or an explicit repulsive force (`interaction < 0`, as in `R3`) is added.

---

## 4. Confirmed Recipes (`recipes.json`)

All six recipes in [recipes.json](recipes.json) are verified via `node tools/cli.mjs verify --recipes docs/education/recipes.json`:

| Recipe | Regime | Key Parameters | Measured Signature | Live Launch |
| :--- | :--- | :--- | :--- | :--- |
| **R1** Uniform Sphere | Maximize on `S²` | `sphere`, `N=50`, `Adam` | `H = 3.9120 / 3.9120`, `stdRho = 0.0032` | [Launch R1](../../index.html?preset=default&autoplay=1#geo=sphere&n=50&opt=adam&tau=0.5&lr=0.05&mode=maximize) |
| **R2** Geodesic Mesh | Delaunay dome | `sphere`, `N=120`, `tau=0.35` | `H = 4.7875 / 4.7875`, `stdRho = 0.0085` | [Launch R2](../../index.html?preset=geodesic-mesh&autoplay=1#geo=sphere&n=120&tau=0.35&tri=1&fill=1) |
| **R3** Torus Crystal | Repulsive lattice | `torus`, `N=80`, `QQN`, `force=-0.05` | `H = 4.3818`, `dMin = 0.3027` | [Launch R3](../../index.html?preset=torus-crystal&autoplay=1#geo=torus&tR=0.85&tr=0.32&n=80&opt=qqn&force=-0.05&knn=4) |
| **R4** Spectral Clusters | Minimize + Fiedler | `shell`, `N=60`, `minimize` | `H = 3.7851`, `stdRho = 13.56` (`11.4×`) | [Launch R4](../../index.html?preset=spectral-clusters&autoplay=1#geo=shell&inner=0.55&n=60&mode=minimize&stats=matrix&perm=spectral&knn=3) |
| **R5** Target Lock | Match `H* = 3.60` | `sphere`, `N=50`, `target=3.6` | `H = 3.6220`, `stdRho = 11.22` | [Launch R5](../../index.html?preset=default&autoplay=1#geo=sphere&n=50&mode=target&tval=3.6) |
| **R6** Saddle L-BFGS | Negative curvature | `saddle`, `N=50`, `L-BFGS` | `H = 3.9120`, `stdRho = 0.0261` | [Launch R6](../../index.html?preset=default&autoplay=1#geo=saddle&n=50&opt=lbfgs&lr=0.03&mode=maximize) |
