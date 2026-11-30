# Global PM2.5 Advection–Diffusion Model: Technical Report

## 1. Project Overview

### Background and Purpose

Fine particulate matter (`PM2.5` — airborne particles with diameter $\le 2.5\,\mu\text{m}$) moves across continents with the wind, spreads out via atmospheric turbulence, and appears or disappears due to local emissions, chemical reactions, and deposition (`docs/theory-cxb.md:3`).

Purely statistical machine learning models struggle to predict atmospheric concentrations reliably across shifting weather regimes because they do not enforce physical transport laws (`docs/milestone/M2.md:310`; `docs/other.md:26`). Conversely, pure physics equations cannot easily capture unknown local emissions or sub-grid mixing without tuning empirical parameters by hand.

### What Was Built

This project builds a **hybrid physics-informed machine learning model** in PyTorch (`README.md:5`; `code/model.py:199-359`):

- **Physics handles global movement:** A spherical **partial differential equation (PDE)** solver — a mathematical engine that tracks how quantities change across space and time — moves `PM2.5` across the globe using observed 10-meter wind fields from **ERA5** (a global weather reanalysis dataset) (`code/model.py:255-354`).
- **Neural networks handle local unknowns:** Two **multilayer perceptrons (MLPs)** — layered neural networks with 3 hidden layers of width 256 — combined with per-grid-cell learnable scaling maps estimate local **diffusivity** (how fast pollution spreads out) and **source/sink rate** (how fast pollution is emitted or removed) from local weather and a land-sea mask (`code/encoder.py:5-69`).
- **Training steps through time:** Given global `PM2.5` and weather at time `t`, the model forecasts one or more 3-hour steps ahead (`ROLLOUT_STEPS = 1` by default) and adjusts neural network weights and per-cell scales so predictions match **EAC4** (a global atmospheric composition reanalysis dataset) (`code/main.py:17, 77-89, 188-215`).

**Intended Users:** Environmental researchers studying global `PM2.5` transport and learners/engineers exploring hybrid physics–ML modeling (`docs/milestone/M2.md:17`).

### Real-Life Analogy

Imagine covering a soccer ball with a grid of 115,680 tiny weather tiles, each holding a sensor reading of smoke (`PM2.5`):

1. **Advection (Wind Transport) is an invisible conveyor belt:** Whatever smoke sits over one tile gets blown to neighboring tiles along the wind direction at the speed of the wind.
2. **Diffusion (Turbulent Mixing) is ink spreading in water:** Even without wind, a sharp puff of smoke slowly blurs outward into surrounding cleaner air.
3. **Source/Sink is local faucets and drains:** Each tile has a "faucet" (emissions/formation) adding smoke and a "drain" (deposition/decay) removing smoke at rates determined by temperature, sunlight, boundary-layer height, wind speed, and whether the tile is land or ocean.
4. **Weak-Form Finite Elements is fair neighborhood accounting:** Because tiles near the North and South Poles are much narrower than tiles at the equator, the solver slices each tile into triangles and weighs every neighbor exchange by true physical surface area on the curved Earth.

### Core Capabilities

| Feature                                         | Purpose and Value                                                                                                                                                                                                    | Code Location                                 |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| **NetCDF Dataset Reader**                       | Opens monthly ERA5 meteorology, EAC4 `PM2.5`, and static land-sea mask (`lsm.nc`) files lazily with `xarray` and ensures files are closed cleanly                                                                    | `code/read_datasets.py:10-71`                 |
| **Unit Standardization & Series Loader**        | Converts `PM2.5` ($\text{kg/m}^3 \to \mu\text{g/m}^3$) and solar radiation ($\text{J/m}^2 \to \text{W/m}^2$), aligns north-to-south latitude, computes scalar wind speed, and packages `(input, target)` frame pairs | `code/utilize.py:11-155`                      |
| **Spherical Grid & Triangle Mesh**              | Converts `(241, 480)` $0.75^\circ$ lat–lon coordinates into radians and 3D coordinates on a sphere of radius $R = 6.371 \times 10^6\text{ m}$                                                                        | `code/model.py:15-89`                         |
| **Weak-Form Finite Element Operators**          | Computes piecewise-linear triangle basis functions, lumped node surface areas (`mass`), advection matrices, and diffusion matrices while avoiding polar division-by-zero                                             | `code/model.py:92-196`, `236-340`             |
| **Neural Sub-Grid Parameterization**            | Predicts strictly positive diffusivity $K > 0$ (`Diffusivity`) and structured production minus linear removal $S = L - \lambda C$ (`SourceSink`) using width-256 MLPs                                                | `code/encoder.py:5-69`                        |
| **Vectorized SUPG Streamline Stabilization**    | Adds directional stabilization along wind streamlines across all 239 latitude bands and 480 longitudes in one batched tensor call                                                                                    | `code/SUPG.py:6-59`                           |
| **Explicit Time-Stepping & Multi-Step Rollout** | Advances concentration by 3-hour steps ($\Delta t = 10{,}800\text{ s}$) via forward Euler (`Model.C_predict` / `advance`), supports autoregressive multi-step `rollout`, and clamps negative outputs to $0$          | `code/model.py:342-359`; `code/main.py:51-89` |
| **Training Loop & Adaptive LR**                 | Computes area-weighted Smooth L1 loss plus non-negative scale penalty, sets safe initial Adam learning rates from frame 0, clips gradients, logs `LOG_WINDOW`-step sliding averages, and saves `checkpoint.pt`       | `code/main.py:22-259`                         |
| **Physics & Area-Weighted ML Metrics**          | Measures global continuous field errors (`L2Norm`, `H1Seminorm`) alongside area-weighted pointwise statistics (`RMSE`, `MAE`, `NMB`, `R2`)                                                                           | `code/evaluation.py:6-155`                    |
| **Unit & Functional Test Suite**                | Verifies month iteration, unit conversion, spherical area sum, constant-field consistency, data loading, and non-negative checkpoint predictions (`UT-1..UT-3`, `UT-5`, `FT-1..FT-3`, `FT-5`)                        | `code/test.py:49-154`                         |

---

## 2. Design Philosophy and Architecture

This section explains **why** the codebase is structured the way it is.

### 2.1 Problems to Solve and Constraints

#### 1. **Curved Earth Geometry & Polar Grid Pinching**

_Pain point:_ On a regular $0.75^\circ \times 0.75^\circ$ latitude–longitude grid (`241 × 480` points), north–south spacing is constant ($\approx 83.4\text{ km}$), but east–west spacing shrinks toward the poles as $R \cos\phi\,\Delta\theta$ (`docs/theory-cxb.md:310-312`). Treating grid indices like a flat image gives tiny polar cells equal weight to large equatorial cells, and dividing by $\cos\phi$ blows up right at the poles ($\pm 90^\circ$, where $\cos\phi = 0$).

_Design choice:_ Use the **weak form** (integral form) of the PDE over triangular finite elements (`code/model.py:92-196`) and **omit the two degenerate polar-base triangle strips** in `_build_mass` and `residual_vector` (`code/model.py:241-249, 316-339`). Training loss (`code/main.py:191`) and `ml_errors` (`code/evaluation.py:136-138`) both weight cells by their surface area fraction `net.mass / net.mass.sum()`.

#### 2. **High Regularity Requirements vs. Piecewise-Linear Approximation**

_Pain point:_ The standard ("strong") form of diffusion requires taking second spatial derivatives ($\partial^2 C / \partial \theta^2$), which amplifies noise on coarse $0.75^\circ$ grids (`docs/other.md:27`).

_Design choice:_ Integration by parts on a closed sphere (which has no boundary) shifts one derivative onto a smooth **test function** $\psi$, requiring only first derivatives on simple piecewise-linear triangles (`docs/theory-cxb.md:114-131`).

#### 3. **Oscillations in Wind-Dominated (Advection-Dominated) Regions**

_Pain point:_ Standard **Galerkin finite elements** (where test functions match shape functions) produce checkerboard ripples when wind transport is much stronger than diffusion.

_Design choice:_ Enable **SUPG (Streamline Upwind Petrov–Galerkin)** stabilization (`SUPG=True` in `code/main.py:38`), implemented in `code/SUPG.py:6-59`. It adds stabilizing diffusion strictly along the wind direction without blurring cross-wind features, and vectorizes all latitude bands and longitudes into a single tensorized computation (`code/SUPG.py:38-59`, `code/model.py:307-309`).

#### 4. **Physical Sign Guarantees and Preventing Unphysical Blow-Up**

_Pain point:_ If a neural network predicts negative diffusivity ($K < 0$), diffusion reverses direction and explodes concentrations. If a source/sink network over-subtracts pollution or scales flip sign, concentration can collapse below zero (`docs/notation-explain.md:89`; `code/main.py:100-101`).

_Design choice:_

- `Diffusivity` applies `F.softplus(...)` so $K > 0$ everywhere (`code/encoder.py:69`).
- `SourceSink` separates emission $L > 0$ (`softplus`) from linear removal $\lambda \in (0, 0.5 / \Delta t)$ (`sigmoid`), shifted by `raw_bias = 4.0` so untrained predictions start close to pure transport and explicit decay cannot cross zero in one step (`code/encoder.py:36-51`).
- `prediction_loss` adds a quadratic penalty if any per-cell scale (`source_scale`, `lambda_scale`, `k_scale`) becomes negative (`code/main.py:104-106`).
- `Model.C_predict` (`code/model.py:359`) and `advance` (`code/main.py:72-74`) clamp final concentration with `.clamp_min(0)`.

#### 5. **Memory Budget vs. Multi-Year Global Data**

_Pain point:_ Multi-year 3-hourly global datasets can exceed GPU VRAM budgets, while moving individual frames manually in multiple places is error-prone.

_Design choice:_ Keep the full time-series arrays in system CPU RAM inside `Model`, and move only one 2D frame (`241 × 480`) to `self.mass.device` inside `assemble._frame` (`value.to(device, non_blocking=True)`, `code/model.py:230-234`) alongside `.to(self.encoder[0].weight)` inside `code/encoder.py:43, 68`.

#### 6. **Avoiding Matrix Solves & Decoupling Autoregressive Rollouts**

_Pain point:_ Solving a coupled $115{,}680 \times 115{,}680$ sparse linear system at every 3-hour step is expensive, and reading only observed `net.pm2p5[t]` prevents multi-step autoregressive training.

_Design choice:_ Diagonalize the mass matrix via **row-sum mass lumping** (`code/model.py:122-134, 236-250`) and compute element operators **matrix-free** in batched tensor operations (`code/model.py:255-340`). In `code/main.py:51-89`, `advance(net, conc, t)` accepts any concentration tensor `conc`, allowing `rollout(net, t)` to feed step `k`'s forecast into step `k + 1` while leaving `Model.C_predict` intact for single-step calls.

### 2.2 Overall Architecture

The system is organized into four conceptual layers:

| Layer                                      | Responsibility                                                                                                                                                          | Files                                                |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| **1. Data Ingestion & Preprocessing**      | Read monthly NetCDF cubes and static `lsm.nc`, align latitudes north-to-south, convert units, derive scalar wind speed, slice time pairs                                | `code/read_datasets.py`, `code/utilize.py`           |
| **2. Neural Parameterization**             | Map 6 local features (`blh`, `t2m`, `d2m`, `ssrd`, `wind`, `lsm`) via shared width-256 MLPs and per-cell `(241, 480)` scales into physical coefficients $K, L, \lambda$ | `code/encoder.py`                                    |
| **3. Spherical Physics Solver**            | Build spherical triangular geometry, assemble lumped mass and matrix-free advection/diffusion/SUPG tendencies, and advance one 3-hour Euler step                        | `code/model.py`, `code/SUPG.py`                      |
| **4. Training, Evaluation & Verification** | Compute adaptive learning rates, roll out predictions, optimize area-weighted Smooth L1 loss, evaluate field/ML metrics, save `checkpoint.pt`, and run tests            | `code/main.py`, `code/evaluation.py`, `code/test.py` |

#### Complete Code Execution Flowchart

```mermaid
flowchart TD
    DISK["NetCDF Files on Disk\ndata/era5_3h_0p75/*.nc, data/eac4_pm2p5/*.nc, lsm.nc"] --> DS["code/read_datasets.py:\nDataSet.get_ERA5_data / get_EAC4_data / get_lsm_data"]
    DS --> LR["code/utilize.py:\nload_range & unit conversions"]
    LR --> TDS["code/utilize.py:\ntrain_datasets / test_datasets (9 CPU tensors)"]

    TDS -->|"code/main.py: load_model()"| MDL["code/model.py:\nModel (inherits assemble)"]

    subgraph INIT["One-Time Initialization inside Model.__init__"]
        EG["code/model.py: EarthGrid\n(241x480 lat/lon, phi, theta, x, y, z)"]
        WP["code/model.py: weak_pde\n(test_function, lumped_mass, triangles)"]
        BM["assemble._build_mass()\n-> self.mass (241x480)"]
        SUPG_I["code/SUPG.py: SUPG.__init__()\n(grad_north, grad_south, metric)"]
        ENC_I["code/encoder.py:\nDiffusivity & SourceSink (width-256 MLPs + scales)"]
        EG --> WP --> BM
        WP --> SUPG_I
    end

    MDL --> INIT
    MDL -->|"code/main.py: learning_rates(net)"| OPT["torch.optim.Adam\n(4 parameter groups)"]

    subgraph STEP["Per-Start-Frame Loop t = 0 .. nstart-1 (code/main.py: train)"]
        ROL["code/main.py: rollout(net, t)\nfor k in range(ROLLOUT_STEPS)"] --> ADV["code/main.py: advance(net, conc, t+k)\nextracts frames via assemble._frame()"]
        ADV --> FEAT["code/encoder.py: features()\nstack 6 fields -> (241, 480, 6)"]
        FEAT --> DIFF["Diffusivity.forward()\n-> K (241, 480) > 0"]
        FEAT --> SRC["SourceSink.forward()\n-> S = L - lam * conc"]
        ADV --> RES["assemble.residual_vector()\nAdvection + Diffusion + batched SUPG_matrix"]
        DIFF --> RES
        RES --> EUL["conc_next = clamp_min(conc + dt * (S + r / mass), 0)"]
        SRC --> EUL
        EUL --> LOSS["code/main.py: prediction_loss()\nMean Smooth L1 + neg scale penalty"]
        LOSS --> UPD["loss.backward() -> clip_grad_norm_(1.0) -> opt.step()"]
    end

    OPT --> STEP
    STEP -->|"After loop"| EVAL["code/main.py: evaluate() / code/evaluation.py\nL2Norm, H1Seminorm, area-weighted ml_errors"]
    EVAL --> CKPT["torch.save() -> code/checkpoint.pt"]
```

#### Data Flow Summary (Input → Processing → Output)

1. **Input:** Monthly NetCDF-4 files containing 3-hourly `PM2.5` concentration ($\text{kg/m}^3$) and surface meteorology (`u10`, `v10`, `blh`, `t2m`, `d2m`, `ssrd`), plus static land-sea mask (`lsm`), on a `241 × 480` global grid (`code/read_datasets.py:33-70`).
2. **Processing:**
   - `code/utilize.py` converts units (`pm2p5 * 1e9`, `ssrd / 10800`), calculates scalar wind speed $\sqrt{u^2 + v^2}$, aligns latitude north-to-south, and concatenates months into 3D `(N_frames, 241, 480)` CPU tensors (`code/utilize.py:73-101`).
   - At each rollout step `t + k`, `assemble._frame` moves the 2D slices for frame `t + k` onto `self.mass.device`, `code/encoder.py` computes diffusivity $K$ and source/sink tendency $S$, and `code/model.py` + `code/SUPG.py` evaluate weak-form transport fluxes across 229,440 active triangles to advance concentration by $\Delta t = 10{,}800\text{ s}$ (`code/main.py:51-89`; `code/model.py:223-354`).
   - `code/main.py` compares the rolled-out sequence `preds` against observed `targets`, backpropagates gradients, clips total gradient norm at `1.0`, and steps Adam (`code/main.py:195-204`).
3. **Output:** Sliding-window console logs (`LOG_WINDOW = 50`) reporting `loss`, `neg`, `l2`, `h1`, `rmse`, `mae`, `nmb`, and `r2`, final evaluation metrics, and a serialized checkpoint dictionary `{"model": net.state_dict(), "months": TRAIN}` saved at `code/checkpoint.pt` (`code/main.py:209-258`).

---

## 3. Project Structure

### 3.1 Core Components

#### 1. `DataSet` (`code/read_datasets.py:10-71`)

- **Responsibility:** Opens monthly ERA5 meteorological files, EAC4 `PM2.5` files, and the static land-sea mask (`lsm.nc`) into loaded `xarray.Dataset` objects.
- **Input / Output:** Input: `(Year: int, Month: int)` and variable tuple `feature` → Output: loaded `xarray.Dataset` (or `FileNotFoundError` if `.nc` file is missing).
- **Interaction:** Called inside `load_range` and `land_mask` (`code/utilize.py:37, 76`) before tensor conversion.
- **Why it matters:** Centralizes NetCDF file access and ensures file handles are closed immediately via `try ... finally` (`code/read_datasets.py:46-70`).

#### 2. `load_range` and `train_datasets` (`code/utilize.py:73-155`)

- **Responsibility:** Iterates over a span of months, validates alignment, converts physical units, loads `lsm`, and packs 9 model-ready tensors in CPU RAM.
- **Input / Output:** Input: `(start_year, start_month, end_year, end_month)` → Output: 9 tensors (`pm2p5`, `u`, `v`, `wind`, `blh`, `t2m`, `d2m`, `ssrd` of shape `(N_frames, 241, 480)`, plus 2D `lsm`) exposed via `train_datasets.forward()` or `(inputs, target)` pairs via `__getitem__(t)`.
- **Interaction:** Consumes `DataSet` (`code/read_datasets.py`) and passes the 9-tensor tuple to `Model(*data(), SUPG=True)` inside `load_model` (`code/main.py:38`).
- **Why it matters:** Guarantees consistent physical units ($\mu\text{g/m}^3$, $\text{W/m}^2$, $\text{m/s}$) and north-to-south grid ordering before physics equations run.

#### 3. `SourceSink` and `Diffusivity` (`code/encoder.py:19-69`)

- **Responsibility:** Predict local sub-grid `PM2.5` production/removal rate $S$ and horizontal eddy diffusivity $K$ at every grid point from local features using width-256 MLPs and `(241, 480)` scale parameters.
- **Input / Output:** Input: 2D frames `(blh, t2m, d2m, ssrd, wind, lsm)` (plus `pm2p5` / `conc` for `SourceSink`) → Output: 2D `(241, 480)` tensors `S` ($\mu\text{g}/(\text{m}^3\cdot\text{s})$) and `K` ($\text{m}^2/\text{s}$, strictly $> 0$).
- **Interaction:** Invoked inside `assemble.forward_step` (`code/model.py:352-353`) and `advance` (`code/main.py:70-71`); their parameters are optimized by Adam in `code/main.py:224-233`.
- **Why it matters:** Bridges physical equations and data-driven learning while enforcing physical positivity ($K > 0$, $L > 0$, $0 < \lambda < 0.5/\Delta t$).

#### 4. `EarthGrid` and `weak_pde` (`code/model.py:15-196`)

- **Responsibility:** Define the spherical $0.75^\circ$ mesh geometry and the per-triangle finite-element basis gradients, lumped masses, and elemental matrices.
- **Input / Output:** Input: fixed Earth radius/resolution (`R_EARTH`, `d_lat`, `d_lon`) and triangle latitudes/velocities/diffusivity → Output: radian coordinate buffers (`phi`, `theta`), Cartesian `(x, y, z)`, basis matrix `(N, grad)`, and local $3 \times 3$ element matrices.
- **Interaction:** Instantiated inside `assemble.__init__` (`code/model.py:211, 214`) and read by `SUPG.__init__` (`code/SUPG.py:11-17`) and `L2Norm`/`H1Seminorm` (`code/evaluation.py:28-31, 73-75`).
- **Why it matters:** Encodes exact spherical surface metric factors ($\cos\phi$ and $1/\cos\phi$) so advection and diffusion preserve global conservation laws on a sphere.

#### 5. `assemble` and `Model` (`code/model.py:199-359`)

- **Responsibility:** Assemble the global lumped mass vector and matrix-free transport residual across all active triangles, handle per-frame device transfers, and step `PM2.5` forward by 3 hours.
- **Input / Output:** Input: 9 forcing/state tensors, `SUPG` flag, timestep `h`, and frame index `t` → Output: predicted `(241, 480)` non-negative concentration field `C_predict(h, t)` (or spatial tendency via `residual_vector`).
- **Interaction:** Combines `EarthGrid`, `weak_pde`, `Diffusivity`, `SourceSink`, and optional `SUPG` (`code/model.py:211-219`), serving as the physics/network container for `advance`, `rollout`, and `evaluate` in `code/main.py`.
- **Why it matters:** Forms the computational core of the project, replacing sparse global matrices with batched triangle tensor math while keeping multi-month arrays in CPU RAM.

#### 6. `SUPG` (`code/SUPG.py:6-59`)

- **Responsibility:** Computes vectorized streamline-upwind stabilization matrices across all triangle bands in a single batched call to suppress numerical oscillations when wind dominates diffusion.
- **Input / Output:** Input: vertex wind `(u, v)` and diffusivity `K` of shape `(239, 480, 3)` (or `(480, 3)`), triangle latitudes `(vertex_lat, base_lat)`, timestep `d_t` → Output: `(239, 480, 3, 3)` symmetric stabilization matrices added to `adv + diff`.
- **Interaction:** Called conditionally inside `assemble.residual_vector` when `self.SUPG` is `True` (`code/model.py:307-309`).
- **Why it matters:** Keeps explicit advection-dominated transport fast and stable across mid-latitude jets and polar regions without a Python band loop.

#### 7. Training & Rollout Pipeline (`code/main.py:22-263`)

- **Responsibility:** Orchestrates model loading, adaptive learning rates, multi-step autoregressive `rollout`, sliding-window metric tracking, evaluation, and checkpoint serialization.
- **Input / Output:** Input: configuration constants (`TRAIN`, `EVAL`, `EVAL_STEPS`, `ROLLOUT_STEPS`, `LOG_WINDOW`) and NetCDF data → Output: stdout metrics logs and `code/checkpoint.pt`.
- **Interaction:** Ties together `utilize`, `encoder`, `model`, and `evaluation` (`code/main.py:7-10`).
- **Why it matters:** Enables both 1-step and multi-step autoregressive training (`advance` + `rollout`), prevents unstable initial Adam steps (`learning_rates`), and enforces non-negative scale constraints (`prediction_loss`).

#### 8. Metric Suite: `L2Norm`, `H1Seminorm`, `ml_errors` (`code/evaluation.py:25-155`)

- **Responsibility:** Evaluates prediction accuracy using spherical PDE surface-integral norms (`L2`, `H1`) and area-weighted grid statistics (`RMSE`, `MAE`, `NMB`, `R2`).
- **Input / Output:** Input: `Model` grid geometry/mass (`L2Norm(net)`, `H1Seminorm(net)`, `ml_errors(net)`) and `(C_predict, C_reference)` tensors → Output: scalar `torch.Tensor` error metrics.
- **Interaction:** Instantiated inside `scorer(net)` (`code/main.py:111`) and invoked during both `train` and `evaluate`.
- **Why it matters:** Weights every metric by true physical surface area so small polar grid cells do not skew global `RMSE`, `MAE`, `NMB`, or `R2`.

#### Component Relationship Diagram

```mermaid
flowchart LR
    NC[("NetCDF Storage\nERA5, EAC4, lsm.nc")] -->|reads| DS["DataSet\n(code/read_datasets.py)"]
    DS -->|monthly xarray & lsm| UT["load_range / train_datasets\n(code/utilize.py)"]
    UT -->|9 CPU tensors| MAIN["code/main.py\n(load_model, rollout, advance, train, evaluate)"]
    MAIN -->|builds| MDL["Model / assemble\n(code/model.py)"]

    MDL -->|composes| EG["EarthGrid\n(code/model.py)"]
    MDL -->|composes| WP["weak_pde\n(code/model.py)"]
    MDL -->|composes| SRC["SourceSink\n(code/encoder.py)"]
    MDL -->|composes| DIFF["Diffusivity\n(code/encoder.py)"]
    MDL -.->|"if SUPG=True"| SUPG["SUPG\n(code/SUPG.py)"]

    SUPG -->|reads grid & test_function| WP
    SUPG -->|plain ref| MDL

    MAIN -->|uses features| ENC_F["features()\n(code/encoder.py)"]
    MAIN -->|builds scorer| EVAL["L2Norm, H1Seminorm, ml_errors\n(code/evaluation.py)"]
    EVAL -->|reads phi, theta, mass| MDL
    MAIN -->|saves state_dict| CKPT[("code/checkpoint.pt")]

    TEST["code/test.py\n(UnitTests & FunctionalTests)"] -.->|imports & verifies| DS
    TEST -.->|imports & verifies| UT
    TEST -.->|imports & verifies| MDL
    TEST -.->|loads| CKPT
```

---

### 3.2 File Structure

Ignored generated directories/files: `.git/`, `__pycache__/`, `code/__pycache__/`, `.DS_Store`.

```text
project-workshop/
├── README.md                               ### Setup and usage instructions for the course project
├── requirements.txt                        ### Pinned dependencies with CUDA 13.0 extra index (numpy, pandas, xarray, netCDF4, torch+cu130)
├── .gitignore                              ### Git ignore rules (ignores data/, docs/, __pycache__, virtualenvs)
├── checkpoint.pt                           ### Earlier saved model checkpoint (28 MB, pre-refactor schema) at project root
├── code/                                   ### All Python source code and tests
│   ├── ⭐ main.py                          ### Primary training, rollout, evaluation, and checkpointing entry point
│   ├── ⭐ model.py                         ### Spherical grid (EarthGrid), weak-form FEM operators (weak_pde), assembly & Euler step (assemble, Model)
│   ├── ⭐ encoder.py                       ### Neural parameterizations (SourceSink, Diffusivity, width-256 mlp, features)
│   ├── ⭐ SUPG.py                          ### Vectorized Streamline Upwind Petrov-Galerkin stabilization layer
│   ├── ⭐ utilize.py                       ### Unit conversion, month iterator, land mask loader, and PyTorch dataset wrappers
│   ├── ⭐ read_datasets.py                 ### Low-level NetCDF reader class (DataSet) and standalone inspection script
│   ├── ⭐ evaluation.py                    ### Spherical L2/H1 field norms and area-weighted RMSE/MAE/NMB/R2 metrics
│   └── ⭐ test.py                          ### Unit (UT-1..UT-3, UT-5) and functional (FT-1..FT-3, FT-5) test suite
├── data/                                   ### Local NetCDF reanalysis datasets (ignored by git)
│   ├── eac4_pm2p5/                         ### Monthly global CAMS EAC4 surface PM2.5 files
│   │   ├── pm2p5_202201.nc
│   │   ├── pm2p5_202202.nc
│   │   ├── pm2p5_202203.nc
│   │   └── pm2p5_202204.nc
│   └── era5_3h_0p75/                       ### Monthly global ERA5 3-hourly meteorology & land-sea mask files
│       ├── era5_3h_0p75_202201.nc
│       ├── era5_3h_0p75_202202.nc
│       ├── era5_3h_0p75_202203.nc
│       ├── era5_3h_0p75_202204.nc
│       └── lsm.nc                          ### Static land-sea mask (241 x 480, float32, 473 KB)
└── docs/                                   ### Technical report, milestones, mathematical derivations, and figures (ignored by git)
    ├── TECHNICAL_REPORT.md                 ### This technical report
    ├── 2610.22555v1.pdf                    ### Reference paper PDF
    ├── notation-explain.md                 ### Detailed beginner explanations of spherical operators & quadrature notation
    ├── other.md                            ### Notes on model performance, baselines, and weak-form design rationale
    ├── slides-framework.md                 ### Slide deck outline notes
    ├── theory-cxb.md                       ### Full mathematical formulation of the spherical FEM and ML closures
    ├── figs/                               ### Architecture diagrams and spherical coordinate illustrations
    └── milestone/                          ### Course milestone proposals, specifications, and rubrics (M1, M2, rubrics, template)
```

**Why each `⭐` file is essential:**

- `code/main.py`: Entry point for training and evaluation; connects data loading, multi-step `rollout`, loss function, adaptive optimizer setup, sliding-window logging, and checkpoint saving.
- `code/model.py`: Implements the entire spherical coordinate system, finite-element weak form, matrix-free global assembly, frame-level device migration, and explicit time integration.
- `code/encoder.py`: Defines how meteorological and static land-sea fields are transformed into physically constrained diffusivity ($K > 0$) and structured source/sink tendencies ($S = L - \lambda C$).
- `code/SUPG.py`: Vectorizes streamline-upwind stabilization across the entire spherical mesh so sharp plumes do not oscillate numerically.
- `code/utilize.py`: Bridges raw NetCDF files and PyTorch tensors with proper physical unit conversions and chronological month loading.
- `code/read_datasets.py`: Serves as the sole disk-I/O boundary for `.nc` files (`ERA5`, `EAC4`, `lsm.nc`) and includes a standalone smoke-check `__main__` block.
- `code/evaluation.py`: Provides continuous global error norms (`L2Norm`, `H1Seminorm`) alongside area-weighted regression metrics (`ml_errors`).
- `code/test.py`: Encodes automated unit and functional checks verifying month ranges, unit conversions, sphere coverage, constant-field conservation, data loading, and trained predictions.

---

### 3.3 Recommended Source Reading Order

Read the files in this order to build understanding from raw inputs up to optimization:

1. **`README.md` & `requirements.txt`** — Understand the problem statement, CUDA 13.0 dependency setup, and intended workflow (`README.md:1-45`; `requirements.txt:1-7`).
2. **`code/read_datasets.py`** — See how raw ERA5, EAC4, and `lsm.nc` files are located on disk and loaded as `xarray` datasets (`code/read_datasets.py:5-71`).
3. **`code/utilize.py`** — Learn how raw units ($\text{kg/m}^3$, $\text{J/m}^2$) are converted into model units ($\mu\text{g/m}^3$, $\text{W/m}^2$), how wind speed and land mask are loaded, and how monthly slices become `(inputs, target)` pairs (`code/utilize.py:11-155`).
4. **`code/encoder.py`** — Understand the two width-256 neural parameterizations (`SourceSink` and `Diffusivity`), why `raw_bias = 4.0` and `softplus`/`sigmoid` keep physics safe, and how per-cell scales interact with shared MLPs (`code/encoder.py:5-69`).
5. **`code/model.py` (top to bottom)** — First read `EarthGrid` (`15-89`) for grid geometry, then `weak_pde` (`92-196`) for single-triangle math, then `assemble` (`199-354`) for per-frame device movement and vectorized global assembly, and finally `Model.C_predict` (`357-359`) for the 3-hour forward step.
6. **`code/SUPG.py`** — See how vectorized streamline-upwind stabilization computes $\tau_T$ and adds symmetric streamline diffusion across all bands in one call (`code/SUPG.py:6-59`).
7. **`code/evaluation.py`** — See how global error integrals (`L2Norm`, `H1Seminorm`) and area-weighted pointwise scores (`RMSE`, `MAE`, `NMB`, `R2`) are computed (`code/evaluation.py:6-155`).
8. **`code/main.py` & `code/test.py`** — Trace `load_model`, `advance`, `rollout`, `prediction_loss`, `learning_rates`, `train`, and check which tests pass or fail on the current layout (`code/main.py:13-263`, `code/test.py:1-154`).

---

## 4. Setup and Running

This is a pure Python/PyTorch project; **no compilation or build step is required**.

### 4.1 Local Execution (From Scratch)

```bash
### Step 1: Create and activate a virtual environment (macOS / Linux)
python -m venv .venv
source .venv/bin/activate

### Step 2: Install pinned dependencies from requirements.txt
pip install -r requirements.txt
```

#### Step 3: Inspect One Month of Raw Data (`code/read_datasets.py`)

```bash
python code/read_datasets.py
```

#### Step 4: Run the Test Suite (`code/test.py`)

```bash
python code/test.py -v
```

**Verified Current Test Output (as of the current working tree):**

```text
Ran 8 tests in 0.115s
FAILED (errors=3, skipped=1)
```

Specifically:

- **Passed (4):** All four unit tests — `test_UT1_iter_months`, `test_UT2_unit_conversion`, `test_UT3_lumped_mass_covers_sphere`, and `test_UT5_constant_field_residual` — pass.
- **Errors (3):** `test_FT1_load_and_merge_month`, `test_FT2_training_dataset`, and `test_FT3_one_step_forecast` all raise `FileNotFoundError` looking for `code/data/era5_3h_0p75/era5_3h_0p75_202201.nc` instead of `data/era5_3h_0p75/era5_3h_0p75_202201.nc` (see blockers below).
- **Skipped (1):** `test_FT5_trained_forecast_non_negative` is skipped because `code/checkpoint.pt` does not exist yet (`code/test.py:34, 138-140`).

#### Step 5: Running Full Training (`code/main.py`)

```bash
python code/main.py
```

**Expected `main.py` Output Format (from `code/main.py:32-37, 153-156, 209-258`):**
Once the `data/` and `lsm.nc` paths match, `code/main.py` (`TRAIN = (2022, 1, 2022, 4)`) prints:

1. Dataset summary: `train 2022-01 .. 2022-04  frames ...  steps ...  grid (241, 480)  pm2.5 [min, max] ug/m3`
2. Device, MLP width, rollout, and computed learning rates: `device ...  width 256  steps ...  rollout 1  source_lr ...  lambda_lr ...  k_lr ...`
3. Sliding-window progress every 50 steps (`LOG_WINDOW = 50`) and on the final step: `step    0  loss ...  neg ...  l2 ...  h1 ...  rmse ...  mae ...  nmb ...%  r2 ...`
4. Scale update counts (`updated source X/115680  lambda Y/115680  K Z/115680`), evaluation summary (`eval train-tail  steps ...` or `eval held-out`), and `saved .../code/checkpoint.pt`.

```txt
train 2022-01 .. 2022-04  frames 960  steps 959  grid (241, 480)  pm2.5 [0.00, 34424.52] ug/m3
device cpu  width 256  steps 959  rollout 1  source_lr 1.000e-02  lambda_lr 1.000e-02  k_lr 2.985e-04
step    0  loss 1.6996  neg 0.0000  l2 1.704113e+08  h1 3.823583e+03  rmse 8.8931  mae 2.0257  nmb -0.05%  r2 0.8735
step   50  loss 2.0132  neg 0.0009  l2 1.682604e+08  h1 2.779548e+03  rmse 8.2515  mae 2.3481  nmb -2.07%  r2 0.8632
step  100  loss 2.1263  neg 0.0018  l2 1.764968e+08  h1 2.998183e+03  rmse 8.7335  mae 2.4634  nmb -2.59%  r2 0.8496
step  150  loss 2.2970  neg 0.0026  l2 3.974608e+08  h1 1.013091e+04  rmse 21.6971  mae 2.6365  nmb -3.38%  r2 0.7084
step  200  loss 2.1180  neg 0.0032  l2 1.954827e+08  h1 3.694155e+03  rmse 9.8995  mae 2.4615  nmb -2.21%  r2 0.8399
step  250  loss 2.2719  neg 0.0037  l2 2.367563e+08  h1 4.470263e+03  rmse 12.0197  mae 2.6131  nmb -2.34%  r2 0.8195
step  300  loss 2.3094  neg 0.0040  l2 2.017912e+08  h1 3.390992e+03  rmse 9.9964  mae 2.6568  nmb -2.43%  r2 0.8519
step  350  loss 2.2720  neg 0.0043  l2 1.925458e+08  h1 3.186262e+03  rmse 9.5182  mae 2.6169  nmb -2.29%  r2 0.8576
step  400  loss 2.1898  neg 0.0047  l2 1.901784e+08  h1 3.445437e+03  rmse 9.5717  mae 2.5340  nmb -2.16%  r2 0.8493
step  450  loss 2.3664  neg 0.0049  l2 2.234534e+08  h1 4.728672e+03  rmse 11.5828  mae 2.7151  nmb -2.11%  r2 0.8052
step  500  loss 2.4862  neg 0.0051  l2 2.397437e+08  h1 4.691251e+03  rmse 12.2282  mae 2.8381  nmb -2.75%  r2 0.8057
step  550  loss 2.7928  neg 0.0054  l2 4.481738e+08  h1 1.126465e+04  rmse 24.4098  mae 3.1402  nmb -3.24%  r2 0.6693
step  600  loss 2.9709  neg 0.0058  l2 4.753551e+08  h1 1.085973e+04  rmse 25.2962  mae 3.3244  nmb -2.90%  r2 0.7259
step  650  loss 2.7964  neg 0.0060  l2 3.193352e+08  h1 6.573580e+03  rmse 16.5126  mae 3.1528  nmb -2.39%  r2 0.8203
step  700  loss 2.6471  neg 0.0066  l2 2.402702e+08  h1 4.839121e+03  rmse 12.3022  mae 3.0031  nmb -2.53%  r2 0.8745
step  750  loss 2.3811  neg 0.0066  l2 2.277897e+08  h1 4.423904e+03  rmse 11.5818  mae 2.7343  nmb -1.79%  r2 0.7723
step  800  loss 2.5696  neg 0.0067  l2 3.559993e+08  h1 7.381634e+03  rmse 18.4724  mae 2.9195  nmb -2.53%  r2 0.6544
step  850  loss 2.3541  neg 0.0069  l2 1.816570e+08  h1 3.301395e+03  rmse 9.0395  mae 2.7042  nmb -2.13%  r2 0.8718
step  900  loss 2.5473  neg 0.0072  l2 2.605646e+08  h1 5.175165e+03  rmse 13.3190  mae 2.9042  nmb -2.40%  r2 0.7628
step  950  loss 2.4995  neg 0.0073  l2 2.550974e+08  h1 4.738267e+03  rmse 12.8592  mae 2.8550  nmb -2.90%  r2 0.7629
step  958  loss 2.5304  neg 0.0073  l2 2.444425e+08  h1 4.543598e+03  rmse 12.2947  mae 2.8870  nmb -2.94%  r2 0.8010
updated source 115680/115680  lambda 115680/115680  K 115680/115680
eval train-tail  steps 839..958  l2 2.496043e+08  h1 4.837820e+03  rmse 12.6798  mae 2.8484  nmb -2.81%  r2 0.7752
saved /Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/checkpoint.pt
```

---

## 5. Data Model

### 5.1 Description

The model operates on two global gridded **reanalysis** products (historical weather/air-quality reconstructions combining observations with numerical atmospheric models) produced by ECMWF (`docs/milestone/M2.md:95-102`):

- **ERA5 Single-Level Reanalysis:** Provides 10 m horizontal wind vectors (driving advection), near-surface meteorology (temperature, dewpoint, boundary-layer height, solar radiation), and the static land-sea mask (`lsm.nc`) feeding the sub-grid neural parameterizations.
- **CAMS Global Reanalysis (EAC4):** Provides global near-surface `PM2.5` mass concentration, acting as both the initial condition at frame `t` and the ground-truth training/evaluation target at frame `t + 1` (through `t + ROLLOUT_STEPS`).

### 5.2 Schema and Storage

#### On-Disk NetCDF Files

Stored locally in `data/` (excluded from Git via `.gitignore:4`):

- Meteorology: `data/era5_3h_0p75/era5_3h_0p75_YYYYMM.nc` (~297–329 MB/month)
- Static Land-Sea Mask: `data/era5_3h_0p75/lsm.nc` (473 KB, `(latitude=241, longitude=480)`, `float32`, variable `lsm` in `(0 - 1)`)
- Particulate matter: `data/eac4_pm2p5/pm2p5_YYYYMM.nc` (~99–109 MB/month)
- Available months on disk: `202201`, `202202`, `202203`, `202204`.

Each monthly file is a 3D data cube with coordinates `(time, latitude, longitude)`:

| Axis        | Size (per month) | Range / Values                                 | Notes                                         |
| ----------- | ---------------- | ---------------------------------------------- | --------------------------------------------- |
| `time`      | 224–248 steps    | Every 3 hours (`00:00, 03:00, ..., 21:00` UTC) | Verified 248 frames in `202201` (`31 × 8`)    |
| `latitude`  | `241` points     | `90.0°` down to `-90.0°` (step `-0.75°`)       | North-to-south order enforced by `load_range` |
| `longitude` | `480` points     | `0.0°` to `359.25°` (step `+0.75°`)            | Periodic circle (`360° ≡ 0°`)                 |

#### Variables and In-Memory Tensor Schema

| Variable    | Source                   | Raw Dtype & Units                      | Preprocessing (`code/utilize.py`)        | In-Memory Shape & Dtype                        | Role in System                                                       |
| ----------- | ------------------------ | -------------------------------------- | ---------------------------------------- | ---------------------------------------------- | -------------------------------------------------------------------- |
| `pm2p5`     | EAC4                     | `float32`, $\text{kg/m}^3$             | `clamp_min(0) * 1e9` (`pm2p5_ug`)        | `(N, 241, 480)`, `float32` ($\mu\text{g/m}^3$) | State $C$, rollout targets, linear sink input $-\lambda C$           |
| `u10` (`u`) | ERA5                     | `float32`, $\text{m/s}$                | `as_tensor` (`NaN → 0`)                  | `(N, 241, 480)`, `float32`                     | Eastward wind in PDE advection                                       |
| `v10` (`v`) | ERA5                     | `float32`, $\text{m/s}$                | `as_tensor` (`NaN → 0`)                  | `(N, 241, 480)`, `float32`                     | Northward wind in PDE advection                                      |
| `wind`      | Derived                  | —                                      | `torch.hypot(u, v)` (`wind_speed`)       | `(N, 241, 480)`, `float32` ($\text{m/s}$)      | Scalar wind feature for `SourceSink` & `Diffusivity`                 |
| `blh`       | ERA5                     | `float32`, $\text{m}$                  | `as_tensor` (`NaN → 0`)                  | `(N, 241, 480)`, `float32`                     | Boundary-layer height feature for MLPs                               |
| `t2m`       | ERA5                     | `float32`, $\text{K}$                  | `as_tensor` (`NaN → 0`)                  | `(N, 241, 480)`, `float32`                     | 2 m air temperature feature for MLPs                                 |
| `d2m`       | ERA5                     | `float32`, $\text{K}$                  | `as_tensor` (`NaN → 0`)                  | `(N, 241, 480)`, `float32`                     | 2 m dewpoint temperature feature for MLPs                            |
| `ssrd`      | ERA5                     | `float32`, $\text{J/m}^2$ (3 h accum.) | `clamp_min(0) / 10800.0` (`ssrd_wm2`)    | `(N, 241, 480)`, `float32` ($\text{W/m}^2$)    | Surface solar flux feature for MLPs                                  |
| `tp`        | ERA5                     | `float32`, $\text{m}$                  | Not loaded by `load_range`               | —                                              | Present in `.nc` files (`code/read_datasets.py:42`); unused by model |
| `lsm`       | `lsm.nc` (`land_mask()`) | `float32`, `(0 - 1)`                   | Latitude flip if ascending + `as_tensor` | `(241, 480)`, `float32`                        | Static land-sea feature for MLPs                                     |

#### Serialized Checkpoint Schema (`code/checkpoint.pt`)

`code/main.py:257` saves a dictionary via `torch.save({"model": net.state_dict(), "months": TRAIN}, ckpt)`:

- `"model"`: `OrderedDict` of model buffers (`mass`, `grid.*`, `weak_pde.grid.*`, `supg.*`) and trainable parameters (`source.*`, `diffusivity.*`).
- `"months"`: 4-tuple `(start_year, start_month, end_year, end_month)`.
- _Note on root `./checkpoint.pt`:_ The existing 28 MB file at the repository root holds 27 keys from an earlier model version (`months = (2022, 1, 2022, 4)`, 1-hidden-layer width-16 MLPs with 4/5 inputs, no `lambda_scale`, no `supg` buffers), so it is not directly compatible with the current `Model(..., SUPG=True)` state dict (`code/encoder.py` now uses 3 hidden layers of width 256 and 6 inputs).

### 5.3 Assumptions and Constraints

1. **Identical Grid & 3-Hourly Clock:** ERA5, EAC4, and `lsm.nc` share the exact `241 × 480` coordinate lattice (`docs/milestone/M2.md:125`). `load_range` asserts matching time counts per month (`code/utilize.py:83-84`).
2. **Coarse Reanalysis Resolution:** At $0.75^\circ$ spacing, one equatorial grid step is $\approx 83.4\text{ km}$. Predictions represent regional gridded averages, not street-level monitor readings (`docs/milestone/M2.md:127`).
3. **North-to-South Latitude & Periodic Longitude:** `EarthGrid` assumes `latitude` runs $+90^\circ \to -90^\circ$ and `longitude` wraps periodically (`0°` to `359.25°`). `load_range` and `land_mask` flip ascending latitude arrays (`code/utilize.py:40-41, 79-82`), and `residual_vector` enforces longitude periodicity via `torch.roll(..., -1, -1)` (`code/model.py:266`).
4. **Precision Separation:** Spatial grid geometry, mass, and PDE element operators use `float64` (`double`) to prevent spherical cancellation errors (`code/model.py:21, 271`), while time-series datasets and MLPs use `float32` to save memory (`code/utilize.py:17`; `code/encoder.py:26`).

---

## 6. Code Execution Logic

This section traces how the program actually runs in memory so you can mentally step through it line by line.

### 6.1 Startup Flow

When running `python code/main.py`, execution starts at `code/main.py:262-263` and proceeds strictly in order:

1. **Seed & Compute Device (`code/main.py:219-220`):** Fixes PyTorch RNG seed to `0` (`torch.manual_seed(0)`) and picks `"cuda"` if available, else `"cpu"`.
2. **Data & Model Construction (`code/main.py:221`):** `load_model(TRAIN, device)` instantiates `train_datasets(*TRAIN)` (printing frames, steps, grid shape, and `PM2.5` min/max) and unpacks the 9 tensors into `Model(*data(), SUPG=True).to(device)` (`code/main.py:28-38`):
   - `EarthGrid()` builds `(241, 480)` radian coordinates `phi`, `theta` and Cartesian `(x, y, z)` (`code/model.py:16-44`).
   - `Diffusivity()` and `SourceSink()` initialize `(241, 480)` zero scale matrices and 3-hidden-layer **width-256** MLPs (`code/encoder.py:5-64`).
   - `weak_pde()` builds triangular mesh vertex/area buffers (`code/model.py:93-96`).
   - `SUPG(self)` precomputes grid spacings and triangle reference gradients `grad_north`, `grad_south` (`code/SUPG.py:7-19`).
   - `_build_mass()` integrates lumped cell surface areas across all non-degenerate triangles and stores `self.mass` `(241, 480)` (`code/model.py:221, 236-250`).
3. **Adaptive Learning Rates & Optimizer (`code/main.py:223-239`):** `learning_rates(net)` runs frame `0` through both encoders (with `@torch.no_grad()`) and calculates initial step caps (`source_lr`, `lambda_lr`, `k_lr`) so the first Adam update does not move concentration or diffusivity abruptly (`code/main.py:164-185`). It then configures `torch.optim.Adam` with 4 parameter groups (encoder MLPs fixed at `lr = 1e-5`) and logs device, encoder width (`256`), start frames, rollout steps, and learning rates.
4. **Sequential Rollout Training Loop (`code/main.py:241`):** `train(net, opt)` steps chronologically from `t = 0` to `nstart - 1` (`pm2p5.shape[0] - ROLLOUT_STEPS`), rolling out `ROLLOUT_STEPS` 3-hour steps from frame `t`, optimizing `prediction_loss`, and printing `LOG_WINDOW`-step sliding averages every 50 steps (`code/main.py:188-215`).
5. **Scale Reporting & Evaluation (`code/main.py:242-254`):** Prints non-zero cell counts in `source_scale`, `lambda_scale`, and `k_scale`. Then `evaluate(net, "eval train-tail", tail=True)` scores the last `EVAL_STEPS` (120) start frames (or loads `EVAL` months if `EVAL` is set).
6. **Checkpoint Serialization (`code/main.py:256-259`):** Saves `{"model": net.state_dict(), "months": TRAIN}` to `code/checkpoint.pt`.

---

### 6.2 Core Business Workflows

#### Workflow A: One 3-Hour Forecast Step & Multi-Step Rollout (`advance` / `rollout` / `Model.C_predict`)

- **Scenario:** Starting from concentration at frame `t`, advance `PM2.5` by 3 hours ($\Delta t = 10{,}800\text{ s}$) — either once (`Model.C_predict`) or autoregressively for `ROLLOUT_STEPS` (`rollout` calling `advance`, `code/main.py:51-89`).

**Step-by-Step Walkthrough (Input → Processing → Output):**

##### 1. **Frame Extraction & Device Alignment (`assemble._frame`, `code/model.py:223-234`):**

- _Input:_ Full time-series CPU tensors `(N_frames, 241, 480)` and static `lsm` `(241, 480)`.
- _Processing:_ Indexes `[t + k]` when `ndim >= 3` and moves each 2D slice onto `self.mass.device` (`non_blocking=True`) if needed.
- _Output:_ Eight 2D `(241, 480)` meteorological/static slices on the model's device (`u, v, wind, blh, t2m, d2m, ssrd, lsm`), plus `conc` (`net._frame(net.pm2p5, t)` at `k = 0` or the previous forecast at `k > 0`).

##### 2. **Diffusivity Prediction (`Diffusivity.forward`, `code/encoder.py:66-69`):**

- _Input:_ 6 meteorological/static 2D fields (`blh`, `t2m`, `d2m`, `ssrd`, `wind`, `lsm`).
- _Processing:_ `features(...)` stacks them to `(241, 480, 6)`; the width-256 MLP outputs `(241, 480)`; multiplied by `k_scale` and passed through `F.softplus`.
- _Output:_ Strictly positive diffusivity map `K` of shape `(241, 480)` ($\text{m}^2/\text{s}$).

##### 3. **Source/Sink Tendency (`SourceSink.forward`, `code/encoder.py:41-51`):**

- _Input:_ Current concentration `conc` plus the same 6 features.
- _Processing:_ Width-256 MLP predicts `(y_L, y_lam)`; shifted by `raw_bias = 4.0`; `L = softplus(raw_L) / 10800` and `lam = sigmoid(raw_lam) * 0.5 / 10800`.
- _Output:_ Net rate `S = L - lam * conc` of shape `(241, 480)` ($\mu\text{g}/(\text{m}^3\cdot\text{s})$).

##### 4. **Matrix-Free Spatial Transport Residual (`assemble.residual_vector`, `code/model.py:255-340`):**

- _Input:_ 2D `conc`, `u`, `v`, `K`, timestep `h = 10800`.
- _Processing:_ Groups grid nodes into 239 north-based triangle bands (`rows 1..239` with apex in `2..240`) and 239 south-based triangle bands (`rows 1..239` with apex in `0..238`), wrapping longitude with `torch.roll(..., -1, -1)`. For each orientation:
  - Computes local $3 \times 3$ advection matrix `adv` using edge-midpoint wind averages.
  - Computes local $3 \times 3$ diffusion matrix `diff` using $\alpha_T, \beta_T$ metric weights.
  - If `self.SUPG` is `True`, adds `self.supg.SUPG_matrix(uu, vv, kk, vertex, base, h)` in **one vectorized call** across all 239 bands and 480 longitudes (`(239, 480, 3, 3)`, `code/model.py:307-309`).
  - Multiplies `-(adv + diff + supg) @ cc` and scatters vertex contributions back onto the `(241, 480)` grid via `torch.index_add`.
- _Output:_ Spatial residual vector `r(conc)` of shape `(241, 480)` in `conc.dtype`.

##### 5. **Explicit Euler Step & Positivity Clamp (`advance` / `Model.C_predict`, `code/main.py:72-74`, `code/model.py:358-359`):**

- _Input:_ `conc`, `S`, `r(conc)`, `net.mass`, `d_t = 10800`.
- _Processing:_ `(conc + d_t * (S + r(conc) / net.mass)).clamp_min(0)`.
- _Output:_ Next-step concentration $\widehat{C}_{t+k+1} \ge 0$ of shape `(241, 480)`. In `rollout`, `preds` stacks all `ROLLOUT_STEPS` forecasts into `(ROLLOUT_STEPS, 241, 480)` alongside observed `targets` (`code/main.py:88-89`).

**Concrete Worked Example (Verified Synthetic Run):**

Suppose we initialize an untrained `Model(..., SUPG=True)` with uniform wind blowing east-southeast (`u = 5.0 m/s`, `v = -2.0 m/s`), typical surface meteorology (`blh = 500 m`, `t2m = 285 K`, `d2m = 280 K`, `ssrd = 100 W/m²`, `lsm = 1.0`), a background concentration of `10.0` $\mu\text{g/m}^3$, and a square equatorial smoke plume of `50.0` $\mu\text{g/m}^3$ covering rows `118..122`, columns `238..242`:

| Step   | Quantity / Node                           | Observed Value / Shape                                  | Interpretation                                                                                              |
| ------ | ----------------------------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Start  | `pm2p5[0, 120, 240]` (plume center)       | `50.0` $\mu\text{g/m}^3$                                | Initial high concentration inside the plume                                                                 |
| Start  | `pm2p5[0, 120, 243]` (east edge neighbor) | `10.0` $\mu\text{g/m}^3$                                | Clean background cell immediately east of the plume                                                         |
| Step 2 | `K` (from `Diffusivity`, `k_scale=0`)     | `(241, 480)`, `0.6931` $\text{m}^2/\text{s}$ everywhere | $\operatorname{softplus}(0) = \ln 2 \approx 0.6931$                                                         |
| Step 3 | `S` (at background `C=10.0`, scales=0)    | `-6.646e-6` $\mu\text{g}/(\text{m}^3\cdot\text{s})$     | Untrained net sink is tiny ($\approx -0.072\,\mu\text{g/m}^3$ over 3 h)                                     |
| Step 4 | `SUPG_matrix` (batched north bands)       | `(239, 480, 3, 3)`, `torch.float64`                     | Streamline stabilization computed for all bands simultaneously                                              |
| Step 5 | `forward_step` at `(120, 240)`            | `-0.4315` $\mu\text{g/m}^3$                             | Center drops slightly due to local removal + diffusion                                                      |
| Step 5 | `forward_step` at `(120, 243)`            | `+19.7569` $\mu\text{g/m}^3$                            | Eastward wind ($5\text{ m/s} \times 10{,}800\text{ s} = 54\text{ km}$) pushes plume smoke into `(120, 243)` |
| Step 5 | `C_predict[120, 240]` / `[120, 243]`      | `49.5685` / `29.7569` $\mu\text{g/m}^3$                 | Plume center and downwind cell after 3 hours; `rollout` stacks into `(1, 241, 480)`                         |

---

#### Workflow B: One Training Optimization Step (`train`)

- **Scenario:** During training (`code/main.py:195-215`), update the width-256 shared MLPs and `(241, 480)` scale maps using the rollout prediction error against observed frames `t + 1 .. t + ROLLOUT_STEPS`.

**Step-by-Step Walkthrough (Input → Processing → Output):**

1. **Autoregressive Rollout (`code/main.py:196`):** Calls `pred, target = rollout(net, t)` (both `(ROLLOUT_STEPS, 241, 480)`).
2. **Loss & Sign Penalty (`prediction_loss`, `code/main.py:92-106, 197`):**
   - _Input:_ `pred`, observed `target`, normalized cell area `weight = net.mass / net.mass.sum()`.
   - _Processing:_ Computes element-wise Smooth L1 (`beta=1.0`, quadratic for $|e| < 1$, linear for $|e| \ge 1$), averages `(error * weight).sum() / len(pred)` across rollout frames, and adds `negative.square().mean()` across `source_scale`, `lambda_scale`, `k_scale`.
   - _Output:_ Total scalar `loss` and `penalty`.
3. **Numerical Guard (`code/main.py:198-199`):** Raises `FloatingPointError` immediately if `loss` becomes `NaN` or `Inf`.
4. **Backpropagation & Gradient Clipping (`code/main.py:200-203`):** Clears previous gradients, calls `loss.backward()`, clips total L2 gradient norm across all optimizer parameters to `1.0`, and executes `opt.step()`.
5. **Sliding-Window Metric Tracking (`code/main.py:206-215`):** Evaluates `l2`, `h1`, `rmse`, `mae`, `nmb`, `r2` on the final rollout step `pred[-1]` vs `target[-1]` via `scorer(net)`, appends values to `history` (`deque(maxlen=LOG_WINDOW)`), and prints sliding averages every `LOG_WINDOW = 50` steps and on the final step.

**Concrete Worked Example (Continuing the Plume Run):**
Suppose at `t = 1` the plume actually moved 1 grid cell east (`target = 48.0` in `[118:123, 239:244]`):

- `learning_rates(net)` computes `(source_lr = 0.01, lambda_lr = 0.01, k_lr = 0.0003859)`.
- `prediction_loss(preds, targets, weight, net)` produces `loss = 0.007155` and `penalty = 0.0` (all scales initialized at `0`).
- `evaluate(net, "synth")` produces: `l2 4.590443e+06`, `h1 1.105079e+02`, `rmse 0.2614`, `mae 0.0766`, `nmb -0.71%`, `r2 0.8612`.

#### Error and Exception Branches

| Condition                                           | Where Handled                               | Behavior                                                                                 |
| --------------------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Missing `.nc` file (monthly or `lsm.nc`)            | `code/read_datasets.py:17-18, 23-24, 29-30` | Raises `FileNotFoundError(path)` before loading                                          |
| Invalid month (`<1` or `>12`) or `start > end`      | `code/utilize.py:58-63`                     | Raises `ValueError`                                                                      |
| ERA5 vs. EAC4 frame count mismatch                  | `code/utilize.py:83-84`                     | Raises `ValueError` naming the mismatched month                                          |
| Negative concentrations or `ssrd` in raw data       | `code/utilize.py:22, 27`                    | Clamped to `0` (`clamp_min(0)`)                                                          |
| `NaN`/`Inf` in numpy/xarray inputs                  | `code/utilize.py:16`                        | Replaced with `0.0` _(Note: `torch.Tensor` inputs bypass `nan_to_num` at lines `12-13`)_ |
| Predicted concentration dips $< 0$ after Euler step | `code/model.py:359`, `code/main.py:74`      | Clamped to `0` via `.clamp_min(0)`                                                       |
| `NaN`/`Inf` loss during training                    | `code/main.py:198-199`                      | Raises `FloatingPointError(f"nonfinite loss at step {t}")`                               |
| Out-of-bounds frame index in dataset                | `code/utilize.py:124-125`                   | Raises `IndexError`                                                                      |

---

### 6.3 Error Handling and Logging

- **Logging mechanism:** There is no log file or `logging` module; all status updates are printed directly to standard output with `flush=True` (`code/main.py:32-37, 153-156, 211-215, 234-258`).
- **Diagnostic cadence:** Training logs track a `LOG_WINDOW = 50` step sliding average (`collections.deque(maxlen=50)`) printed at `step 0`, every 50 steps (`t % LOG_WINDOW == 0`), and on the final step (`t + 1 == nstart`).
- **Troubleshooting:** If training aborts with `FloatingPointError("nonfinite loss at step t")`, inspect the preceding printed `loss`, `neg`, and `h1` values to see whether scales drifted negative (`neg > 0`) or spatial gradients exploded (`h1` spiking) within the last 50 steps.

---

## 7. Core Functions, Classes, and Modules

Functions and classes below are ordered by **architectural centrality and call frequency**.

---

### 7.1 `Model` and `assemble` (`code/model.py:199-359`)

- **File location:** `code/model.py:199-359`
- **Plain-language purpose:** Holds the Earth grid, physics operators, neural networks, and dataset tensors in one PyTorch module, transfers single frames to the compute device on demand, and computes spatial tendencies or 3-hour forecasts.
- **Importance:** Central physics/ML container of the simulation; called at every rollout and training step (`code/main.py:73, 83`).

#### Class Overview (`assemble` / `Model`)

- **Attributes:**
  - `pm2p5, u, v, wind, blh, t2m, d2m, ssrd, lsm`: Stored references to the input data tensors (kept in CPU RAM).
  - `grid` (`EarthGrid`), `weak_pde` (`weak_pde`): Spherical grid and element math helpers.
  - `diffusivity` (`Diffusivity`), `source` (`SourceSink`): Width-256 neural closure modules.
  - `SUPG` (`bool`) and optional `supg` (`SUPG`): Vectorized streamline stabilization module when `SUPG=True`.
  - `mass` (`Tensor` buffer, `(241, 480)`, `float64`): Precomputed lumped surface area around each node.
- **Lifecycle:** Instantiate once via `Model(*data(), SUPG=True).to(device)` (`__init__` builds `mass` once), run `advance` / `C_predict` repeatedly across timesteps, and serialize parameters/buffers via `state_dict()`.

#### Key Method 1: `Model.C_predict(self, h, t=0)` (`code/model.py:357-359`)

- **Call relationships:** Tested in `code/test.py:134, 149`. Calls `_frame` (`223-234`) and `forward_step` (`342-354`). (During training/evaluation in `code/main.py`, `advance(net, conc, t)` performs the equivalent update from any passed `conc`.)

| Parameter | Type            | Required | Default | Description                               |
| --------- | --------------- | -------- | ------- | ----------------------------------------- |
| `h`       | `float` / `int` | Yes      | —       | Time step size in seconds (`d_t = 10800`) |
| `t`       | `int`           | No       | `0`     | Frame index into time-series fields       |

- **Return value:** `torch.Tensor` of shape `(241, 480)`, predicted non-negative `PM2.5` concentration ($\mu\text{g/m}^3$) at `t + 1`.
- **How it works:** `_frame` slices time `t` and moves it to `self.mass.device`; `forward_step` computes $\Delta t (S + r / M)$, adds it to frame `t`'s concentration, and clamps values below `0`:

```python
# Source: code/model.py:342-359
def forward_step(self, h, t=0):
    pm2p5 = self._frame(self.pm2p5, t)
    u = self._frame(self.u, t)
    v = self._frame(self.v, t)
    wind = self._frame(self.wind, t)
    blh = self._frame(self.blh, t)
    t2m = self._frame(self.t2m, t)
    d2m = self._frame(self.d2m, t)
    ssrd = self._frame(self.ssrd, t)
    lsm = self._frame(self.lsm, t)
    K = self.diffusivity(blh, t2m, d2m, ssrd, wind, lsm)        # (241, 480) > 0
    S = self.source(pm2p5, blh, t2m, d2m, ssrd, wind, lsm)      # (241, 480) net rate
    return h * (S + self.residual_vector(pm2p5, u, v, K, h) / self.mass_vector())

class Model(assemble):
    def C_predict(self, h, t=0):
        return (self._frame(self.pm2p5, t) + self.forward_step(h, t)).clamp_min(0)
```

#### Key Method 2: `assemble.residual_vector(self, C, u, v, K, h=d_t)` (`code/model.py:255-340`)

- **Call relationships:** Called by `forward_step` (`code/model.py:354`), `advance` (`code/main.py:73`), and `test_UT5` (`code/test.py:86, 89`). Calls `weak_pde.test_function` and `SUPG.SUPG_matrix` (if `self.SUPG`).

| Parameter | Type                  | Required | Default         | Description                                         |
| --------- | --------------------- | -------- | --------------- | --------------------------------------------------- |
| `C`       | `Tensor` `(241, 480)` | Yes      | —               | Surface `PM2.5` concentration ($\mu\text{g/m}^3$)   |
| `u`       | `Tensor` `(241, 480)` | Yes      | —               | Eastward 10 m wind ($\text{m/s}$)                   |
| `v`       | `Tensor` `(241, 480)` | Yes      | —               | Northward 10 m wind ($\text{m/s}$)                  |
| `K`       | `Tensor` `(241, 480)` | Yes      | —               | Horizontal eddy diffusivity ($\text{m}^2/\text{s}$) |
| `h`       | `float` / `int`       | No       | `d_t` (`10800`) | Time step passed to `SUPG_matrix`                   |

- **Return value:** `torch.Tensor` of shape `(241, 480)` in `C.dtype`, representing $-(A + D [+ \text{SUPG}]) C$.
- **How it works:**
  1. Fetches constant triangle basis gradients `grad_north` (`gap < 0`, base on row `i`, apex on `i+1`) and `grad_south` (`gap > 0`, base on row `i+1`, apex on `i`) (`code/model.py:261-262`).
  2. Builds 3-vertex tuples `(A, B, C)` across all 239 active latitude bands and 480 periodic longitudes (`torch.roll(..., -1, -1)` wraps column `479` to `0`) (`264-266`).
  3. Inside `local(...)`, converts inputs to `float64`, computes edge-midpoint velocities (`u_mid, v_mid`), forms element advection `adv` (`3×3`), diffusion `diff` (`3×3` via directional stiffness $\alpha, \beta$), adds batched `self.supg.SUPG_matrix(uu, vv, kk, vertex, base, h)` if `self.SUPG` is `True`, and multiplies `-op @ cc` (`268-310`).
  4. Scatters vertex residuals back to global `(241, 480)` rows via `place` (`torch.index_add`) (`312-340`).

- **Usage Example:**

```python
# Input: 2-frame synthetic tensors of shape (2, 241, 480) and lsm (241, 480)
net = Model(pm2p5, u, v, wind, blh, t2m, d2m, ssrd, lsm, SUPG=True)
with torch.no_grad():
    pred = net.C_predict(10800, t=0)
# Expected output: tensor of shape (241, 480), all values >= 0.0
```

---

### 7.2 `SourceSink` (`code/encoder.py:19-51`)

- **File location:** `code/encoder.py:19-51`
- **Plain-language purpose:** Predicts how much `PM2.5` is locally created ($L$) or removed ($\lambda C$) per second at each grid cell based on local weather and land/sea cover.
- **Importance:** Models all non-transport physical/chemical processes (`emissions - deposition`).
- **Call relationships:** Instantiated in `assemble.__init__` (`code/model.py:213`), called by `assemble.forward_step` (`code/model.py:353`) and `advance` (`code/main.py:71`), and queried by `learning_rates` and `scales` (`code/main.py:43, 171-183`).
- **Attributes:** `source_scale` `(241, 480)` `Parameter` (zeros), `lambda_scale` `(241, 480)` `Parameter` (zeros), `step = 10800.0`, `raw_bias = 4.0`, `max_removal = 0.5`, `encoder = mlp(6, 2)` (3 hidden layers of width `256`, SiLU, 133,890 parameters).

#### `SourceSink.forward(self, pm2p5, blh, t2m, d2m, ssrd, wind, lsm)`

| Parameter | Type                  | Required | Default | Description                                       |
| --------- | --------------------- | -------- | ------- | ------------------------------------------------- |
| `pm2p5`   | `Tensor` `(241, 480)` | Yes      | —       | Current `PM2.5` concentration ($\mu\text{g/m}^3$) |
| `blh`     | `Tensor` `(241, 480)` | Yes      | —       | Boundary-layer height ($\text{m}$)                |
| `t2m`     | `Tensor` `(241, 480)` | Yes      | —       | 2 m air temperature ($\text{K}$)                  |
| `d2m`     | `Tensor` `(241, 480)` | Yes      | —       | 2 m dewpoint temperature ($\text{K}$)             |
| `ssrd`    | `Tensor` `(241, 480)` | Yes      | —       | Surface solar flux ($\text{W/m}^2$)               |
| `wind`    | `Tensor` `(241, 480)` | Yes      | —       | Scalar 10 m wind speed ($\text{m/s}$)             |
| `lsm`     | `Tensor` `(241, 480)` | Yes      | —       | Land-sea mask (`1` land, `0` sea)                 |

- **Return value:** `torch.Tensor` `(241, 480)` net rate $S = L - \lambda C$ in $\mu\text{g}/(\text{m}^3\cdot\text{s})$.
- **How it works:** Stacks the 6 non-concentration features, passes them through `self.encoder`, multiplies each channel by its per-cell scale minus `4.0`, then constrains emission $L \ge 0$ (`softplus`) and removal fraction $\lambda \Delta t \in (0, 0.5)$ (`sigmoid`):

```python
# Source: code/encoder.py:41-51
def forward(self, pm2p5, blh, t2m, d2m, ssrd, wind, lsm):
    x = features(blh, t2m, d2m, ssrd, wind, lsm)
    x = x.to(self.encoder[0].weight)
    y_L, y_lam = self.encoder(x).unbind(-1)
    # L is μg/m³/s. The shift keeps a fresh run near zero. λ stays
    # below half a step, so explicit removal cannot cross zero by itself.
    raw_L = self.source_scale * y_L - self.raw_bias
    raw_lam = self.lambda_scale * y_lam - self.raw_bias
    L = torch.nn.functional.softplus(raw_L) / self.step
    lam = torch.sigmoid(raw_lam) * (self.max_removal / self.step)
    return L - lam * pm2p5
```

- **Usage Example:**

```python
# Input: uniform fields (pm2p5=10.0, blh=500, t2m=285, d2m=280, ssrd=100, wind=5.385, lsm=1.0)
S = SourceSink()(pm2p5, blh, t2m, d2m, ssrd, wind, lsm)
# Expected output (untrained, scale=0): shape (241, 480), constant -6.6464e-06 ug/(m^3*s)
```

---

### 7.3 `Diffusivity` (`code/encoder.py:54-69`)

- **File location:** `code/encoder.py:54-69`
- **Plain-language purpose:** Predicts how strongly sub-grid atmospheric turbulence spreads `PM2.5` horizontally at each grid cell.
- **Importance:** Guarantees positive diffusivity $K > 0$ so the diffusion PDE remains stable and smooths gradients rather than blowing up.
- **Call relationships:** Instantiated in `assemble.__init__` (`code/model.py:212`), called in `assemble.forward_step` (`code/model.py:352`) and `advance` (`code/main.py:70`), and queried by `learning_rates` and `scales` (`code/main.py:43, 176`).
- **Attributes:** `k_scale` `(241, 480)` `Parameter` (zeros), `encoder = mlp(6, 1)` (3 hidden layers of width `256`, SiLU, 133,633 parameters).

#### `Diffusivity.forward(self, blh, t2m, d2m, ssrd, wind, lsm)`

| Parameter                        | Type                       | Required | Default | Description                               |
| -------------------------------- | -------------------------- | -------- | ------- | ----------------------------------------- |
| `blh, t2m, d2m, ssrd, wind, lsm` | `Tensor` `(241, 480)` each | Yes      | —       | Local meteorological and land-mask fields |

- **Return value:** `torch.Tensor` `(241, 480)`, strictly positive eddy diffusivity $K > 0$ ($\text{m}^2/\text{s}$).
- **How it works:** Stacks the 6 features, runs `self.encoder(x).squeeze(-1)`, scales pointwise by `k_scale`, and applies `F.softplus(...)`. Before training (`k_scale = 0`), outputs $\operatorname{softplus}(0) = \ln 2 \approx 0.6931\text{ m}^2/\text{s}$ everywhere (`code/encoder.py:66-69`).
- **Usage Example:**

```python
K = Diffusivity()(blh, t2m, d2m, ssrd, wind, lsm)
# Expected output (untrained, k_scale=0): shape (241, 480), constant 0.6931 m^2/s
```

---

### 7.4 `SUPG` (`code/SUPG.py:6-59`)

- **File location:** `code/SUPG.py:6-59`
- **Plain-language purpose:** Adds vectorized streamline-aligned stabilization across triangle bands so strong winds do not produce numerical ripples.
- **Importance:** Essential for stability when running explicit Euler steps (`d_t = 10800`) on global winds (`SUPG=True` in `code/main.py:38`).
- **Call relationships:** Instantiated inside `assemble.__init__` (`code/model.py:217-219`); `SUPG_matrix` is called once for all north bands and once for all south bands inside `assemble.residual_vector` (`code/model.py:307-309`).
- **Attributes:** Plain reference `model` (bypassing `nn.Module` registration to avoid `.to()` infinite loops, `code/SUPG.py:9-10`), `d_theta`, `delta_phi`, `arc`, `metric`, and buffers `grad_north`, `grad_south`.

#### `SUPG.SUPG_matrix(self, u, v, K, vertex_lat, base_lat, d_t)`

| Parameter    | Type                       | Required | Default | Description                                                           |
| ------------ | -------------------------- | -------- | ------- | --------------------------------------------------------------------- |
| `u`          | `Tensor` `(..., 480, 3)`   | Yes      | —       | Triangle vertex eastward winds ($\text{m/s}$) across one or all bands |
| `v`          | `Tensor` `(..., 480, 3)`   | Yes      | —       | Triangle vertex northward winds ($\text{m/s}$)                        |
| `K`          | `Tensor` `(..., 480, 3)`   | Yes      | —       | Triangle vertex diffusivity ($\text{m}^2/\text{s}$)                   |
| `vertex_lat` | `Tensor` `(...,)` / scalar | Yes      | —       | Latitude(s) $\phi_{\text{vert}}$ (radians) of apex `C`                |
| `base_lat`   | `Tensor` `(...,)` / scalar | Yes      | —       | Latitude(s) $\phi_{\text{base}}$ (radians) of base `AB`               |
| `d_t`        | `float` / `int`            | Yes      | —       | Time step in seconds (`10800`)                                        |

- **Return value:** `torch.Tensor` `(..., 480, 3, 3)` stabilization operator added to `adv + diff` in `residual_vector`.
- **How it works:**
  1. `_cos_edge(...)` stacks `cos(base_lat)` and `cos(mid)` along the trailing dimension (`code/SUPG.py:21-25`).
  2. `tau(...)` computes effective zonal mesh width $h_T = R\,\Delta\theta\,\cos\phi_h$ at centroid latitude and broadcasts stabilization timescale $\tau_T = (4/\Delta t^2 + 4|\bar{\mathbf{u}}|^2/h_T^2 + 16\bar{K}^2/h_T^4)^{-1/2}$ (`27-36`).
  3. `gradient_matrix(...)` uses `torch.where(vertex_lat > base_lat, self.grad_north, self.grad_south)` to select triangle gradients element-wise and computes $\mathbf{u}_m \cdot \nabla_S N_j$ at the three edge midpoints `AB, BC, CA` (`38-52`). Note: `SUPG` names the `gap > 0` gradient `grad_north`, opposite to `assemble.residual_vector`'s naming, so `vertex_lat > base_lat` selects the mathematically matching gradient.
  4. Sums weighted outer products $\tau_T W_T \sum_m \cos\phi_m\, q_m q_m^\top$ (`54-59`).

- **Usage Example:**

```python
# Input: all 239 north bands of vertex wind/diffusivity (239, 480, 3) and latitude vectors (239,)
phi = net.grid.phi[:, 0]
supg_mat = net.supg.SUPG_matrix(u_north, v_north, K_north, phi[2:241], phi[1:240], d_t)
# Expected output: tensor of shape (239, 480, 3, 3), dtype torch.float64
```

---

### 7.5 `EarthGrid` and `weak_pde` (`code/model.py:15-196`)

- **File location:** `code/model.py:15-196`
- **Plain-language purpose:** Define the global $0.75^\circ$ coordinate lattice on a sphere (`EarthGrid`) and single-triangle finite-element formulas (`weak_pde`).
- **Importance:** Provides exact spherical angles, areas, basis gradients, and quadrature rules reused by `assemble`, `SUPG`, `L2Norm`, and `H1Seminorm`.
- **Call relationships:** Instantiated inside `assemble.__init__` (`code/model.py:211, 214`); `test_function` is called by `residual_vector` (`261-262`) and `SUPG.__init__` (`16-17`); `lumped_mass` is called by `_build_mass` (`243, 247`).
- **Key methods:**
  - `EarthGrid.triangles()` (`56-89`): Builds 230,400 triangle vertex coordinate tensors and exact areas `triangle_area` (`46-54`).
  - `weak_pde.test_function(vertex_lat, base_lat)` (`98-120`): Returns edge-midpoint basis values `N` (`3×3`) and constant parametric derivatives `grad` (`3×2`).
  - `weak_pde.lumped_mass(vertex_lat, base_lat)` (`122-134`): Returns `(M_A, M_B, M_C)` vertex surface areas via 3-point edge-midpoint quadrature.
  - _(Note: `weak_pde.advection_matrix` and `diffusion_matrix` at lines `136-196` implement single-triangle operators, though `advection_matrix` references an undefined `self.device`; `assemble.residual_vector` computes batched operators directly instead of calling them.)_

---

### 7.6 `advance`, `rollout`, `prediction_loss`, and `learning_rates` (`code/main.py:51-106, 164-185`)

#### `advance(net, conc, t)` and `rollout(net, t)` (`code/main.py:51-89`)

- **Plain-language purpose:** `advance` steps any 2D concentration field `conc` forward by 3 hours using frame `t`'s wind and weather; `rollout` chains `advance` for `ROLLOUT_STEPS` consecutive steps starting from observed `net.pm2p5[t]`.
- **Importance:** Decouples the evolving concentration state from `net.pm2p5`, enabling autoregressive multi-step training and evaluation without altering `Model`.
- **Call relationships:** `rollout` is called by `train` (`code/main.py:196`) and `evaluate` (`code/main.py:149`); `rollout` calls `advance`, which calls `net._frame`, `net.diffusivity`, `net.source`, and `net.residual_vector`.

```python
# Source: code/main.py:77-89
def rollout(net, t):
    conc = net._frame(net.pm2p5, t)
    preds = []
    for k in range(ROLLOUT_STEPS):
        conc = advance(net, conc, t + k)
        preds.append(conc)
    preds = torch.stack(preds)
    return preds, net.pm2p5[t + 1 : t + 1 + ROLLOUT_STEPS].to(preds)
```

#### `prediction_loss(pred, target, weight, net)` (`code/main.py:92-106`)

- **Plain-language purpose:** Measures Smooth L1 error averaged across rollout frames and weighted by each grid cell's real surface area, plus a penalty if any scale matrix goes negative.
- **Call relationships:** Called once per training iteration in `train` (`code/main.py:197`); calls `scales(net)`.

| Parameter | Type                                 | Required | Default | Description                                               |
| --------- | ------------------------------------ | -------- | ------- | --------------------------------------------------------- |
| `pred`    | `Tensor` `(ROLLOUT_STEPS, 241, 480)` | Yes      | —       | Rolled-out `PM2.5` predictions for frames `t+1 .. t+K`    |
| `target`  | `Tensor` `(ROLLOUT_STEPS, 241, 480)` | Yes      | —       | Observed `PM2.5` ground truth for frames `t+1 .. t+K`     |
| `weight`  | `Tensor` `(241, 480)`                | Yes      | —       | Normalized cell area (`net.mass / net.mass.sum()`)        |
| `net`     | `Model`                              | Yes      | —       | Network holding `source_scale`, `lambda_scale`, `k_scale` |

- **Return value:** Tuple `(total_loss, penalty)` (both scalar `Tensor`s).

#### `learning_rates(net)` (`code/main.py:164-185`)

- **Plain-language purpose:** Automatically picks safe initial Adam step sizes for `source_scale`, `lambda_scale`, and `k_scale` based on frame `0` encoder magnitudes.
- **Importance:** Keeps Adam's first update from jumping concentration or diffusivity too aggressively (`0.01` cap for `source`/`lambda`, `0.001` cap for `k_scale`).
- **Call relationships:** Called once in `main()` (`code/main.py:223`).
- **Return value:** `(source_lr, lambda_lr, k_lr)` (`tuple[float, float, float]`).

- **Usage Example:**

```python
# Input: synthetic plume model (ROLLOUT_STEPS=1)
preds, targets = rollout(net, 0)
w = net.mass / net.mass.sum()
loss, penalty = prediction_loss(preds, targets, w, net)
lrs = learning_rates(net)
# Expected output: loss ~ 0.007155, penalty = 0.0, lrs = (0.01, 0.01, 0.0003859)
```

---

### 7.7 `train` and `evaluate` (`code/main.py:135-157, 188-215`)

#### `train(net, opt)` (`code/main.py:188-215`)

- **Plain-language purpose:** Runs one chronological pass over all `start_frames(net)` start times, rolling out `ROLLOUT_STEPS`, updating parameters, and logging `LOG_WINDOW`-step sliding averages.
- **Call relationships:** Called by `main()` (`code/main.py:241`); calls `start_frames`, `rollout`, `prediction_loss`, `scorer`, and `opt.step()`.

| Parameter | Type                    | Required | Default | Description                            |
| --------- | ----------------------- | -------- | ------- | -------------------------------------- |
| `net`     | `Model`                 | Yes      | —       | Initialized model on target device     |
| `opt`     | `torch.optim.Optimizer` | Yes      | —       | Adam optimizer with 4 parameter groups |

- **Return value:** `None` (mutates `net` parameters in place and prints logs).

#### `evaluate(net, label, tail=False)` (`code/main.py:135-157`)

- **Plain-language purpose:** Evaluates `ROLLOUT_STEPS`-ahead forecasts over `EVAL_STEPS` start frames (from the start or tail of `net`) without updating weights, prints formatted scores, and returns the mean dictionary.
- **Call relationships:** Called by `main()` (`code/main.py:250, 254`); calls `start_frames`, `scorer`, `rollout`, and `format_scores`.

| Parameter | Type    | Required | Default | Description                                              |
| --------- | ------- | -------- | ------- | -------------------------------------------------------- |
| `net`     | `Model` | Yes      | —       | Model containing evaluation time series                  |
| `label`   | `str`   | Yes      | —       | Prefix printed on the summary line (`"eval train-tail"`) |
| `tail`    | `bool`  | No       | `False` | If `True`, evaluates the last `EVAL_STEPS` start frames  |

- **Return value:** `dict` with keys `"l2"`, `"h1"`, `"rmse"`, `"mae"`, `"nmb"`, `"r2"`.

- **Usage Example:**

```python
# Input: initialized Model with 2 frames (1 step)
metrics = evaluate(net, "synth", tail=False)
# Expected output (synthetic plume): l2 4.590443e+06, h1 1.105079e+02, rmse 0.2614, mae 0.0766, nmb -0.71%, r2 0.8612
```

---

### 7.8 `load_range`, `train_datasets` (`code/utilize.py:73-155`), and `DataSet` (`code/read_datasets.py:10-71`)

- **File locations:** `code/utilize.py:73-155`, `code/read_datasets.py:10-71`
- **Plain-language purpose:** Read monthly NetCDF weather, `PM2.5`, and `lsm.nc` from disk, convert units, ensure north-to-south orientation, and serve tensors to `Model`.
- **Call relationships:** `main.load_model` → `train_datasets` / `test_datasets` → `load_range` → `iter_months`, `DataSet`, `source_inputs`, `wind_speed`, `land_mask`.

| Function / Class             | Parameters                        | Return Value                                                                      | Failure Modes                                                                                      |
| ---------------------------- | --------------------------------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `DataSet(Year, Month)`       | `Year: int, Month: int`           | Reader with `get_ERA5_data()`, `get_EAC4_data()`, `get_lsm_data()`                | `FileNotFoundError` when `.nc` is missing (currently points to `code/data/` and `EAC4_DIR/lsm.nc`) |
| `load_range(sy, sm, ey, em)` | 4 `int`s (start/end year & month) | 9-tuple of tensors `(pm2p5, u, v, wind, blh, t2m, d2m, ssrd, lsm)`                | `ValueError` on bad range or mismatched time length; `FileNotFoundError` under current paths       |
| `train_datasets(...)`        | Same 4 `int`s                     | `nn.Module` yielding `(inputs_t, target_t+1)` via `[t]` and full 9-tuple via `()` | `IndexError` on out-of-range `[t]`                                                                 |

- **Usage Example:**

```python
# Input: January 2022 NetCDF files (once ROOT points to project root data/)
ds = DataSet(2022, 1)
era = ds.get_ERA5_data()    # dimensions: time=248, latitude=241, longitude=480
eac = ds.get_EAC4_data()    # variable: pm2p5 (kg/m^3)
```

---

### 7.9 `L2Norm`, `H1Seminorm`, and `ml_errors` (`code/evaluation.py:25-155`)

- **File location:** `code/evaluation.py:25-155`
- **Plain-language purpose:** Compute continuous spherical surface error integrals (`L2Norm` for concentration error, `H1Seminorm` for spatial gradient error) and area-weighted regression metrics (`ml_errors`).
- **Call relationships:** Instantiated inside `scorer(net)` (`code/main.py:111`), evaluated at every training step (`code/main.py:206`) and evaluation step (`code/main.py:150`).
- **Key methods:**
  - `L2Norm(model).l2_error(C_predict, C_reference)`: Computes $\sqrt{\int_{\mathbb{S}^2_R} (C_{\text{pred}} - C_{\text{ref}})^2\, dA}$ in `float64`.
  - `H1Seminorm(model).h1_error(C_predict, C_reference)`: Computes $\sqrt{\int_{\mathbb{S}^2_R} |\nabla_S(C_{\text{pred}} - C_{\text{ref}})|^2\, dA}$ in `float64`, skipping degenerate polar-base triangles (`|cos(base)| <= 1e-8`).
  - `ml_errors(model)(C_predict, C_reference)`: Computes **area-weighted** (using `model.mass / model.mass.sum()`) `rmse`, `mae`, `nmb` (percentage bias), and `r2` ($R^2$) in `float64` (`code/evaluation.py:133-155`).

- **Usage Example:**

```python
# Input: forecast pred and reference target of shape (241, 480)
l2 = L2Norm(net).l2_error(pred, target)         # ~ 4.590443e6 on synthetic plume
h1 = H1Seminorm(net).h1_error(pred, target)     # ~ 110.5079 on synthetic plume
scores = ml_errors(net)(pred, target)           # {'rmse': 0.2614, 'mae': 0.0766, 'nmb': -0.7137, 'r2': 0.8612}
```

---

### 7.10 Complete Function and Module Call Graph

```mermaid
flowchart TD
    M_MAIN["code/main.py: main()"] --> M_LM["code/main.py: load_model()"]
    M_MAIN --> M_LR["code/main.py: learning_rates()"]
    M_MAIN --> M_TR["code/main.py: train()"]
    M_MAIN --> M_SC["code/main.py: scales()"]
    M_MAIN --> M_EV["code/main.py: evaluate()"]

    M_LM --> U_TD["code/utilize.py: train_datasets / test_datasets"]
    U_TD --> U_LR["code/utilize.py: load_range()"]
    U_LR --> U_IM["code/utilize.py: iter_months()"]
    U_LR --> R_DS["code/read_datasets.py: DataSet.get_ERA5_data / get_EAC4_data"]
    U_LR --> U_SI["code/utilize.py: source_inputs() -> pm2p5_ug(), ssrd_wm2()"]
    U_LR --> U_WS["code/utilize.py: wind_speed()"]
    U_LR --> U_LM["code/utilize.py: land_mask() -> DataSet.get_lsm_data()"]

    M_LM --> MD_INIT["code/model.py: Model.__init__() [assemble]"]
    MD_INIT --> MD_EG["code/model.py: EarthGrid()"]
    MD_INIT --> MD_DF["code/encoder.py: Diffusivity() -> mlp(6, 1, width=256)"]
    MD_INIT --> MD_SS["code/encoder.py: SourceSink() -> mlp(6, 2, width=256)"]
    MD_INIT --> MD_WP["code/model.py: weak_pde() -> EarthGrid.triangles()"]
    MD_INIT --> SP_INIT["code/SUPG.py: SUPG()"]
    MD_INIT --> MD_MASS["code/model.py: assemble._build_mass() -> weak_pde.lumped_mass()"]
    SP_INIT --> MD_TF["code/model.py: weak_pde.test_function()"]

    M_LR --> E_FEAT["code/encoder.py: features()"]
    M_LR --> M_RMS["code/main.py: rms()"]

    M_TR --> M_SF["code/main.py: start_frames()"]
    M_TR --> M_SCR["code/main.py: scorer()"]
    M_TR --> M_ROL["code/main.py: rollout()"]
    M_TR --> M_PL["code/main.py: prediction_loss()"]
    M_TR --> M_FMT["code/main.py: format_scores()"]

    M_EV --> M_SF
    M_EV --> M_SCR
    M_EV --> M_ROL
    M_EV --> M_FMT

    M_SCR --> EV_L2["code/evaluation.py: L2Norm()"]
    M_SCR --> EV_H1["code/evaluation.py: H1Seminorm()"]
    M_SCR --> EV_ML["code/evaluation.py: ml_errors(net)"]

    M_ROL --> M_ADV["code/main.py: advance()"]
    M_ADV --> MD_FR["code/model.py: assemble._frame()"]
    M_ADV --> MD_DF
    M_ADV --> MD_SS
    M_ADV --> MD_RV["code/model.py: assemble.residual_vector()"]
    MD_RV --> MD_TF
    MD_RV --> SP_MAT["code/SUPG.py: SUPG_matrix()"]
    SP_MAT --> SP_GM["code/SUPG.py: gradient_matrix() -> _cos_edge()"]
    SP_MAT --> SP_TAU["code/SUPG.py: tau()"]
```
