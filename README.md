# Global PM2.5 Advection–Diffusion Model

A hybrid physics–machine learning model that forecasts global surface $\text{PM}_{2.5}$ concentrations on a $0.75^\circ$ spherical grid by coupling a weak-form finite-element transport solver with neural sub-grid closures.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-ee4c2c)

## Overview

Forecasting global fine particulate matter ($\text{PM}_{2.5}$, airborne particles with diameter $\le 2.5\,\mu\text{m}$) requires capturing both large-scale atmospheric transport and local chemical/emission processes. Purely statistical machine learning models do not enforce conservation or wind-driven transport laws across shifting weather regimes, while standalone numerical solvers struggle to represent unresolved local emissions, deposition, and turbulent mixing without manual parameter tuning.

What differentiates this implementation is its **weak-form** (integral) spherical **finite-element method (FEM)** discretization on a $0.75^\circ \times 0.75^\circ$ triangulated globe paired with lightweight pointwise neural parameterizations. Using an integral formulation over triangular elements avoids singular second derivatives and polar cell distortion near $\pm 90^\circ$ latitude, while **row-sum mass lumping** (diagonalizing the mass matrix) and matrix-free tensor assembly eliminate large sparse linear solves. Instead of replacing the governing partial differential equation (PDE), two **multilayer perceptrons (MLPs)** and per-grid-cell scaling maps predict only physically constrained sub-grid diffusivity and net source/sink rates.

## Key Features

- **Spherical $0.75^\circ$ Finite-Element Mesh (`EarthGrid`, `weak_pde`):** Discretizes the closed sphere ($R = 6.371 \times 10^6\,\text{m}$) into a $241 \times 480$ latitude–longitude grid (`115,680` nodes) with periodic longitude wrapping, `float64` metric factors, and exact spherical triangle area quadrature.
- **Matrix-Free Weak-Form Transport (`assemble`, `Model`):** Evaluates **advection** (bulk transport by resolved 10 m winds) and **diffusion** (turbulent spreading) across all `239` active latitude bands and `480` longitudes in two batched tensor passes (`north` and `south` triangles), omitting degenerate polar-base strips.
- **Vectorized SUPG Stabilization (`SUPG`):** Applies Streamline Upwind Petrov–Galerkin stabilization along wind streamlines in a single batched `float64` pass to suppress numerical oscillations in advection-dominated (high-wind) regions without blurring cross-wind gradients.
- **Physically Constrained Neural Closures (`Diffusivity`, `SourceSink`):** Uses shared 3-hidden-layer, width-256 `SiLU` MLPs plus learnable `(241, 480)` per-cell scale parameters to map 6 local inputs (`blh`, `t2m`, `d2m`, `ssrd`, `wind`, `lsm`) to strictly positive diffusivity $K > 0$ (via `softplus`) and structured source/sink tendency $S = L - \lambda C$ with $L > 0$ and bounded removal $\lambda\,\Delta t < 0.5$.
- **CPU-RAM Streaming & Multi-Step Rollout (`train`, `rollout`, `advance`):** Keeps multi-month NetCDF tensors in system RAM and streams individual 2D frames to CUDA or CPU on demand, supporting 1-step and autoregressive multi-step forecasting (`ROLLOUT_STEPS`) with area-weighted Smooth L1 loss, negative-scale penalties, adaptive per-field initial learning rates, and gradient-norm clipping (`1.0`).
- **Continuous PDE & Area-Weighted ML Metrics (`L2Norm`, `H1Seminorm`, `ml_errors`):** Evaluates global continuous $L^2$ error and $H^1$ gradient seminorm alongside surface-area-weighted `RMSE`, `MAE`, Normalized Mean Bias (`NMB`), and $R^2$ so small polar cells do not skew global scores.

## Requirements / Prerequisites

- **Supported OS:** Linux, macOS, and Windows
- **Python Runtime:** Python `3.12` or `3.13`.
- **Python Dependencies** (pinned in [requirements.txt](requirements.txt)):
  - `numpy==2.5.4`
  - `pandas==3.0.6`
  - `xarray==2026.9.0`
  - `netCDF4==1.7.4`
  - `torch==2.14.1+cu130` (from `https://download.pytorch.org/whl/cu130`; use standard PyPI `torch` on CPU-only/macOS systems)
- **Hardware / Compute:** NVIDIA GPU with CUDA 13.0 for GPU acceleration, or CPU fallback (`Model` automatically selects `cuda` if available, else `cpu`).
- **External Accounts / API Keys:** A free Copernicus Climate Data Store (CDS) / Atmosphere Data Store (ADS) account and API key (`~/.cdsapirc`) are required only if downloading raw **reanalysis** data (historical gridded reconstructions combining observations with atmospheric models) yourself via `cdsapi`.

### Installation

```bash
git clone https://github.com/xiubin-cui/Data-Driven-Air-Quality-Analysis-and-Spatiotemporal-Prediction.git
cd Data-Driven-Air-Quality-Analysis-and-Spatiotemporal-Prediction

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# CUDA 13.0 environment (Linux / Windows):
pip install -r requirements.txt

# CPU-only or macOS alternative (if +cu130 wheel is unavailable):
# pip install numpy==2.5.4 pandas==3.0.6 xarray==2026.9.0 netCDF4==1.7.4 torch
```

## Data Source

The model consumes two global gridded reanalysis products from ECMWF (European Centre for Medium-Range Weather Forecasts) on an identical `0.75° × 0.75°` regular latitude–longitude grid (`241` latitudes from `90.0°` to `-90.0°`, `480` longitudes from `0.0°` to `359.25°`) at 3-hourly UTC intervals (`00:00`, `03:00`, …, `21:00` UTC):

1. **ERA5 Single-Level Reanalysis:** <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download>
   - Provides 10 m wind components (`u10`, `v10`), near-surface meteorology (`t2m`, `d2m`, `blh`, `ssrd`, plus unused `tp`), and the static land-sea mask (`lsm`).
2. **CAMS Global Reanalysis (EAC4):** <https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4?tab=overview>
   - Provides near-surface $\text{PM}_{2.5}$ mass concentration (`pm2p5`), used as initial state $C_t$ and ground-truth target $C_{t+1}$.

### Expected Directory Layout and File Parameters

`code/read_datasets.py` resolves paths relative to the repository root and expects CF-1.7 NetCDF-4 (`.nc`) files arranged as follows:

```text
data/
├── lsm.nc                              # Static land-sea mask (241 x 480, float32, ~473 KB)
├── era5_3h_0p75/
│   └── era5_3h_0p75_YYYYMM.nc          # Monthly ERA5 3-hourly cube (~297-329 MB/month)
└── eac4_pm2p5/
    └── pm2p5_YYYYMM.nc                 # Monthly EAC4 3-hourly PM2.5 cube (~99-109 MB/month)
```

| Dataset | NetCDF Variable | Raw Units                              | GRIB Param ID | Dimensions         | Model Role & Preprocessing (`code/utilize.py`)                                     |
| ------- | --------------- | -------------------------------------- | ------------- | ------------------ | ---------------------------------------------------------------------------------- |
| EAC4    | `pm2p5`         | $\text{kg}\,\text{m}^{-3}$             | `210073`      | `(time, 241, 480)` | Clamped $\ge 0$ and scaled by $10^9$ to $\mu\text{g}\,\text{m}^{-3}$ (`pm2p5_ug`)  |
| ERA5    | `u10`, `v10`    | $\text{m}\,\text{s}^{-1}$              | `165`, `166`  | `(time, 241, 480)` | 10 m eastward/northward wind for advection; $\sqrt{u^2+v^2}$ (`wind_speed`)        |
| ERA5    | `t2m`, `d2m`    | $\text{K}$                             | `167`, `168`  | `(time, 241, 480)` | 2 m air and dewpoint temperatures (`NaN` $\to 0$)                                  |
| ERA5    | `blh`           | $\text{m}$                             | `159`         | `(time, 241, 480)` | Boundary-layer height (`NaN` $\to 0$)                                              |
| ERA5    | `ssrd`          | $\text{J}\,\text{m}^{-2}$ (3 h accum.) | `169`         | `(time, 241, 480)` | Clamped $\ge 0$ and divided by `10800.0` to $\text{W}\,\text{m}^{-2}$ (`ssrd_wm2`) |
| ERA5    | `tp`            | $\text{m}$ (3 h accum.)                | `228`         | `(time, 241, 480)` | Checked by `test_FT1`; not passed to `Model`                                       |
| ERA5    | `lsm`           | `(0 - 1)`                              | `172`         | `(241, 480)`       | Static land-sea fraction (`0` ocean to `1` land) in `data/lsm.nc`                  |

## Quick Start

With the repository dependencies installed, run a single 3-hour forward Euler step on synthetic uniform fields (no dataset files required):

```bash
PYTHONPATH=code python3 -c "
import torch
from model import Model, d_t

z = torch.zeros(2, 241, 480)
net = Model(z + 10.0, z + 5.0, z, z + 5.0, z + 500.0, z + 285.0, z + 280.0, z + 100.0, torch.ones(241, 480), SUPG=True)
with torch.no_grad():
    pred = net.C_predict(d_t, t=0)
print(tuple(pred.shape), round(float(pred.min()), 4), round(float(pred.max()), 4))
"
```

Expected output:

```text
(241, 480) 9.9282 9.9282
```

If NetCDF files are present in `data/`, verify data ingestion for January 2022:

```bash
python3 code/read_datasets.py
```

Expected output:

```text
                                   u10       v10  ...  ssrd         pm2p5
time       latitude longitude                     ...
2022-01-01 90.0     0.00       0.06749  0.008652  ...   0.0  6.934897e-12
                    0.75       0.06749  0.008652  ...   0.0  6.934897e-12
                    1.50       0.06749  0.008652  ...   0.0  6.934897e-12
                    2.25       0.06749  0.008652  ...   0.0  6.934897e-12
                    3.00       0.06749  0.008652  ...   0.0  6.934897e-12

[5 rows x 8 columns]
```

## Usage

Neither [code/main.py](code/main.py) nor [code/read_datasets.py](code/read_datasets.py) exposes CLI flags (`argparse` is not used). Workflows are executed directly via the scripts or by importing the Python modules from `code/`.

### 1. Train and Evaluate the Hybrid Model

Run the full chronological training loop over `TRAIN = (2022, 1, 2022, 4)` (`959` 3-hour transitions) and save [code/checkpoint.pt](code/checkpoint.pt):

```bash
python3 code/main.py
```

The script prints dataset bounds, active device (`cuda` or `cpu`), encoder width (`256`), computed per-field Adam learning rates (`source_lr`, `lambda_lr`, `k_lr`), sliding-window averages every `50` steps (`loss`, `neg`, `l2`, `h1`, `rmse`, `mae`, `nmb`, `r2`), evaluation metrics over `EVAL_STEPS = 120` frames, and the saved checkpoint path (`code/checkpoint.pt`).

### 2. Evaluate a Saved Checkpoint in Python

When loading [code/checkpoint.pt](code/checkpoint.pt), skip the registered `lon_grid` buffer keys (which originate from a `torch.meshgrid` view) and pass `strict=False`, matching [code/test.py](code/test.py):

```python
import sys
sys.path.insert(0, "code")

import torch
from evaluation import H1Seminorm, L2Norm, ml_errors
from model import Model, d_t
from utilize import test_datasets

ckpt = torch.load("code/checkpoint.pt", map_location="cpu", weights_only=False)
state = {k: v for k, v in ckpt["model"].items() if not k.endswith("lon_grid")}

data = test_datasets(2022, 4, 2022, 4)
net = Model(*data(), SUPG=True)
net.load_state_dict(state, strict=False)

with torch.no_grad():
    pred = net.C_predict(d_t, t=0)
    target = data.pm2p5[1]
    scores = ml_errors(net)(pred, target)
    l2 = L2Norm(net).l2_error(pred, target)
    h1 = H1Seminorm(net).h1_error(pred, target)

print(
    f"rmse: {float(scores['rmse']):.4f}  mae: {float(scores['mae']):.4f}  "
    f"r2: {float(scores['r2']):.4f}  l2: {float(l2):.3e}  h1: {float(h1):.3e}"
)
```

Observed output on `2022-04` step `t=0` with the included [code/checkpoint.pt](code/checkpoint.pt):

```text
rmse: 12.5911  mae: 2.5592  r2: 0.7026  l2: 2.499e+08  h1: 4.543e+03
```

### 3. Multi-Step Autoregressive Rollout

`Model.C_predict(h, t)` always steps from observed `net.pm2p5[t]`. To chain forecasts autoregressively across $K$ steps, use `advance` and `rollout` from [code/main.py](code/main.py):

```python
import sys
sys.path.insert(0, "code")

import main
from utilize import train_datasets
from model import Model

data = train_datasets(2022, 1, 2022, 1)
net = Model(*data(), SUPG=True)
main.ROLLOUT_STEPS = 4  # 4 x 3h = 12-hour forecast

preds, targets = main.rollout(net, t=0)
print(tuple(preds.shape), tuple(targets.shape))  # (4, 241, 480) (4, 241, 480)
```

## Configuration

The codebase does not use `.env` files, YAML/TOML configs, or custom environment variables. All training, rollout, grid, and path settings are defined as module-level constants in [code/main.py](code/main.py), [code/model.py](code/model.py), [code/encoder.py](code/encoder.py), and [code/read_datasets.py](code/read_datasets.py). Standard PyTorch/CDS variables (such as `CUDA_VISIBLE_DEVICES` or `CDSAPI_RC`) behave as usual if set in your shell.

| Name                               | Location                                       | Description                                                                        | Default                                              | Required                 |
| ---------------------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------- | ------------------------ |
| `TRAIN`                            | [code/main.py](code/main.py)                   | Inclusive `(start_year, start_month, end_year, end_month)` tuple for training data | `(2022, 1, 2022, 4)`                                 | Yes (module constant)    |
| `EVAL`                             | [code/main.py](code/main.py)                   | Held-out month range for `evaluate()`; `None` evaluates the tail of `TRAIN`        | `None`                                               | No                       |
| `EVAL_STEPS`                       | [code/main.py](code/main.py)                   | Maximum number of start frames scored in `evaluate()`                              | `120`                                                | Yes (module constant)    |
| `ROLLOUT_STEPS`                    | [code/main.py](code/main.py)                   | Number of 3-hour autoregressive steps per training/eval rollout                    | `1`                                                  | Yes (module constant)    |
| `LOG_WINDOW`                       | [code/main.py](code/main.py)                   | Sliding-window length (`deque`) for printed training metrics                       | `50`                                                 | Yes (module constant)    |
| `ERA5_DIR` / `EAC4_DIR`            | [code/read_datasets.py](code/read_datasets.py) | Directories containing monthly ERA5 and EAC4 `.nc` files                           | `<repo>/data/era5_3h_0p75`, `<repo>/data/eac4_pm2p5` | Yes (module constant)    |
| `R_EARTH`, `d_lat`, `d_lon`, `d_t` | [code/model.py](code/model.py)                 | Earth radius (`m`), grid spacing (`deg`), and time step (`s`)                      | `6.371e6`, `0.75`, `0.75`, `10800`                   | Yes (physical constants) |
| `width`, `hidden_layers`           | [code/encoder.py](code/encoder.py)             | MLP hidden width and depth in `mlp()`                                              | `256`, `3`                                           | No                       |
| `raw_bias`, `max_removal`          | [code/encoder.py](code/encoder.py)             | Initial log-rate shift and max single-step decay fraction ($\lambda\,\Delta t$)    | `4.0`, `0.5`                                         | Yes (closure stability)  |

## Project Structure

```text
project-cxb/
├── README.md                           # Project overview, setup, data, usage, and architecture guide
├── requirements.txt                    # Pinned Python dependencies (CUDA 13.0 PyTorch index)
├── code/                               # Core source modules, checkpoint, and test suite
│   ├── main.py                         # Training loop, rollout/advance, adaptive LR, evaluation, checkpointing
│   ├── model.py                        # EarthGrid, weak_pde P1 operators, matrix-free assemble, Model.C_predict
│   ├── encoder.py                      # Pointwise Diffusivity and SourceSink MLPs + per-cell scale maps
│   ├── SUPG.py                         # Vectorized Streamline Upwind Petrov-Galerkin stabilization layer
│   ├── utilize.py                      # Unit conversions (pm2p5_ug, ssrd_wm2), month iteration, dataset wrappers
│   ├── read_datasets.py                # NetCDF reader (DataSet) and January 2022 smoke-check script
│   ├── evaluation.py                   # Spherical L2Norm, H1Seminorm, and area-weighted ml_errors
│   ├── test.py                         # Unit (UT-1..3, UT-5) and functional (FT-1..3, FT-5) test suite
│   └── checkpoint.pt                   # Trained state dict & month range (2022, 1, 2022, 4)
├── data/                               # Local NetCDF-4 datasets (ignored by git)
│   ├── lsm.nc                          # Static (241, 480) land-sea mask
│   ├── eac4_pm2p5/                     # Monthly EAC4 surface PM2.5 cubes (202201–202204)
│   └── era5_3h_0p75/                   # Monthly ERA5 3-hourly meteorological cubes (202201–202204)
└── docs/                               # Technical reports, mathematical derivations, figures, and milestones
    ├── report.md                       # Detailed codebase and architecture report
    ├── theory.md                       # Mathematical derivation of spherical weak-form FEM & closures
    ├── notation-explain.md             # Reference guide for spherical differential & quadrature notation
    ├── code-execution-flowchart.md     # Step-by-step execution trace
    ├── figs/                           # Diagrams and spherical coordinate figures
    └── milestone/                      # Course milestone documents and rubrics
```

## Architecture / Design Notes

The codebase separates physical transport from learned local closures across four layers:

1. **Data Ingestion & Unit Standardization ([code/read_datasets.py](code/read_datasets.py), [code/utilize.py](code/utilize.py)):** Monthly NetCDF cubes are read lazily with `xarray`, oriented north-to-south (`+90°` to `-90°`), sanitized (`NaN` $\to 0$ on NumPy/xarray inputs), converted to consistent physical units ($\mu\text{g}\,\text{m}^{-3}$, $\text{W}\,\text{m}^{-2}$, $\text{m}\,\text{s}^{-1}$), and stored as `float32` tensors in CPU RAM.
2. **Neural Sub-Grid Parameterization ([code/encoder.py](code/encoder.py)):** At each 3-hour step, 6 local fields (`blh`, `t2m`, `d2m`, `ssrd`, `wind`, `lsm`) pass through two shared width-256 MLPs modulated by `(241, 480)` per-cell scale parameters. `Diffusivity` applies `softplus` so $K > 0$ (required for parabolic well-posedness), while `SourceSink` decomposes $S = L - \lambda C$ with `softplus` emission $L > 0$, `sigmoid`-bounded removal $\lambda \in (0, 0.5 / \Delta t)$, and `raw_bias = 4.0` so untrained runs start near pure transport.
3. **Spherical Weak-Form FEM + SUPG Solver ([code/model.py](code/model.py), [code/SUPG.py](code/SUPG.py)):** Each `(241, 480)` grid cell is split into north-based and south-based $P_1$ triangles on $\mathbb{S}^2_R$. Integrating the advection–diffusion equation against piecewise-linear test functions eliminates second derivatives and polar $1/\cos^2\phi$ singularities, while row-sum lumped mass (`_build_mass`) diagonalizes the time derivative. `residual_vector` evaluates element matrices in `float64` across all `239` active bands in two vectorized passes, adding `SUPG_matrix` along wind streamlines.
4. **Explicit Integration & Optimization ([code/main.py](code/main.py), [code/evaluation.py](code/evaluation.py)):** Concentration advances via forward Euler, $C^{n+1} = \max\big(C^n + \Delta t\,(S + M^{-1}r),\,0\big)$, weighted in the loss and metrics by normalized cell area `net.mass / net.mass.sum()`. Learning rates for the three spatial scale maps are capped from frame `0` encoder sensitivities (`learning_rates`), and any negative scale entry incurs a quadratic penalty.

```mermaid
flowchart TD
    DISK["NetCDF Files on Disk\n(data/era5_3h_0p75, data/eac4_pm2p5, data/lsm.nc)"] --> READ["code/read_datasets.py\nDataSet"]
    READ --> UTIL["code/utilize.py\nload_range, train_datasets / test_datasets\n(9 CPU float32 tensors)"]
    UTIL --> MODEL["code/model.py\nModel / assemble\n(EarthGrid, weak_pde, lumped mass)"]
    MODEL -->|"per-frame _frame(t)"| ENC["code/encoder.py\nDiffusivity (K > 0) & SourceSink (S = L - lam*C)"]
    MODEL -->|"239x480 batched float64"| PDE["code/model.py + code/SUPG.py\nresidual_vector + SUPG_matrix"]
    ENC --> EULER["code/main.py: advance / rollout\nC_next = clamp_min(C + dt * (S + r / mass), 0)"]
    PDE --> EULER
    EULER --> LOSS["code/main.py: prediction_loss\nArea-weighted Smooth L1 + negative scale penalty"]
    LOSS -->|"Adam + grad clip 1.0"| MODEL
    EULER --> EVAL["code/evaluation.py\nL2Norm, H1Seminorm, ml_errors"]
```

For full derivations and line-level traces, see [docs/theory.md](docs/theory.md), [docs/report.md](docs/report.md), and [docs/code-execution-flowchart.md](docs/code-execution-flowchart.md).

## Testing

The test suite uses Python's standard library `unittest` in [code/test.py](code/test.py):

- **Unit tests (`UnitTests`):** `test_UT1_iter_months`, `test_UT2_unit_conversion`, `test_UT3_lumped_mass_covers_sphere`, and `test_UT5_constant_field_residual` (synthetic inputs only, no disk data required).
- **Functional tests (`FunctionalTests`):** `test_FT1_load_and_merge_month`, `test_FT2_training_dataset`, `test_FT3_one_step_forecast` (require `data/` NetCDF files), and `test_FT5_trained_forecast_non_negative` (requires both `data/` and `code/checkpoint.pt`; otherwise skipped).

Run the suite from the repository root:

```bash
python3 code/test.py -v
```

Observed output when `data/` (`202201`–`202204`) and `code/checkpoint.pt` are present:

```text
Ran 8 tests in 13.228s

OK
```

- **Linters & Type Checks:** No linter (e.g., `ruff`, `flake8`) or static type checker (e.g., `mypy`, `pyright`) configuration is present in the repository (<!-- TODO: confirm whether code style or type checks are run externally -->).

## Troubleshooting / FAQ

**`FileNotFoundError` when running `code/read_datasets.py`, `code/main.py`, or `code/test.py`:**

- **Cause:** Missing monthly `.nc` files or `data/lsm.nc`, or mismatched filenames.
- **Fix:** Verify `data/lsm.nc`, `data/era5_3h_0p75/era5_3h_0p75_YYYYMM.nc`, and `data/eac4_pm2p5/pm2p5_YYYYMM.nc` exist for every month in `TRAIN`/`EVAL`.

**`RuntimeError` in `load_state_dict` mentioning `grid.lon_grid`:**

- **Cause:** `EarthGrid.lon_grid` is created from `torch.meshgrid`, whose shared-storage tensor layout can trigger strict `load_state_dict` buffer-copy errors across PyTorch builds.
- **Fix:** Filter out `lon_grid` buffer keys and load with `strict=False`:
  ```python
  state = {k: v for k, v in ckpt["model"].items() if not k.endswith("lon_grid")}
  net.load_state_dict(state, strict=False)
  ```

**`pip install -r requirements.txt` fails to find `torch==2.14.1+cu130` (e.g., on macOS or non-CUDA Linux):**

- **Cause:** `requirements.txt` pins the CUDA 13.0 PyTorch wheel (`+cu130`), which has no macOS or CPU-only distribution at that URL.
- **Fix:** Install the standard PyPI packages instead (`pip install numpy==2.5.4 pandas==3.0.6 xarray==2026.9.0 netCDF4==1.7.4 torch`). Training and tests automatically fall back to CPU.

**`ValueError: YYYY-MM ERA5 and EAC4 time lengths differ`:**

- **Cause:** One of the monthly NetCDF files has missing or extra timestamps (e.g., 1-hourly ERA5 instead of 3-hourly, or incomplete days).
- **Fix:** Ensure both ERA5 and EAC4 files contain matching 3-hourly timestamps (`248` steps for 31-day months, `224` for Feb 2022, `240` for 30-day months).

**`FloatingPointError: nonfinite loss at step t` or large regional errors (e.g., over deserts like the Taklamakan):**

- **Cause:** Extreme local emission/dust plumes, disabling `SUPG`, or unstable step sizes can destabilize explicit Euler updates; additionally, global area-weighted `MAE`/`R²` can look strong due to low-concentration ocean cells while continental dust regions still show large errors.
- **Fix:** Keep `SUPG=True` in `load_model`, ensure raw NetCDF inputs contain finite non-negative `pm2p5` and `ssrd`, and inspect regional masks (e.g., `lsm > 0.5`) rather than relying solely on global averages.

## Discussion & Known Limitations

**Global Metrics vs. Regional Error Disparities:** Global area-weighted scores (such as $\text{MAE} \approx 2.85\,\mu\text{g}\,\text{m}^{-3}$ and $R^2 \approx 0.78$ reported on the 4-month run in [docs/report.md](docs/report.md)) are dominated by open-ocean grid cells (`lsm = 0`), where $\text{PM}_{2.5}$ concentrations remain low. Dust-source and high-emission continental regions (e.g., the Taklamakan Desert) exhibit substantially larger local errors and should be evaluated separately using land-masked (`lsm > 0.5`) or regional metrics.

**Task Framing & Evaluation Baselines:** Because the solver steps forward using observed ERA5 meteorological fields at each 3-hour interval, the current setup operates in a **hindcast / data-assimilation** regime (conditioning on known weather) rather than a pure weather-free forecast. Appropriate baselines therefore include persistence, statistical downscaling from reanalysis products, and ablations that disable the PDE transport operator to isolate the contribution of the physical solver.

**Weak-Form PDE & Explicit Stepping Rationale:** On a $0.75^\circ \times 0.75^\circ$ latitude–longitude grid, zonal cell width shrinks toward the poles ($R\cos\phi\,\Delta\theta$) relative to equatorial cells ($\approx 83.4\,\text{km}$). Formulating the advection–diffusion equation in **weak (integral) form** avoids second-order spatial derivatives and polar $1/\cos^2\phi$ singularities, reducing sensitivity to local grid-scale spikes. Explicit forward Euler stepping ($\Delta t = 10{,}800\,\text{s}$) with `SUPG` stabilization is used instead of implicit or semi-Lagrangian solvers to keep each step's gradient graph direct, though strong-regime or chaotic atmospheric events remain constrained by explicit stability limits.

**Parameter Compensation & Regime Diagnostics:** Optimizing purely on next-step concentration error can cause **parameter compensation**—where the optimizer inflates learnable closure weights (`source_scale`, `lambda_scale`, `k_scale`, or MLP outputs) to absorb discretization or sub-grid errors, yielding accurate concentration fits ($Y_{\text{predict}} \approx Y_{\text{observe}}$) with physically unrealistic latent parameters ($X_{\text{predict}} \neq X_{\text{observe}}$). Sign and rate constraints ($K > 0$, $L > 0$, $0 < \lambda\,\Delta t < 0.5$, `raw_bias = 4.0`) prevent unphysical sign inversions; diagnosing advection- vs. diffusion-dominated regimes (e.g., via local Péclet ratios comparing $|\mathbf{u}| h_T$ to $K$) and training with multi-step rollouts (`ROLLOUT_STEPS > 1`) are natural next steps to further constrain the learned closures.
