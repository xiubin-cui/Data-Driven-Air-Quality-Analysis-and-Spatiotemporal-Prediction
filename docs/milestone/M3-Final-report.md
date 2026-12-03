# [M3 Final Report: Global $\text{PM}_{2.5}$ Advection–Diffusion Hybrid Model](https://docs.google.com/document/d/1uvE_qsnB6dIca7GrVrWV3w939nCY6ZbY/edit#heading=h.i0ny313rk8xy)

## 1. Spec Compliance & Design Changes

The implemented system couples a spherical weak-form P1 finite-element advection–diffusion solver with two width-256 SiLU MLP closures and per-cell scaling maps over global $0.75^\circ \times 0.75^\circ$ (`241 × 480`) 3-hourly ERA5 meteorology and EAC4 $\text{PM}_{2.5}$ fields.

**Verification Against Spec Acceptance Criteria:**

- **FR-01 (Environmental Data Processing):** `utilize.py` converts $\text{kg/m}^3 \to \mu\text{g/m}^3$ (`pm2p5_ug`) and $\text{J/m}^2 \to \text{W/m}^2$ (`ssrd_wm2`), enforces north-to-south latitudes, and aligns ERA5/EAC4. Verified via `UT-1`, `UT-2`, `FT-1`, and `FT-2` (`248` frames, `247` pairs, `0` NaNs).
- **FR-02 (Spatiotemporal $\text{PM}_{2.5}$ Prediction):** `Model.C_predict` (`model.py`) and `rollout` (`main.py`) forecast `(241, 480)` $\text{PM}_{2.5}$ fields over `ROLLOUT_STEPS`. Verified via `FT-3`, `FT-4`, `FT-5` (held-out Jan 2025), and full-year 2025 evaluation (Table 1).
- **FR-03 (Baseline Comparison):** `evaluate()` (`main.py`, `evaluation.py`) computes $\text{L}^2$, $\text{H}^1$, and area-weighted RMSE, MAE, NMB, and $\text{R}^2$ against a persistence baseline (Section 2, Table 1).
- **NFR-01 (Numerical Stability & Non-Negativity):** `Diffusivity` (`softplus`), bounded removal $\lambda \le 0.5/\Delta t$, vectorized `SUPG`, and `.clamp_min(0)` enforce finite non-negative outputs. Stress cases (`zero_field`, `extreme_wind_40ms`, `high_conc_spike`) stay finite with `min >= 0.0`.
- **NFR-02 (Reproducibility):** Fixed `torch.manual_seed(0)` (`main.py`), persisted `feature_mean`/`feature_std` buffers, and `lon_grid.clone()` (`model.py`). Strict `load_state_dict` reload under a different RNG seed reproduces `C_predict` (`max_abs_diff = 0.000e+00`).
- **NFR-03 (Modularity & Maintainability):** Decoupled across 9 Python modules (`read_datasets.py`, `utilize.py`, `encoder.py`, `model.py`, `SUPG.py`, `evaluation.py`, `main.py`, `test.py`, `visualization.py`); unit tests and `evaluation.py` run independently of training.

**Design Changes from `Spec.md` and Rationale**

1. **ConvLSTM $\to$ Markovian PDE + width-256 MLPs + per-cell scales:** Multi-frame ConvLSTM memory overhead was eliminated using pointwise 3-hidden-layer width-256 SiLU MLPs with `(241, 480)` scale maps conditioned on local meteorology and `lsm`.
2. **Feature set refinement (`tp` omitted; `lsm` and `wind` added):** `load_range` (`utilize.py`) drops unused `tp`, derives scalar `wind = hypot(u10, v10)`, and loads `lsm.nc` (`datasets/eac4_pm2p5/`) so closures distinguish land emissions from ocean transport.
3. **Adaptive CFL sub-stepping $\to$ fixed $\Delta t = 10{,}800\text{ s}$ + vectorized `SUPG`:** Multi-band `SUPG_matrix` (`SUPG.py`) stabilizes advection-dominated flows in a single batched call without sub-stepping overhead.
4. **Mixed precision (`float32` storage, `float64` PDE math):** Time series remain in `float32` CPU RAM (`50%` memory savings vs. `float64`), while grid geometry, lumped mass (`rel_err < 1e-4` vs. $4\pi R^2$), and triangle integrals execute in `float64`.

---

## 2. Tests, Validation, and Quantitative Results

**Verification Suite & CI Status:** Running `python test.py -v` passes **11/11 tests** (`58.036 s`) locally, covering unit tests `UT-1..UT-6` (year-boundary `iter_months`, unit conversions, spherical area conservation, positive diffusivity with `-6.65e-6` untrained `SourceSink`, constant-field residual `< 1e-12`, and `NaN` tensor sanitization) and functional tests `FT-1..FT-5` (`FT-4` and `FT-5` load `checkpoint.pt` to forecast held-out January 2025, `HELD_OUT = (2025, 1, 2025, 1)`). No `.github/workflows/` CI pipeline is configured; all checks ran locally.

**Input Data Validation (`2022-01`–`2025-12`, 11,688 frames):** Inspection of all 48 monthly NetCDF pairs and `lsm.nc` confirmed `float32` precision, `0` NaNs across all variables, exact `(241, 480)` coordinate alignment (`lat_match=True`, `lon_match=True`, decoded UTC `time_match=True` despite differing raw time units in select months), and valid physical bounds: `pm2p5` `[0.0, 3.442e-05]` $\text{kg/m}^3$, `u10` `[-41.63, 40.74]` $\text{m/s}$, `v10` `[-34.43, 41.48]` $\text{m/s}$, `t2m` `[192.88, 326.71]` $\text{K}$, `d2m` `[189.36, 305.85]` $\text{K}$, `blh` `[7.15, 6980.26]` $\text{m}$, `tp` `[0.0, 0.08032]` $\text{m}$, `ssrd` `[0.0, 4.500e6]` $\text{J/m}^2$, and `lsm` `[0.0, 1.0]`.

Table 1. Held-Out Single-Step Forecast Evaluation (`2022-01`–`2024-12` Train; `2025` Test, `2,919` 3-Hour Steps). Entries report mean per-step area-weighted metrics initialized from observed $\text{PM}_{2.5}$; the persistence baseline copies the initial field without running the PDE or learned closures.

| Model Variant                            | $\text{L}^2$ Error | $\text{H}^1$ Seminorm | RMSE ($\mu\text{g/m}^3$) | MAE ($\mu\text{g/m}^3$) | NMB (%)      | $\text{R}^2$ |
| ---------------------------------------- | ------------------ | --------------------- | ------------------------ | ----------------------- | ------------ | ------------ |
| Persistence Baseline                     | `2.4408e+08`       | `4.6061e+03`          | `12.2772`                | `2.8242`                | `+0.08%`     | `0.7145`     |
| **Trained Hybrid (1 pass, 8,767 steps)** | **`2.2085e+08`**   | **`4.5257e+03`**      | **`11.2269`**            | **`2.5670`**            | **`-2.27%`** | **`0.8065`** |

**Diagnostic Window & Training Trajectory:** Across `120` 3-hour forecasts evaluated against EAC4 (`2025-12-17` to `2025-12-31`), **(a)** spatial MAE remains low globally with localized peaks in parts of Asia and Africa (`spatial-MAE.png`), and **(b)** forecasts achieve $\text{R}^2 = 0.880$, $\text{RMSE} = 6.86~\mu\text{g/m}^3$, $\text{MAE} = 2.05~\mu\text{g/m}^3$, and slight negative bias ($\text{NMB} = -1.63\%$, `loss-function.png`). **(c)** Over `2022`–`2024` training, $\text{R}^2$ rises from `0.82` to `0.91` while RMSE declines from `~12` to `7.4` $\mu\text{g/m}^3$ (`train-and-evaluation-history.png`).

<img src="../figs/spatial-MAE.png" alt="Spatial MAE distribution across Dec 17-31, 2025" width="700" /> <img src="../figs/loss-function.png" alt="Predicted vs. measured PM2.5 across 120 forecasts" width="500" /> <img src="../figs/train-and-evaluation-history.png" alt="Training and evaluation R^2 and RMSE history (2022-2024)" width="500" />

---

## 3. Scaling & Performance Budget

Scaling benchmarks (`1`–`36` months; `241 × 480 = 115,680` cells/frame) were measured on an Intel Core Ultra 9 275HX (24 cores), 32 GB RAM, and an NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM) using PyTorch with CUDA.

Table 2. Scaling with Dataset Duration (`241 × 480 = 115,680` cells/frame)

| Dataset Size | Training Steps | Loading Time | Training Time | Time per Step | Peak RAM | GPU Memory |
| ------------ | -------------- | ------------ | ------------- | ------------- | -------- | ---------- |
| 1 month      | 247            | 4.0 s        | 14.9 s        | 0.060 s       | 3.0 GB   | 1.54 GB    |
| 2 months     | 471            | 8.0 s        | 27.6 s        | 0.059 s       | 4.3 GB   | 1.54 GB    |
| 4 months     | 959            | 16.1 s       | 57.2 s        | 0.060 s       | 8.1 GB   | 1.54 GB    |
| 8 months     | 1,943          | 31.8 s       | 115.6 s       | 0.059 s       | 14.8 GB  | 1.54 GB    |
| 16 months    | 3,879          | 83.8 s       | 232.2 s       | 0.060 s       | 22.9 GB  | 1.54 GB    |
| 36 months    | 8,767          | ~210 s       | ~600 s        | ~0.068 s      | ~24 GB   | ~2.0 GB    |

- **Compute Scaling ($\mathcal{O}(T)$):** Training time scales linearly with step count $T$, holding steady at `0.059–0.060 s/step` (`1`–`16` months) and rising modestly to `~0.068 s/step` at `36` months.
- **Memory Budget ($\mathcal{O}(1)$ VRAM, Linear Host RAM):** The system meets its hardware budget on consumer hardware: GPU memory stays near-constant (`1.54 GB` for `1`–`16` months; `~2.0 GB` at `36` months, well under the `8 GB` VRAM cap), while peak host RAM grows from `3.0 GB` to `~24 GB` (within the `32 GB` ceiling) because full sequences are cached in CPU memory.
- **I/O & End-to-End Throughput:** Data loading scales linearly up to `8` months (`4.0–31.8 s`) before host memory pressure increases overhead (`83.8 s` at `16` months; `~210 s` at `36` months). The full `36`-month pipeline (`8,768` snapshots, `~1.01 billion` spatiotemporal points; loading, `8,767` training steps, and held-out evaluation) completes in `822.9 s` (`13 min 43 s`), leaving data loading and host RAM as the primary bottlenecks for larger multi-year runs.

---

## 4. Code, Repository, Trade-Offs & Limitations

- **Repository Quality:** `README.md` documents prerequisites, data acquisition, setup, and `main.py` / `read_datasets.py` execution; `requirements.txt` pins dependencies (`numpy==2.5.4`, `pandas==3.0.6`, `xarray==2026.9.0`, `netCDF4==1.7.4`, `torch==2.14.1+cu130`, with macOS/CPU PyPI fallback noted).
- **Key Trade-Offs:** (1) Fixed 3-hour Euler stepping + `SUPG` + `.clamp_min(0)` trades fine-grained temporal precision for stable single-step execution (`~0.060–0.068 s/step` in training); (2) width-256 MLPs + per-cell scale maps capture spatial heterogeneity without multi-frame recurrent memory; (3) `ROLLOUT_STEPS = 1` prioritizes rapid single-step convergence over multi-day autoregressive backpropagation.
- **Limitations & Completion Rationale:** (1) Coarse $0.75^\circ$ (`~83 km`) reanalysis cannot resolve local urban peaks; (2) 1-pass training leaves a slight negative bias on the 2025 test set (`NMB = -2.27%`, Table 1); (3) quantitative evaluation (`evaluation.py`) covers 3-hour single-step forecasts, leaving multi-day rollout accuracy unverified beyond the 40-step stability check (`FT-5`). All M2 acceptance criteria are satisfied on the 4-year global dataset, with clear gains over persistence (`RMSE` `11.23` vs. `12.28` $\mu\text{g/m}^3$; $\text{R}^2$ `0.8065` vs. `0.7145`).

---

## 5. Agent-Use Log

**Tools Used:** Coding assistants (ChatGPT, Claude Code, and Gemini) were used to vectorize `SUPG` across latitude bands, implement input feature normalization, build unit/functional tests, and run validation and scaling benchmarks.

**Agent Errors & Resolution:**

1. **Shared-storage `lon_grid` buffer (`model.py`):** Early generated `EarthGrid` code registered `lon_grid` directly from `torch.meshgrid(...)` (a stride-0 view sharing memory across rows). Running `FT-4` checkpoint loading raised `RuntimeError` in `load_state_dict()`, resolved with `lon_grid = lon_grid.clone()`.
2. **`NaN` tensor bypass & stale test assertion (`utilize.py`, `test.py`):** `as_tensor` initially applied `np.nan_to_num` only to NumPy arrays and passed existing `torch.Tensor` inputs through untouched, causing `UT-6` to fail until `torch.nan_to_num` was added. Earlier `UT-4` also erroneously asserted untrained `SourceSink == 0`, overlooking `raw_bias = 4.0`; caught on execution and updated to verify the analytic `-6.65e-6` untrained output.
