## Interview Questions & Answers

### 1. Jiachen Wan – Data Preparation

> Responsible for data collection, preprocessing, and integration.

**Your part**: Walk me through this function you wrote. What does this line do?

**Function walkthrough (`load_range` in `code/utilize.py:73-101`, backed by `DataSet` in `code/read_datasets.py:10-70`):**

1. `iter_months(start_year, start_month, end_year, end_month)` validates the month range and yields `(year, month)` pairs across year boundaries.
2. For each month, `DataSet(year, month)` loads 6 ERA5 meteorological fields (`u10`, `v10`, `t2m`, `d2m`, `blh`, `ssrd`) and EAC4 `pm2p5` via `xarray`, closing each NetCDF file handle in a `try ... finally` block.
3. It checks latitude ordering on both datasets, verifies `era.sizes["time"] == eac.sizes["time"]`, converts physical units via `source_inputs` (`pm2p5_ug` and `ssrd_wm2`), computes scalar wind speed via `wind_speed`, and appends each monthly tensor to per-variable lists.
4. Finally, it concatenates each variable along `dim=0` (`(N_frames, 241, 480)`) and appends the static 2D land-sea mask from `land_mask()`.

**Key lines ("What does this line do?"):**

- `if float(era.latitude[0]) < float(era.latitude[-1]): era = era.isel(latitude=slice(None, None, -1))` (`code/utilize.py:79-80`): Reverses the latitude axis if the NetCDF file is stored south-to-north (`-90°` to `+90°`), enforcing the north-to-south (`+90°` to `-90°`) ordering assumed by `EarthGrid`.
- `as_tensor(pm2p5).clamp_min(0) * 1e9` (`code/utilize.py:22`): Clamps negative concentrations and replaces `NaN`/`Inf` with `0.0` (via `as_tensor`), then converts EAC4 `PM2.5` from $\text{kg/m}^3$ to $\mu\text{g/m}^3$.
- `as_tensor(ssrd).clamp_min(0) / DT` (`code/utilize.py:27`): Converts 3-hour accumulated downward solar radiation ($\text{J/m}^2$ over `DT = 10800.0` s) into mean flux ($\text{W/m}^2$).

---

### 2. Chengping Lou – Numerical Modeling

> Responsible for developing the physics-based model and numerical solver.

**Your part**: Walk me through this function you wrote. What does this line do?

**Function walkthrough (`assemble.residual_vector` in `code/model.py:255-340`, together with `SUPG.SUPG_matrix` in `code/SUPG.py:54-59`):**

1. Fetches constant piecewise-linear triangle basis gradients `grad_north` and `grad_south` from `weak_pde.test_function`.
2. Packs all 239 active latitude bands and 480 longitudes into 3-vertex triangle tuples `(A, B, C)` using `nodes(row_a, row_c)` — skipping the two polar-base triangle strips (`row 0` at $+90^\circ$ and `row 240` at $-90^\circ$ as bases) where $\cos\phi = 0$.
3. Inside `local(...)`, casts inputs to `torch.float64` to avoid spherical cancellation errors, computes edge-midpoint winds, builds the $3 \times 3$ element advection matrix `adv` and diffusion matrix `diff`, and (when `self.SUPG` is `True`) adds the vectorized streamline-upwind stabilization matrix from `self.supg.SUPG_matrix(...)`.
4. Evaluates `-op @ cc.unsqueeze(-1)` per triangle and scatters the 3 vertex residuals back onto the `(241, 480)` global grid using `place(...)`.

**Key lines ("What does this line do?"):**

- `torch.stack((row_a, torch.roll(row_a, -1, -1), row_c), -1)` (`code/model.py:266`): Groups vertex `A`, its eastern neighbor `B` (wrapping longitude `479` seamlessly to `0` via `torch.roll(..., -1, -1)`), and apex `C` on the adjacent latitude row.
- `torch.index_add(acc, 0, index, values)` + `torch.roll(north[:, :, 1], 1, -1)` (`code/model.py:314, 336`): Accumulates each triangle's vertex contributions back onto the global `(241, 480)` grid, rolling vertex `B` back by `+1` in longitude so it lands on its original column.
- `object.__setattr__(self, "model", model)` (`code/SUPG.py:10`): Stores the parent `Model` as a plain Python attribute rather than a registered `nn.Module` child, preventing infinite recursion when `.to(device)` traverses submodules.

---

### 3. Xiubin Cui – Machine Learning

> Responsible for model development, training, and optimization.

**Your part**: Walk me through this function you wrote. What does this line do?

**Function walkthrough (`SourceSink.forward` in `code/encoder.py:41-51`, and `train` / `learning_rates` in `code/main.py:164-215`):**

1. `features(...)` stacks the 6 local inputs (`blh`, `t2m`, `d2m`, `ssrd`, `wind`, `lsm`) into shape `(241, 480, 6)` and moves them to the MLP's dtype/device.
2. `SourceSink` passes `x` through a 3-hidden-layer, width-256 `SiLU` MLP (`mlp(6, 2)`) to get `(y_L, y_lam)`, scales them by learnable per-cell `(241, 480)` parameters (`source_scale`, `lambda_scale`), and converts them into emission rate $L > 0$ and linear removal rate $\lambda \in (0, 0.5 / \Delta t)$, returning $S = L - \lambda C$.
3. In `code/main.py`, `learning_rates(net)` estimates safe initial Adam step sizes for the three scale maps from frame `0` sensitivities, and `train(net, opt)` steps chronologically through `start_frames(net)`, running `rollout(net, t)`, computing `prediction_loss`, checking `torch.isfinite(loss)`, clipping gradient norms to `1.0`, and logging `LOG_WINDOW = 50` sliding averages.

**Key lines ("What does this line do?"):**

- `raw_L = self.source_scale * y_L - self.raw_bias` (`raw_bias = 4.0`) followed by `softplus(raw_L) / self.step` and `sigmoid(raw_lam) * (0.5 / self.step)` (`code/encoder.py:47-50`): Shifting by `-4.0` ensures an untrained model (`scale = 0`) starts with tiny $L$ and $\lambda$ (close to pure transport), while capping $\lambda \Delta t < 0.5$ guarantees explicit removal alone cannot drive concentration negative in a single step.
- `F.smooth_l1_loss(pred, target, reduction="none", beta=1.0)` weighted by `net.mass / net.mass.sum()`, plus `negative.square().mean()` (`code/main.py:103-106`): Smooth L1 prevents extreme smoke plumes from dominating gradients, area weighting prevents tiny polar cells from skewing global loss, and the quadratic penalty keeps `source_scale`, `lambda_scale`, and `k_scale` non-negative.

---

### 4. Yikun Zhang – Evaluation and Visualization

> Responsible for performance evaluation, result analysis, and visualization.

**Your part**: Walk me through this function you wrote. What does this line do?

**Function walkthrough (`H1Seminorm.h1_seminorm` / `_grad_weights` in `code/evaluation.py:83-125`, and `ml_errors.__call__` in `code/evaluation.py:133-155`):**

1. `L2Norm` and `H1Seminorm` evaluate continuous spherical surface integrals of concentration error and spatial gradient error over all NW and SE triangles in `float64` using edge-midpoint quadrature.
2. `ml_errors` precomputes normalized cell surface areas `self.weight = mass / mass.sum()` from `model.mass` and computes area-weighted `rmse`, `mae`, `nmb` (normalized mean bias in `%`), and `r2` ($R^2$).
3. `scorer(net)` in `code/main.py:109-121` wraps all three into a single `score(pred, target)` callable used during both `train()` and `evaluate()`.

**Key lines ("What does this line do?"):**

- `safe = cos_base.abs() > 1e-8` and `torch.where(safe, alpha, zero)` (`code/evaluation.py:90-95`): Masks out triangles whose base lies on the North or South Pole ($\cos\phi = 0$), avoiding `1 / 0` division in the longitudinal gradient weight $\alpha$ and matching the exact triangles skipped by `assemble.residual_vector`.
- `mse = (w * error.square()).sum()` and `nmb = 100 * (w * error).sum() / mean` (`code/evaluation.py:146-154`): Weights every grid cell by its true physical surface area fraction `w` rather than taking an unweighted grid average, so high-latitude cells do not distort global `RMSE`, `MAE`, `NMB`, or `R²`.

---

### 5. The Whole Project

**How does the data get from the input to the result? Explain a part a teammate built.**

1. **Disk to CPU Tensors:** Monthly ERA5 meteorology (`u10`, `v10`, `t2m`, `d2m`, `blh`, `ssrd`), EAC4 `pm2p5`, and static `lsm.nc` are read lazily via `DataSet` (`code/read_datasets.py`) and standardized by `load_range` (`code/utilize.py`) into 9 `float32` CPU tensors (`(N_frames, 241, 480)` + `(241, 480)` `lsm`).
2. **Model Initialization:** `load_model` (`code/main.py:22-38`) builds `Model(..., SUPG=True)` (`code/model.py`), which precomputes `EarthGrid` coordinates, `weak_pde` geometry, `SUPG` reference gradients, and the `(241, 480)` lumped surface-area `mass` buffer.
3. **Rollout & Physics-ML Step:** At each start frame `t`, `rollout(net, t)` calls `advance(net, conc, t + k)` for `ROLLOUT_STEPS`. `assemble._frame` moves one 2D frame at a time to the compute device; `Diffusivity` and `SourceSink` (`code/encoder.py`) predict $K > 0$ and $S = L - \lambda C$; `residual_vector` + `SUPG_matrix` (`code/SUPG.py`) compute weak-form transport fluxes; and explicit Euler advances $\widehat{C}_{t+k+1} = \max(0, C + \Delta t (S + r / M))$.
4. **Optimization, Evaluation & Saving:** `prediction_loss` computes area-weighted Smooth L1 + negative-scale penalty, backpropagates, clips gradient norm at `1.0`, and steps Adam. After training, `evaluate` scores predictions with `L2Norm`, `H1Seminorm`, and `ml_errors` (`code/evaluation.py`), and `main()` saves `{"model": net.state_dict(), "months": TRAIN}` to `code/checkpoint.pt`.

_(In the interview, each member can explain a teammate's layer—for example, an ML lead explaining `assemble.residual_vector`'s matrix-free triangle assembly and `torch.roll` longitude wrapping.)_

---

### 6. Scaling

**What happens with 10 times more data? Which step would be slowest?**

**10× more time steps (e.g., 40 months / ~9,600 frames):**

- **Memory:** `load_range` holds all 9 tensors in CPU RAM, so RAM grows ~10× (still manageable on a modern machine, though `torch.cat` temporarily doubles peak allocation). GPU VRAM does **not** grow because `assemble._frame` streams only one `(241, 480)` frame at a time to the compute device.
- **Runtime:** Both NetCDF loading (`load_range`) and the sequential `for t in range(nstart)` loop in `train()` scale linearly (~10×).

**10× more spatial grid points (finer resolution):**

- Every per-frame tensor (`(N_lat, N_lon)`), MLP evaluation, and `(band, lon, 3, 3)` `float64` operator grows ~10× in memory and compute per step. Additionally, explicit Euler stability ($\Delta t$ vs. grid spacing $h_T$) would require smaller timesteps $\Delta t$ (more steps per 3 hours) if wind Courant numbers exceed stability limits.
- **Slowest step:** Inside the training loop, **`assemble.residual_vector` (including `SUPG.SUPG_matrix` and `torch.index_add` in `float64`) together with `loss.backward()`** through the PDE + SUPG + MLP graph is the dominant bottleneck per step—especially on CPU (`device cpu`) or when `ROLLOUT_STEPS > 1`.

---

### 7. Testing

**What does this test check? What is not tested?**

Running `python3 code/test.py -v` on the current workspace passes all **8 tests** (`Ran 8 tests in 13.995s`, `OK`):

**Unit tests (synthetic inputs, no disk files):**

- `test_UT1_iter_months`: Verifies year-boundary iteration and `ValueError` on invalid months or `start > end`.
- `test_UT2_unit_conversion`: Verifies `pm2p5_ug` ($\text{kg/m}^3 \to \mu\text{g/m}^3$, negatives/`NaN` $\to 0$, `float32`) and `ssrd_wm2` ($\text{J/m}^2 \to \text{W/m}^2$).
- `test_UT3_lumped_mass_covers_sphere`: Verifies `Model.mass > 0` everywhere and sums to $4\pi R^2$ within `1e-4` relative error.
- `test_UT5_constant_field_residual`: Verifies `residual_vector` of a constant field is $\approx 0$ (ratio $< 10^{-12}$ vs. a random field) under random wind and diffusivity.

**Functional tests (real ERA5/EAC4 files and `code/checkpoint.pt`):**

- `test_FT1_load_and_merge_month`: Verifies `DataSet(2022, 1)` merges ERA5 + EAC4 on `(248, 241, 480)` and raises `FileNotFoundError` for missing months (`2030-01`).
- `test_FT2_training_dataset`: Verifies `train_datasets(2022, 1, 2022, 1)` yields `247` `(9-tuple, target)` pairs, finite non-negative `pm2p5`, and `IndexError` out of bounds.
- `test_FT3_one_step_forecast`: Verifies untrained `Model.C_predict(d_t, 0)` on January data returns finite `(241, 480)` predictions.
- `test_FT5_trained_forecast_non_negative`: Loads `code/checkpoint.pt` and verifies `C_predict` over 40 April frames never predicts negative `PM2.5`.

**What is NOT tested in `code/test.py`:**

1. **`SUPG=True` stabilization:** `dummy_model()`, `FT3`, and `FT5` all instantiate `Model` with the default `SUPG=False`, so `code/SUPG.py` is never exercised by the test suite.
2. **Evaluation metrics:** `L2Norm`, `H1Seminorm`, and `ml_errors` in `code/evaluation.py` have no unit or functional tests.
3. **Training & rollout pipeline:** `advance`, multi-step `rollout`, `prediction_loss`, `learning_rates`, `train`, and `evaluate` in `code/main.py` are untested.
4. **Legacy single-triangle methods:** `weak_pde.advection_matrix` and `weak_pde.diffusion_matrix` (`code/model.py:136-196`) are unused and untested (`advection_matrix` references an undefined `self.device`).

---

### 8. Decisions and Agents

**Why did you choose this design over another? When was the agent wrong, and how did you notice?**

**Why this design over another:**

1. **Weak-form triangular FEM + omitting polar-base strips vs. finite differences or flat CNNs:** On a $0.75^\circ$ spherical grid, finite differences or flat convolutions treat tiny polar cells the same as equatorial cells, blow up when dividing by $\cos\phi$ at $\pm 90^\circ$, and amplify noise in second derivatives. Weak-form FEM shifts one derivative onto smooth test functions and weights fluxes by true spherical surface area.
2. **Row-sum mass lumping + matrix-free batched tensors vs. sparse linear solves:** Solving a coupled $115{,}680 \times 115{,}680$ sparse system every 3-hour step is slow and hard to backpropagate through; mass lumping + batched `(239, 480, 3, 3)` tensor operations make explicit stepping fast and differentiable.
3. **Physics + constrained ML closures vs. pure ML:** Pure ML ignores wind transport conservation across shifting weather regimes, while pure physics lacks unknown local emissions/mixing. Constraining `Diffusivity` (`softplus`) and `SourceSink` (`softplus` + capped `sigmoid` + `raw_bias = 4.0`) prevents unphysical negative diffusivity or single-step blow-ups.
4. **CPU RAM dataset + per-frame device transfer (`_frame`) vs. preloading everything to GPU:** Keeps multi-month tensors out of limited GPU VRAM while streaming only one `(241, 480)` slice per step.

**When was the agent wrong, and how did you notice?**

- **Path / environment assumptions:** Earlier code/docs assumed `data/` and `lsm.nc` lived under `code/data/` or `EAC4_DIR/lsm.nc`, which caused `FT1`–`FT3` to fail with `FileNotFoundError` when run from the project structure—noticed immediately by running `test.py -v` and checking the actual directory layout (`code/read_datasets.py:5-31` is now updated to `ROOT / "data"`).
- **Leftover uncalled method bug:** In `code/model.py:138`, `weak_pde.advection_matrix` still references `self.device` even though `weak_pde` has no `.device` attribute (only `self.grid.phi.device`), which was bypassed once `assemble.residual_vector` vectorized the math—noticed by reading the method signature and comparing it with `diffusion_matrix` (`grad.device`).
- **Checkpoint schema drift:** The root `checkpoint.pt` from an earlier model iteration (width-16 MLPs, no `lambda_scale`, no `supg` buffers) is incompatible with the current `Model(..., SUPG=True)` (width-256 MLPs, `lambda_scale`, `supg` buffers), which was caught when inspecting `state_dict()` keys and `test_FT5`.
