### 1. Data Loading & Preprocessing

**NetCDF Files on Disk** (`data/era5_3h_0p75/*.nc`, `data/eac4_pm2p5/*.nc`, `lsm.nc`)

- **Responsibility**: Stores raw 3-hourly meteorological reanalysis (ERA5), $\text{PM}_{2.5}$ concentration (EAC4), and static land–sea mask data on disk.
- **Input / Output**:
  - **Input**: None (raw NetCDF files on disk).
  - **Output**: Monthly ERA5 NetCDF files, monthly EAC4 $\text{PM}_{2.5}$ NetCDF files, and the static `lsm.nc` file.

**`DataSet.get_ERA5_data / get_EAC4_data / get_lsm_data`** [read_datasets.py]

- **Responsibility**: Opens monthly NetCDF datasets via `xarray`, extracts the requested meteorological/concentration/mask variables into memory, and closes the file handles.
- **Input / Output**:
  - **Input**: `(Year, Month)` and variable tuple `feature` (e.g., `u10`, `v10`, `t2m`, `d2m`, `blh`, `ssrd` for ERA5; `pm2p5` for EAC4; `lsm` for land mask).
  - **Output**: Loaded `xarray.Dataset` objects for ERA5, EAC4, and LSM.

**`load_range` & Unit Conversions** [utilize.py]

- **Responsibility**: Iterates over the configured month range, enforces north-to-south latitude ordering, converts variables to physical units (`pm2p5_ug` $\text{kg/m}^3 \to \mu\text{g/m}^3$, `ssrd_wm2` $\text{J/m}^2 \to \text{W/m}^2$, `wind_speed` $= \sqrt{u^2 + v^2}$), and concatenates monthly series.
- **Input / Output**:
  - **Input**: `(start_year, start_month, end_year, end_month)` and `xarray.Dataset` objects from `DataSet`.
  - **Output**: 9 contiguous `float32` CPU tensors: 8 time-series tensors `(T, 241, 480)` (`pm2p5`, `u`, `v`, `wind`, `blh`, `t2m`, `d2m`, `ssrd`) and 1 static tensor `(241, 480)` (`lsm`).

**`train_datasets` / `test_datasets`** [utilize.py]

- **Responsibility**: Wraps the 9 preprocessed CPU tensors in an `nn.Module` container so time-series data stays in system RAM while exposing `forward()` and `(t, t+1)` indexing.
- **Input / Output**:
  - **Input**: `(start_year, start_month, end_year, end_month)`.
  - **Output**: Tuple of the 9 CPU tensors `(pm2p5, u, v, wind, blh, t2m, d2m, ssrd, lsm)` returned by `data()`.

### 2. Model Construction & One-Time Initialization

**`load_model()` $\to$ `Model`** ([main.py], [model.py])

- **Responsibility**: Instantiates `Model` (inheriting `assemble`) with the 9 dataset tensors and `SUPG=True`, logs dataset statistics, and moves model parameters/buffers to the target compute device.
- **Input / Output**:
  - **Input**: `months` tuple, `device` (`cuda` or `cpu`), `split`, and the 9 CPU tensors from `train_datasets`/`test_datasets`.
  - **Output**: Initialized `Model` instance `net` on `device`.

**`EarthGrid`** ([model.py])

- **Responsibility**: Constructs the $0.75^\circ \times 0.75^\circ$ global spherical mesh (`241 x 480` nodes), spherical angles (`phi`, `theta`), 3D Cartesian coordinates (`x`, `y`, `z`), and triangular element geometry (`point_1`, `point_2`, `point_3`, `Area`).
- **Input / Output**:
  - **Input**: Grid constants (`R_EARTH = 6.371e6`, `d_lat = 0.75`, `d_lon = 0.75`).
  - **Output**: Registered `float64` grid buffers (`phi`, `theta`, `x`, `y`, `z`, `lon_grid`, and triangle vertices/areas).

**`weak_pde`** ([model.py])

- **Responsibility**: Encapsulates the P1 triangular finite-element basis values/gradients (`test_function`), lumped nodal mass (`lumped_mass`), and element-level advection/diffusion operators on the `EarthGrid`.
- **Input / Output**:
  - **Input**: `EarthGrid` instance and triangle vertex/base latitudes.
  - **Output**: Basis values `N`, reference gradients `grad`, and per-triangle lumped mass `(M_A, M_B, M_C)`.

**`assemble._build_mass()`** ([model.py])

- **Responsibility**: Accumulates triangle-level lumped masses across all latitude bands into the global diagonal mass buffer `self.mass`.
- **Input / Output**:
  - **Input**: `self.grid.phi` and `self.weak_pde.lumped_mass()`.
  - **Output**: Registered `float64` buffer `self.mass` of shape `(241, 480)`.

**`SUPG.__init__()`** [SUPG.py]

- **Responsibility**: Precomputes and registers the geometric metric and north/south triangle basis gradient buffers used for Streamline-Upwind Petrov-Galerkin (SUPG) stabilization.
- **Input / Output**:
  - **Input**: Parent `assemble` model (for `weak_pde.grid` and `test_function`).
  - **Output**: Scalar constants (`d_theta`, `delta_phi`, `arc`, `metric`) and registered buffers `grad_north`, `grad_south`.

**`Diffusivity` & `SourceSink`** [encoder.py]

- **Responsibility**: Initializes the two width-256, 3-hidden-layer SiLU MLPs (`mlp(6, 1)` and `mlp(6, 2)`) and zero-initialized per-cell learnable scale parameters (`k_scale`, `source_scale`, `lambda_scale`).
- **Input / Output**:
  - **Input**: Optional initial scale tensors (defaulting to `torch.zeros(241, 480)`).
  - **Output**: Trainable `Diffusivity` and `SourceSink` submodules attached to `Model`.

### 3. Optimizer Setup

**`learning_rates(net)` $\to$ `torch.optim.Adam`** [main.py]

- **Responsibility**: Estimates conservative per-field learning rates (`source_lr`, `lambda_lr`, `k_lr`) from the first frame's encoder sensitivities and builds an Adam optimizer with 4 parameter groups (3 scale fields + combined MLP encoder weights at `1e-5`).
- **Input / Output**:
  - **Input**: Initialized `Model` `net` (first frame `t=0` features and `pm2p5[0]`).
  - **Output**: `torch.optim.Adam` optimizer `opt` with 4 parameter groups.

### 4. Per-Start-Frame Training Loop (`t = 0 .. nstart - 1`)

**`rollout(net, t)`** [main.py]

- **Responsibility**: Autoregressively forecasts `ROLLOUT_STEPS` future 3-hour frames starting from observed concentration at frame `t`, pairing predictions with ground-truth targets.
- **Input / Output**:
  - **Input**: `net` and start frame index `t`.
  - **Output**: `(preds, targets)`, each of shape `(ROLLOUT_STEPS, 241, 480)`.

**`advance(net, conc, t + k)`** [main.py]

- **Responsibility**: Advances the concentration field `conc` by one 3-hour step (`d_t = 10800s`) using meteorological forcing from frame `t + k` fetched to device via `assemble._frame()`.
- **Input / Output**:
  - **Input**: `net`, current concentration `conc` `(241, 480)`, and time index `t + k`.
  - **Output**: Next-step concentration `conc_next` `(241, 480)`.

**`features()`** [encoder.py]

- **Responsibility**: Stacks the 6 meteorological and static surface fields along the last dimension into a per-grid-cell feature tensor.
- **Input / Output**:
  - **Input**: `blh`, `t2m`, `d2m`, `ssrd`, `wind`, `lsm`, each `(241, 480)`.
  - **Output**: Stacked feature tensor `x` of shape `(241, 480, 6)`.

**`Diffusivity.forward()`** [encoder.py]

- **Responsibility**: Maps the 6-channel atmospheric features through the diffusivity MLP and per-cell `k_scale` with `softplus` to produce strictly positive turbulent diffusivity `K`.
- **Input / Output**:
  - **Input**: `(blh, t2m, d2m, ssrd, wind, lsm)`.
  - **Output**: Diffusivity field `K` of shape `(241, 480)` ($K > 0$).

**`SourceSink.forward()`** [encoder.py]

- **Responsibility**: Predicts non-negative emission rate `L` ($\mu\text{g/m}^3\text{/s}$) and bounded removal rate `lam` ($\text{s}^{-1}$) to compute the net source/sink rate `S = L - lam * conc`.
- **Input / Output**:
  - **Input**: `pm2p5` (`conc`) and `(blh, t2m, d2m, ssrd, wind, lsm)`.
  - **Output**: Net source/sink tendency `S` of shape `(241, 480)`.

**`assemble.residual_vector()`** [model.py]

- **Responsibility**: Evaluates the weak-form spatial PDE residual (advection + diffusion + batched `SUPG_matrix`) across all north and south latitude-band triangles in `float64` and scatters element contributions back to grid nodes.
- **Input / Output**:
  - **Input**: `C` (`conc`), `u`, `v`, `K` (all `(241, 480)`), and step size `h = d_t`.
  - **Output**: Assembled nodal residual vector `r` of shape `(241, 480)` (cast back to `C.dtype`).

**Explicit Euler Update (`conc_next`)** [main.py]

- **Responsibility**: Performs a lumped-mass forward Euler time step combining PDE transport (`r / mass`) and net source/sink (`S`), clamping negative concentrations to zero.
- **Input / Output**:
  - **Input**: `conc`, `S`, `r`, `net.mass` (all `(241, 480)`), and `d_t`.
  - **Output**: Non-negative next-step forecast `conc_next` `(241, 480)`.

**`prediction_loss()`**

- **Responsibility**: Computes the area-weighted Smooth L1 loss ($\beta = 1.0$) averaged over rollout frames plus a quadratic penalty on any negative values in `source_scale`, `lambda_scale`, or `k_scale`.
- **Input / Output**:
  - **Input**: `pred`, `target` `(ROLLOUT_STEPS, 241, 480)`, normalized area `weight` `(241, 480)`, and `net`.
  - **Output**: Scalar total `loss` and scalar `penalty` (`neg`).

**Backpropagation & Optimizer Step**

- **Responsibility**: Clears gradients, backpropagates `loss`, clips global parameter gradient norms to `1.0`, and updates all 4 Adam parameter groups.
- **Input / Output**:
  - **Input**: Scalar `loss` and optimizer `opt` parameter list.
  - **Output**: Updated model parameters in `net` (and optimizer state).

### 5. Evaluation & Checkpointing

**`evaluate()` / `evaluation.py`**

- **Responsibility**: Evaluates the trained model over up to `EVAL_STEPS` start frames (on the training tail if `EVAL is None`, or a held-out split otherwise) without gradients, reporting `L2Norm`, `H1Seminorm`, and area-weighted `rmse`, `mae`, `nmb`, and `r2`.
- **Input / Output**:
  - **Input**: Trained `net` (or `held_out` loaded with `net.state_dict()`), `label`, and `tail` flag.
  - **Output**: Dictionary `mean` of averaged evaluation metrics and formatted console output.

**`torch.save()` $\to$ `checkpoint.pt`**

- **Responsibility**: Persists the trained model weights and training month range to disk as a PyTorch checkpoint.
- **Input / Output**:
  - **Input**: `{"model": net.state_dict(), "months": TRAIN}`.
  - **Output**: Serialized checkpoint file at [checkpoint.pt](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/checkpoint.pt).
