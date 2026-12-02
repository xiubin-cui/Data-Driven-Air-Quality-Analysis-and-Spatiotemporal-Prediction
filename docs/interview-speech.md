| Area                     | Example question                                                                               | Points |
| ------------------------ | ---------------------------------------------------------------------------------------------- | ------ |
| **Your part**            | Walk me through this function you wrote. What does this line do?                               | 2      |
| **The whole project**    | How does the data get from the input to the result? Explain a part a teammate built.           | 2      |
| **Scaling**              | What happens with 10 times more data? Which step would be slowest?                             | 2      |
| **Testing**              | What does this test check? What is not tested?                                                 | 2      |
| **Decisions and agents** | Why did you choose this design over another? When was the agent wrong, and how did you notice? | 2      |

Hi, professor and TA. Our project builds a hybrid physics-informed machine learning model to predict the global PM2.5. The training script steps forward one 3-hour interval at a time and fits the next observed concentration.

### Your part: Walk me through this function you wrote. What does this line do?

In this project, I'm responsible for model development, training, and optimization. My main function is `train(net, opt)` in `code/main.py`, which runs a chronological pass over 3-hourly global frames to train two width-256 MLPs — SourceSink and Diffusivity — plus three per-cell (241, 480) spatial scale maps.

Before entering the loop, train sets up four things:

1. It calls `start_frames(net)` to compute `nstart` — the number of frames that have ROLLOUT_STEPS observed future frames after them.
2. It computes normalized spherical surface-area weights weight = `net.mass / net.mass.sum()`, which sum to 1 across the globe so tiny polar grid cells don't distort training.
3. It flattens all trainable parameters from Adam's four parameter groups into `params` for gradient clipping
4. It creates `score = scorer(net)` for our six evaluation metrics and initializes `history` with 50 steps to track sliding averages.

Inside for t in range(nstart):, each step executes a full physics–ML update:

- First, `rollout(net, t)` starts from the observed concentration `net._frame(net.pm2p5, t)` and chains `advance` for `ROLLOUT_STEPS` 3-hour steps, returning stacked predictions and ground-truth targets.
- Next, `prediction_loss(pred, target, weight, net)` computes an area-weighted `Smooth L1` loss (`beta=1.0`) averaged over rollout frames, plus a quadratic penalty on any negative entries in `source_scale`, `lambda_scale`, or `k_scale`.
- Then we run `opt.zero_grad(set_to_none=True)` to clear gradients without zero-filling memory, `loss.backward()` through the PDE solver and MLPs, `torch.nn.utils.clip_grad_norm_(params, 1.0)` to tame gradients from extreme smoke plumes
- Finally, we score the detached final rollout frame `pred[-1]` against `target[-1]`, push the scalars into `history`, and print the 50-step sliding average every `50` steps and on the final step."

### The whole project: How does the data get from the input to the result?

1. **Disk to CPU Tensors:** Monthly ERA5 meteorology parameter, EAC4 `pm2p5`, and static land-sea mask are read lazily and standardized into 9 CPU tensors

2. **Model Initialization:** Load ERA5 wind and meteorology with EAC4 PM2.5 into a Model on device, which precomputes `EarthGrid` coordinates, `weak_pde` geometry, `SUPG` reference gradients, and the `(241, 480)` lumped surface-area `mass` buffer.

3. **Rollout & Physics-ML Step:**

4. **Optimization, Evaluation:** We computes area-weighted Smooth L1 + negative-scale penalty, backpropagates, clips gradient norm at `1.0`, and steps Adam. After training, `evaluate` scores predictions with `L2Norm`, `H1Seminorm`, and `ml_errors`

### The whole project: Explain a part a teammate built.

**10× more time steps (e.g., 40 months / ~9,600 frames):**

- **Memory:** `load_range` holds all 9 tensors in CPU RAM, so RAM grows ~10×
- **Runtime:** Both NetCDF loading and the sequential training loop scale linearly (~10×).

### Scaling: What happens with 10 times more data? Which step would be slowest?

**Unit tests (synthetic inputs, no disk files):**

- `test_UT1_iter_months`: Verifies year-boundary iteration and `ValueError` on invalid months
- `test_UT2_unit_conversion`: Verifies `pm2p5_ug` ($\text{kg/m}^3 \to \mu\text{g/m}^3$, negatives/`NaN` $\to 0$, `float32`) and `ssrd_wm2` ($\text{J/m}^2 \to \text{W/m}^2$).
- `test_UT3_lumped_mass_covers_sphere`: Verifies `Model.mass > 0` everywhere and sums to $4\pi R^2$ within `1e-4` relative error.
- `test_UT5_constant_field_residual`: Verifies `residual_vector` of a constant field is $\approx 0$ (ratio $< 10^{-12}$ vs. a random field) under random wind and diffusivity.

**Functional tests (real ERA5/EAC4 files and `code/checkpoint.pt`):**

- `test_FT1_load_and_merge_month`: Verifies `DataSet(2022, 1)` merges ERA5 + EAC4 on `(248, 241, 480)` and raises `FileNotFoundError` for missing months (`2030-01`).
- `test_FT2_training_dataset`: Verifies `train_datasets(2022, 1, 2022, 1)` yields `247` `(9-tuple, target)` pairs, finite non-negative `pm2p5`, and `IndexError` out of bounds.
- `test_FT3_one_step_forecast`: Verifies untrained `Model.C_predict(d_t, 0)` on January data returns finite `(241, 480)` predictions.
- `test_FT5_trained_forecast_non_negative`: Loads `code/checkpoint.pt` and verifies `C_predict` over 40 April frames never predicts negative `PM2.5`.

### Decisions and agents: Why did you choose this design over another? When was the agent wrong, and how did you notice? | 2 |

**Why this design over another:**

1. **Weak-form triangular FEM + omitting polar-base strips vs. finite differences or flat CNNs:** On a $0.75^\circ$ spherical grid, finite differences or flat convolutions treat tiny polar cells the same as equatorial cells, blow up when dividing by $\cos\phi$ at $\pm 90^\circ$, and amplify noise in second derivatives. Weak-form FEM shifts one derivative onto smooth test functions and weights fluxes by true spherical surface area.
2. **Physics + constrained ML closures vs. pure ML:** Pure ML ignores wind transport conservation across shifting weather regimes, while pure physics lacks unknown local emissions/mixing. Constraining `Diffusivity` (`softplus`) and `SourceSink` (`softplus` + capped `sigmoid` + `raw_bias = 4.0`) prevents unphysical negative diffusivity or single-step blow-ups.

**When was the agent wrong, and how did you notice?**

- **Path / environment assumptions:** Earlier code/docs assumed `data/` and `lsm.nc` lived under `code/data/` or `EAC4_DIR/lsm.nc`, which caused `FT1`–`FT3` to fail with `FileNotFoundError` when run from the project structure—noticed immediately by running `test.py -v` and checking the actual directory layout (`code/read_datasets.py:5-31` is now updated to `ROOT / "data"`).
- **Leftover uncalled method bug:** In `code/model.py:138`, `weak_pde.advection_matrix` still references `self.device` even though `weak_pde` has no `.device` attribute (only `self.grid.phi.device`), which was bypassed once `assemble.residual_vector` vectorized the math—noticed by reading the method signature and comparing it with `diffusion_matrix` (`grad.device`).
