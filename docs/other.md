I am working on my DSC-200 project, a physical-based PM2.5 model. It solves an advection-diffusion equation on ERA5 data, and neural networks learn the source-sink and diffusivity terms.

The model runs, achieving R^2 of 0.77 and MAE at 3ug globally. However, it is because most of the checkpoints are on sea with nearly no PM2.5. In areas like Taklamakan Desert, the errors are extremely large.

I would like your advice on how to improve it. In particular: What would be an appropriate baseline for evaluating this hybrid physical-ML model? What experiments would demonstrate that the physical solver actually improves prediction?

Besides, another question lies in: How can I identify advection-dominated and diffusion-dominated regions in my mode? Parameter compensation may lead to physically unrealistic parameter values despite accurate model predictions, and how to improve it?

---

The baseline would depend on the exact prediction task you have in mind. If you are advecting based on ERA5 data then presumably this is more of a hind-cast or data assimilation approach (which assumes you know what the weather was) rather than a forecasting task? In that case I think there is a fair amount of literature around on downscaling PM2.5 from e.g. the CAMS aerosol product that ERA5 already includes so I would compare against that.

Alternatively if you really are trying to forecast by training on ERA5, you might want to compare with this paper, but that's a harder task I suspect.

---

Data Source

- https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download
- https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4?tab=overview

---

**Discussion** Weak PDE + Explicit Lagrangian Algorithm (Comparison with Models/Solvers from Other Studies)

1. **Low statistical reliance:** Based on environmental science tipping points theory, once certain parameters cross specific thresholds, the entire system enters a chaotic regime, rendering statistical models unreliable. Therefore, semi-Lagrangian methods (implicit equation solvers) are avoided.
2. **Weak solutions rather than strong solutions:** Sampling grid issues (0.75° longitude/latitude sampling points)—near the equator, sampling points are relatively sparse/far apart, whereas in the polar regions, sampling points are densely concentrated. The integral form is smoother, reducing errors caused by local blow-up points (singularities).

**Question:** Model hallucination issue ($Y_{\text{predict}} = Y_{\text{observe}}$, $X_{\text{predict}} \neq X_{\text{observe}}$): Root cause—in order to fit the errors, the model deliberately increases the weight of the learnable parameters, thereby neglecting the underlying physical laws that should be respected.

---

Here is a **5-minute project interview script** tailored to your role (**Machine Learning — `train(net, opt)` in [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L201-L238)**) and structured directly around all five rubric areas (10 points total).

At a normal speaking pace (~135–145 words/min), the spoken script takes **~4 minutes 45 seconds**, leaving a small buffer for follow-up interruptions.

---

## 5-Minute Presentation Script

### 1. Opening & Your Part: `train(net, opt)` (~1 min 30 sec | 2 pts)

"Hi, I worked on the machine learning training and optimization pipeline for our global PM2.5 advection–diffusion model. My main function is `train(net, opt)` in `code/main.py`, which runs a chronological pass over 3-hourly global frames to train two width-256 MLPs—`SourceSink` and `Diffusivity`—plus three per-cell `(241, 480)` spatial scale maps.

Before entering the loop, `train` sets up four things:

1.  It calls `start_frames(net)` to compute `nstart`—the number of frames that have `ROLLOUT_STEPS` observed future frames after them (`959` steps for our 4-month, `960`-frame Jan–Apr 2022 dataset when `ROLLOUT_STEPS = 1`).
2.  It computes normalized spherical surface-area weights `weight = net.mass / net.mass.sum()`, which sum to `1` across the globe so tiny polar grid cells don't distort training.
3.  It flattens all trainable parameters from Adam's four parameter groups into `params` for gradient clipping—three per-cell scale maps using adaptive learning rates estimated by `learning_rates(net)`, and the shared MLP encoders using `1e-5`.
4.  It creates `score = scorer(net)` for our six evaluation metrics and initializes `history` with `deque(maxlen=LOG_WINDOW)` (`50` steps) to track sliding averages.

Inside `for t in range(nstart):`, each step executes a full physics–ML update:

- First, `rollout(net, t)` starts from the observed concentration `net._frame(net.pm2p5, t)` and chains `advance` for `ROLLOUT_STEPS` 3-hour steps, returning stacked predictions and ground-truth targets.
- Next, `prediction_loss(pred, target, weight, net)` computes an area-weighted `Smooth L1` loss (`beta=1.0`) averaged over rollout frames, plus a quadratic penalty on any negative entries in `source_scale`, `lambda_scale`, or `k_scale`.
- We immediately guard with `if not torch.isfinite(loss): raise FloatingPointError(...)` so a `NaN` or `Inf` can't corrupt the optimizer state.
- Then we run `opt.zero_grad(set_to_none=True)` to clear gradients without zero-filling memory, `loss.backward()` through the PDE solver and MLPs, `torch.nn.utils.clip_grad_norm_(params, 1.0)` to tame gradients from extreme smoke plumes, and `opt.step()`.
- Finally, we score the detached final rollout frame `pred[-1]` against `target[-1]`, push the scalars into `history`, and print the 50-step sliding average every `50` steps and on the final step."

---

### 2. The Whole Project & Teammate's Component (~1 min 00 sec | 2 pts)

"Zooming out to the whole pipeline from raw input to final output:

**Data ingestion (Jiachen's part):** `DataSet` in `code/read_datasets.py` and `load_range` in `code/utilize.py` load monthly ERA5 meteorology and EAC4 `PM2.5` NetCDF files plus `lsm.nc`, align latitudes north-to-south (`+90°` to `-90°`), convert `PM2.5` to $\mu\text{g/m}^3$ and `ssrd` to $\text{W/m}^2$, derive scalar wind speed, and store nine `float32` tensors in CPU RAM.
**Numerical solver (Chengping's part):** In `code/model.py`, `load_model` builds `Model(..., SUPG=True)`. At each 3-hour step, `assemble._frame` moves just one `(241, 480)` slice to the compute device. `Diffusivity` and `SourceSink` in `code/encoder.py` predict $K$ and $S = L - \lambda C$, and then Chengping's `assemble.residual_vector` computes the spatial transport residual. Instead of assembling a giant sparse matrix, it groups the `239` non-polar latitude bands and `480` longitudes into north-based and south-based triangle tuples using `nodes(...)`—wrapping longitude `479` back to `0` with `torch.roll(..., -1, -1)`—casts to `float64`, builds batched `(239, 480, 3, 3)` advection and diffusion operators, adds `SUPG.SUPG_matrix` from `code/SUPG.py` to suppress high-wind ripples, multiplies `-op @ cc`, and scatters vertex fluxes back onto the `(241, 480)` grid via `torch.index_add`.
**Step, Evaluate & Save (Yikun's evaluation):** Explicit Euler updates $\widehat{C} = \max(0, C + \Delta t(S + r / M))$, Yikun's `L2Norm`, `H1Seminorm`, and area-weighted `ml_errors` in `code/evaluation.py` score the run, and `main()` saves `code/checkpoint.pt`."

---

### 3. Scaling: 10× More Data & Slowest Step (~45 sec | 2 pts)

> "What happens with 10× more data depends on which dimension scales:
>
> - **10× more time steps** (e.g., 40 months / ~9,600 frames instead of 960): CPU RAM grows ~10× because `load_range` holds the full time series in host memory (with a temporary peak during `torch.cat`), **but GPU VRAM does not grow**, because `assemble._frame` streams only one `(241, 480)` frame at a time to the device. Training runtime scales linearly (~10×) in both NetCDF loading and the sequential `for t in range(nstart)` loop.
> - **10× more spatial grid points** (finer resolution): Every per-frame tensor, MLP evaluation, and `(band, lon, 3, 3)` `float64` operator grows ~10× in memory and compute per step—and smaller mesh spacing $h_T$ would tighten explicit Euler stability, requiring smaller time steps $\Delta t$ under strong winds.
> - **Slowest step:** Inside the training loop, **`assemble.residual_vector` (including `SUPG.SUPG_matrix` and `torch.index_add` in `float64`) together with `loss.backward()`** through the PDE, SUPG, and width-256 MLPs is the dominant bottleneck per step—especially on CPU or if `ROLLOUT_STEPS > 1`."

---

### 4. Testing: What Is Checked vs. Untested (~45 sec | 2 pts)

> "Our automated suite in `code/test.py` has **8 tests**—4 unit tests on synthetic inputs and 4 functional tests on real NetCDF files and `code/checkpoint.pt`, all documented in `docs/interview.md` as passing (`8` tests OK):
>
> - **Unit tests** check `iter_months` year rollovers and invalid-range errors (`UT1`), `pm2p5_ug` and `ssrd_wm2` unit conversions and `NaN`/negative clamping (`UT2`), that lumped `Model.mass` is strictly positive everywhere and sums to $4\pi R^2$ within `1e-4` (`UT3`), and that `residual_vector` of a constant field is near zero (`< 1e-12` relative to a rough field, `UT5`).
> - **Functional tests** check `DataSet(2022, 1)` loading/merging and `FileNotFoundError` on missing months (`FT1`), `train_datasets` returning `247` finite non-negative `(input, target)` pairs (`FT2`), finite one-step `Model.C_predict` (`FT3`), and non-negative predictions from `code/checkpoint.pt` over 40 April frames (`FT5`).
>
> **What is NOT tested:**
>
> 1. `SUPG=True`—`dummy_model()`, `FT3`, and `FT5` all default to `SUPG=False`, so `code/SUPG.py` isn't exercised by `test.py`.
> 2. `code/evaluation.py`—`L2Norm`, `H1Seminorm`, and `ml_errors` have no automated tests.
> 3. `code/main.py`—`advance`, multi-step `rollout`, `prediction_loss`, `learning_rates`, `train`, and `evaluate` are untested.
> 4. Unused legacy single-triangle methods `weak_pde.advection_matrix` and `diffusion_matrix` in `code/model.py`."

---

### 5. Decisions & Agents (~45 sec | 2 pts)

> "On key design choices:
>
> - **In `train` and the closures:** We used **area-weighted Smooth L1** (`beta=1.0`) plus a negative-scale penalty and gradient clipping at `1.0` instead of unweighted MSE—that stops rare smoke spikes (up to `34,424 ug/m3` in our training data) and tiny polar cells from destabilizing gradients, while `learning_rates(net)` caps initial Adam step sizes from frame `0` sensitivities. And in `encoder.py`, `softplus`, capped `sigmoid` (`lambda * dt < 0.5`), and `raw_bias = 4.0` keep diffusivity positive and prevent single-step negative blow-ups.
> - **In the solver:** Weak-form triangular FEM with row-sum mass lumping, omitted polar-base strips, and matrix-free batched tensors avoids polar $1/\cos\phi$ singularities, avoids noisy second derivatives, and avoids differentiating through a `115,680 × 115,680` sparse linear solve.
>
> **When the agent was wrong and how we noticed:**
>
> 1. **Path assumptions:** Earlier agent-generated code/docs assumed `data/` and `lsm.nc` lived under `code/data/` or `EAC4_DIR/lsm.nc`. Running `test.py -v` immediately failed `FT1`–`FT3` with `FileNotFoundError`, which led us to inspect the directory layout and fix `code/read_datasets.py` to resolve `ROOT / "data"`.
> 2. **Leftover bug in `weak_pde.advection_matrix`:** At `code/model.py:170`, it references `self.device` even though `weak_pde` has no `.device` attribute—hidden because `residual_vector` bypassed it, and caught by reading the method alongside `diffusion_matrix` (which uses `grad.device`).
> 3. **Checkpoint schema drift:** The older root `checkpoint.pt` (width-16 MLPs, no `lambda_scale`, no `supg` buffers) was incompatible with the current `Model(..., SUPG=True)` (width-256 MLPs), caught by inspecting `state_dict()` keys and seeing `test_FT5` require `strict=False` and `lon_grid` filtering."

---

## Rapid-Fire Follow-Up Cheat Sheet ("What does this line do?")

Use these exact references if the instructor points at a line in [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py) or [encoder.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/encoder.py):

| File & Lines                                                                                                 | Code                                                                                            | Crisp Answer                                                                                                                                                                                             |
| :----------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L206)          | `weight = net.mass / net.mass.sum()`                                                            | Normalizes each cell's spherical surface area so weights sum to `1`, preventing small polar cells from dominating the loss.                                                                              |
| [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L207)          | `params = [p for group in opt.param_groups for p in group["params"]]`                           | Collects all trainable tensors across the 4 Adam parameter groups into one flat list for `clip_grad_norm_`.                                                                                              |
| [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L211)          | `history = {key: deque(maxlen=LOG_WINDOW) ...}`                                                 | Creates bounded `50`-step FIFO queues so console logs show smooth recent averages instead of noisy single-step spikes.                                                                                   |
| [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L216-L217)     | `if not torch.isfinite(loss): raise FloatingPointError(...)`                                    | Fails fast if `loss` turns `NaN` or `Inf`, preventing corrupt gradients from being applied by `opt.step()`.                                                                                              |
| [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L220)          | `opt.zero_grad(set_to_none=True)`                                                               | Resets gradients by setting `.grad = None` instead of filling tensors with zeros, reducing memory-write overhead.                                                                                        |
| [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L224)          | `torch.nn.utils.clip_grad_norm_(params, 1.0)`                                                   | Rescales the global parameter gradient vector whenever its L2 norm exceeds `1.0`, stabilizing updates on sharp smoke plumes.                                                                             |
| [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L228-L230)     | `scores = score(pred[-1], target[-1])` + `.detach()`                                            | Evaluates `L2`, `H1`, and `ml_errors` on the final forecast frame only, detaching tensors to avoid holding the autograd graph in `history`.                                                              |
| [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py#L113-L116)     | `F.smooth_l1_loss(..., beta=1.0)` + `negative.square().mean()`                                  | Quadratic error below `1 ug/m3` and linear above `1` (outlier-robust), plus a penalty that is zero iff all three scale maps stay `>= 0`.                                                                 |
| [encoder.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/encoder.py#L74-L78) | `raw_L = self.source_scale * y_L - self.raw_bias` (`4.0`), `softplus`, `sigmoid * (0.5 / step)` | `-4.0` starts an untrained run near pure transport (`scale=0`), `softplus` enforces $L > 0$, and `sigmoid * (0.5 / dt)` keeps $\lambda \Delta t < 0.5$ so explicit decay cannot go negative in one step. |
| [model.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/model.py#L324)        | `torch.stack((row_a, torch.roll(row_a, -1, -1), row_c), -1)`                                    | Pairs vertex `A` with eastern neighbor `B` (wrapping column `479` to `0` periodically) and apex `C` on the adjacent row.                                                                                 |
| [SUPG.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/SUPG.py#L21)           | `object.__setattr__(self, "model", model)`                                                      | Stores the parent `Model` without registering it as an `nn.Module` child, preventing infinite recursion during `.to(device)`.                                                                            |

---

### Sources Referenced

- Interview guide: [interview.md](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/docs/interview.md)
- Technical report: [project-report.md](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/docs/project-report.md)
- Source code: [main.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/main.py), [encoder.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/encoder.py), [model.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/model.py), [SUPG.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/SUPG.py), [utilize.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/utilize.py), [read_datasets.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/read_datasets.py), [evaluation.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/evaluation.py), [test.py](file:///Users/cxb/Desktop/course/DSC200-dsp-ucsd-fa26/project-workshop/code/test.py)
