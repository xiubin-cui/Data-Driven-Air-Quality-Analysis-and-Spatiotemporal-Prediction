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
