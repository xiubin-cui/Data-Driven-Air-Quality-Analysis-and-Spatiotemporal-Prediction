## DSC-200 Project Update

### **Group**

- **Student Names**: Chengping Lou, Yikun Zhang, Xiubin Cui, Jiachen Wan
- **Contact Person**: Chengping Lou \- email: c5lou@ucsd.edu \- Tel: \+1 (832)-774-0656
- **Proposed Project Title**: Data-Driven Air Quality Analysis and Spatiotemporal Prediction

### **1\. Introduction**

#### **1.1 Background and Goal**

Air pollution, particularly fine particulate matter (PM2.5), poses significant environmental and public health risks. Predicting PM2.5 concentrations is challenging because atmospheric conditions, pollutant transport, and local emissions interact dynamically over time and space.

The project aims to develop a data-driven air quality prediction system that integrates historical pollution concentrations with meteorological data to forecast future PM2.5 distributions.

Our modeling approach focuses on a hybrid physics-machine learning framework that combines neural networks with a spherical advection-diffusion partial differential equation (PDE). The neural networks estimate effective pollution source and removal terms, while the numerical solver simulates pollutant transport and diffusion.The intended users include environmental researchers studying pollution patterns and, through future visualization capabilities, individuals interested in understanding air quality trends.

#### **1.2 In Scope**

The project includes:

1. **Data Integration and Preprocessing:** Load and align historical PM2.5 concentrations from EAC4 and meteorological variables from ERA5, including wind, temperature, humidity-related measurements, precipitation, and solar radiation.
2. **PM2.5 Prediction:** Develop a physics-ML model that integrates neural network predictions of source and sink terms with an advection-diffusion PDE.
3. **Historical Pattern Modeling:** Incorporate a ConvLSTM component to capture spatial and temporal patterns in historical pollution and meteorological data.
4. **Model Evaluation:** Evaluate predicted PM2.5 concentrations against reference data and compare the hybrid model with simpler baselines using prediction error metrics.

#### **1.3 Out of Scope**

The following capabilities are outside the current core implementation:

1. Predicting additional pollutants, such as PM10 and SO2.
2. Developing a complete atmospheric chemistry simulation or identifying individual emission sources.
3. Establishing causal relationships between climate change and air pollution.
4. Providing real-time operational forecasts or public health alerts.
5. Deploying a production-ready, publicly accessible monitoring dashboard.

These boundaries allow the team to focus on implementing and evaluating PM2.5 prediction methods within the course timeline.

#### **1.4 Work Distribution**

The project responsibilities are divided among four team members:

- **Yikun Zhang – Data Preparation:** Responsible for data collection, preprocessing, and integration.
- **Chengping Lou – Numerical Modeling:** Responsible for developing the physics-based model and numerical solver.
- **Xiubin Cui – Machine Learning:** Responsible for model development, training, and optimization.
- **Jiachen Wan – Evaluation and Visualization:** Responsible for performance evaluation, result analysis, and visualization.

All team members will collaborate on testing, documentation, and final project deliverables.

### **2\. Requirements**

#### **2.1 Functional Requirements**

**FR-01: Environmental Data Processing — High Priority**

Historical PM2.5 reanalysis fields from EAC4 and meteorological variables from ERA5 must be ingested, interpolated onto a unified spatiotemporal grid, and standardized into model-ready tensors

**Verification:** On valid raw inputs, the pipeline outputs temporally ordered tensors with matching spatial dimensions and explicitly documented physical units.

**FR-02: Spatiotemporal PM2.5 Prediction — High Priority**

Conditioned on a historical window of pollution and meteorological states, the framework must forecast future PM2.5 fields over a specified horizon by coupling neural estimates of effective source-sink terms with a spherical PDE numerical solver.

**Verification:** Given a valid historical context window and target horizon, the model outputs a sequence of PM2.5 concentration maps—one per forecast step—conforming to the target spatial resolution.

**FR-03: Model Evaluation and Baseline Comparison — High Priority**

Predicted PM2.5 fields must be benchmarked against ground-truth reanalysis data and compared against a simpler reference baseline.

**Verification:** Evaluated over identical test splits and lead times, the pipeline reports Root Mean Square Error (RMSE) for both the hybrid solver and a persistence baseline.

#### **2.2 Non-Functional Requirements**

**NFR-01: Numerical Stability and Output Validity — High Priority**

Time-stepping through the spherical PDE solver must remain numerically stable and preserve physical non-negativity across all validated operating regimes.

**Verification**: Stress tests on representative synthetic fields confirm that predicted concentrations remain finite (free of NaN or Inf values) and non-negative up to a predefined numerical tolerance.

**NFR-02: Reproducibility — High Priority**

All training and evaluation pipelines must guarantee deterministic reproducibility via versioned configurations, fixed dataset partitions, and serialized model checkpoints.

**Verification:** Re-evaluating a saved checkpoint under identical data splits, random seeds, and software environments reproduces prior predictions within standard floating-point precision.

**NFR-03: Modularity and Maintainability — Medium Priority**

The codebase must decouple data ingestion, neural parameterization, spherical PDE integration, and metric evaluation into standalone modules so individual components can be modified or debugged in isolation.

**Verification:** Each core stage is exposed via clean functional or class interfaces and passes independent unit or smoke tests without invoking the full training loop.

### **3\. Data Models**

#### **3.1 Description**

The project uses two gridded reanalysis products from ECMWF (European Centre for Medium-Range Weather Forecasts). Both cover the whole globe, January–April 2022, every 3 hours, on the same 0.75° × 0.75° latitude–longitude grid.

**ERA5 meteorology** is sourced from the ECMWF ERA5 surface-level reanalysis dataset. Within the project, these variables serve as the core model drivers: wind fields provide the advection velocity, while boundary-layer height, temperature, and humidity feed into the source and sink terms.

**EAC4 PM2.5** is obtained from the CAMS global reanalysis (EAC4) dataset. In this framework, it represents the target variable C (near-surface PM2.5 mass concentration), functioning as both the initial condition and the ground truth for predicting the next time step.

#### **3.2 Schema and Storage**

**Format (Rows & Columns)**:

Each file is a 3D tensor representing a data cube with dimensions (time, latitude, longitude).

- time: Up to 248 steps per month (3-hourly, datetime64[ns]).
- latitude: 241 points (90.0° to -90.0°, step -0.75°).
- longitude: 480 points (0.0° to 359.25°, step +0.75°, periodic).

**Key Variables**:

- ERA5: u10, v10 (wind speed, m/s), blh (boundary layer height, m), t2m (temperature, K), tp, ssrd.
- EAC4: pm2p5 (PM2.5 concentration, kg/m³).

**Storage and Management**:

- **On disk:** Stored locally as read-only NetCDF files (.nc) in the data/ directory.
- **In memory:** Accessed lazily via xarray.open_dataset in the DataSet class. Loaded into memory one month at a time, merged, and converted to torch.float64 tensors of shape (241, 480\) for numerical stability in PDE solver computations.

#### 3.3 Assumptions & Constraints

1. **Common grid and clock.** ERA5 and EAC4 share the same 241×480 grid and 3-hourly timestamps, so they can be merged by label with no regridding or interpolation.
2. **Units.** The PDE is written in µg m⁻³ but EAC4 stores kg m⁻³, so a factor of 10⁹ is needed before use. tp (m) and ssrd (J m⁻²) are accumulated over the forecast step and must be differenced or converted to rates (per second) before they are used as source/sink drivers.
3. **Reanalysis, not observation.** PM2.5 comes from a model-assimilated product with a coarse resolution of about 83 km at the equator. It describes regional transport well but not local urban peaks. Results cannot be read as station-level truth.
4. **Pole rows and grid distortion.** The lat–lon grid is uneven: zonal spacing is R·cosφ·Δθ, shrinking towards the poles. The 480 pole values are copies of one point and are averaged back after each step. Longitude is periodic.

#### 3.4 System Architecture Diagrams 

```PlantUML
@startuml
title Component Diagram: Infrastructure for Analysis

skinparam componentStyle rectangle
skinparam linetype ortho

node "External Sources" {
    [ECMWF ERA5\n(Meteorology)] as ERA5_SRC
    [CAMS EAC4\n(PM2.5)] as EAC4_SRC
}

database "Local Storage" {
    [ERA5 NetCDF Files] as ERA5_NC
    [EAC4 NetCDF Files] as EAC4_NC
}

package "Core System" {
    [DataSet Reader\n(xarray)] as READER
    [EarthGrid Model] as GRID
    [weak_pde Solver\n(PyTorch)] as SOLVER
}

cloud "Outputs" {
    [PM2.5 Predictions] as PRED
}

' Data Ingestion
ERA5_SRC --> ERA5_NC : Download/GRIB to NC
EAC4_SRC --> EAC4_NC : Download/GRIB to NC

' Reading Local Data
ERA5_NC --> READER : Read features
EAC4_NC --> READER : Read target

' Core Processing
READER --> SOLVER : Tensors (u, v, C)
GRID --> SOLVER : Grid Geometry

' Final Output
SOLVER --> PRED : Step-by-step output
@enduml
```

**Description of diagram:** This diagram illustrates the physical architecture and infrastructure of the analysis pipeline. It shows how raw data from external sources is stored locally as NetCDF files, read into memory by the DataSet reader using xarray, and then passed to the PyTorch-based PDE solver, which relies on the EarthGrid geometry module to produce final PM2.5 predictions.

**Why pick this type of diagram:** A Component Diagram is ideal for visualizing the "infrastructure for analysis." It abstracts away code-level intricacies and provides a high-level structural view of how data storage, processing modules, and external libraries interact, making it easy to understand the system's deployment and data ingestion pipeline.

```PlantUML
@startuml
title Class Diagram: Data Models & Solver Model
skinparam linetype ortho

class DataSet {
  +Year : int
  +Month : int
  +get_ERA5_data(feature) : xarray.Dataset
  +get_EAC4_data(feature) : xarray.Dataset
}

class Variables <<Data Structure>> {
  +u10, v10 : m/s
  +blh, tp, ssrd, t2m, d2m : float
  +pm2p5 : kg/m³
}

class weak_pde <<nn.Module>> {
  +cfl : float = 0.8
  +grid : EarthGrid
  +forward(C, east, north, K, S, lam, dt) : Tensor
  -_matrices() : dict
  -_apply(matrices, C) : Tuple[Tensor]
}

class EarthGrid <<nn.Module>> {
  +nlat : int = 241
  +nlon : int = 480
  +triangles() : Tuple[Tensor]
}

DataSet ..> Variables : Loads and returns
weak_pde ..> Variables : Consumes as inputs
weak_pde *-- EarthGrid : Composes

@enduml
```

**Description of diagram:** This diagram details the software design, focusing on the core classes. DataSet serves as the data access layer returning Variables (NetCDF features). The weak_pde class represents the solver, which composes the EarthGrid class (managing the 241x480 spherical grid) and consumes the variables to compute the forward step.

**Why pick this type of diagram:** A Class Diagram effectively captures the object-oriented structure of the code, detailing attributes, methods, and relationships (composition and dependencies). It explicitly answers "how the data is managed" by showing the interface between the data reader and the mathematical solver.

```PlantUML
@startuml
title Activity Diagram: Data Flow to Prediction

start
:User specifies Year and Month;
:Initialize DataSet(Year, Month);

if (NetCDF files exist?) then (Yes)
  fork
    :Load ERA5 features;
  fork again
    :Load EAC4 target (PM2.5);
  end fork

  :Merge on (time, lat, lon);
  :Convert units & map to Float64 Tensors;
  :Set Initial State C0;

  repeat :For each 3-hour timestep;
    :Build Element Matrices (Advection & Diffusion);
    :Calculate safe sub-steps (CFL condition);
    :Explicit Euler integration (C = C + dt*R);
    :Project pole rows to mean;
  repeat while (More time steps available?) is (Yes) not (No)

  :Output Final PM2.5 Prediction;
  stop
else (No)
  :Raise FileNotFoundError;
  stop
endif

@enduml
```

**Description of diagram:** This diagram maps the step-by-step execution flow from user input to final prediction. It highlights the parallel loading of the two datasets, data preprocessing (merging and unit conversion), and the iterative time-stepping loop where mathematical integration and pole projection occur.

**Why pick this type of diagram:** An Activity Diagram is perfect for representing data flows and user workflows over time. Unlike structural diagrams, it captures procedural logic, decision points (e.g., file checks), parallel operations, and loops, making the complex numerical integration process easy to follow for both users and developers.

### **4. Test Cases**

Will grade that test cases have pre- and post-conditions defined, expected results, and inputs/steps clearly defined. References: GFG Test Case Creation \| GFG Unit vs Functional Tests

#### **4. 1 Unit Test Cases:**

**Table 1. Unit test cases (graded)**

| Field               | UT-1: Month range                                                                             | UT-2: Unit conversion                                                   | UT-3: Lumped mass                                                    |
| ------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------------------------------- |
| **Unit under test** | iter_months() in utilize.py                                                                   | pm2p5_ug() and ssrd_wm2() in utilize.py                                 | Model.mass (built by assemble.\_build_mass()) in model.py            |
| **Pre-conditions**  | Python with torch, numpy and xarray; utilize.py imports without error                         | Same as UT-1                                                            | Same as UT-1; Model built on two synthetic 241 × 480 frames          |
| **Inputs**          | (2022-11 → 2023-02); (2022-04 → 2022-04); month 13; start after end                           | PM2.5 \= \[1e-9, 2.5e-8, −1, NaN\] kg/m³; ssrd \= \[10800, 0, −5\] J/m² | Global 0.75° grid, 241 × 480 nodes, R \= 6.371 × 10⁶ m               |
| **Steps**           | 1\. Call iter_months with each range. 2\. Compare the list of (year, month).                  | 1\. Convert both arrays. 2\. Compare with the expected values.          | 1\. Build Model. 2\. Sum mass. 3\. Compare with 4πR².                |
| **Expected result** | \[(2022,11), (2022,12), (2023,1), (2023,2)\]; \[(2022,4)\]; ValueError for the two bad ranges | PM2.5 \= \[1, 25, 0, 0\] μg/m³ (float32); ssrd \= \[1, 0, 0\] W/m²      | Every node mass \> 0; relative error \< 10⁻⁴ (measured ≈ 2.9 × 10⁻⁵) |
| **Post-conditions** | No state changed                                                                              | Inputs unchanged                                                        | No files written                                                     |
| **Status**          | Pass                                                                                          | Pass                                                                    | Pass                                                                 |

_Extra unit tests: UT-4 Diffusivity is positive everywhere and SourceSink is exactly 0 before training (Pass). UT-5 residual_vector of a constant field is \~0 for random wind and K (Pass). UT-6 pm2p5_ug should replace NaN with 0 when the input is already a torch tensor; it keeps NaN today (Fail)._

#### **4.2 Functional Test Cases**

**Table 2\. Functional test cases (graded)**

| Field               | FT-1: Load and merge data                                                                                        | FT-2: Training dataset                                                                                              | FT-4: Checkpoint forecast                                                                                                                                               |
| ------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Feature**         | DataSet in read_datasets.py reads one month of ERA5 and EAC4                                                     | train_datasets in utilize.py builds (input, next-frame target) pairs                                                | main.py saves checkpoint.pt; it is reloaded to forecast April 2022                                                                                                      |
| **Pre-conditions**  | xarray and h5netcdf installed; era5_3h_0p75_202201.nc and pm2p5_202201.nc exist                                  | Same as FT-1                                                                                                        | ERA5/EAC4 files for 2022-04 and No_AI/checkpoint.pt exist                                                                                                               |
| **Inputs / Steps**  | 1\. DataSet(2022, 1). 2\. Load ERA5 and EAC4. 3\. xr.merge. 4\. DataSet(2030, 1).read_ERA5().                    | 1\. train_datasets(2022, 1, 2022, 1). 2\. Read item 10\. 3\. Read item len(data).                                   | 1\. Model(\*test_datasets(2022, 4, 2022, 4)()). 2\. load_state_dict(checkpoint). 3\. C_predict(10800, t) for t \= 0…39. 4\. Compare area-weighted MAE with persistence. |
| **Expected result** | Variables u10, v10, t2m, d2m, blh, tp, ssrd, pm2p5; 241 × 480 grid; 248 times; missing month → FileNotFoundError | 248 frames, 247 pairs; 7 inputs of 241 × 480; target \= frame 11; all finite and ≥ 0 μg/m³; IndexError past the end | Checkpoint loads; all forecasts finite; model MAE \< persistence MAE                                                                                                    |
| **Post-conditions** | Files closed; data unchanged                                                                                     | Data held in memory only                                                                                            | Checkpoint file unchanged                                                                                                                                               |
| **Status**          | Pass                                                                                                             | Pass                                                                                                                | Fail: load_state_dict raises RuntimeError on grid.lon_grid (a torch.meshgrid view that shares memory)                                                                   |

_Extra functional tests: FT-3 one untrained 3-hour step on real January data is finite but reaches −82 μg/m³ (Fail: negative PM2.5). FT-5 with the checkpoint loaded (skipping the two lon_grid buffers), April forecasts reach −1736 μg/m³ (Fail). With the same workaround the model MAE is 2.83 vs 2.92 μg/m³ for persistence over 40 steps, but April was also in the training months._

**Table 3\. Test summary**

| Test             | Type       | Result                                                                 |
| ---------------- | ---------- | ---------------------------------------------------------------------- |
| UT-1 to UT-6     | Unit       | 5 pass, 1 fail (UT-6)                                                  |
| FT-1, FT-2       | Functional | Pass                                                                   |
| FT-3, FT-4, FT-5 | Functional | Fail (FT-3, FT-5: negative PM2.5; FT-4: checkpoint cannot be reloaded) |

#### **5\. Code Check-in**

Code Submission: We sent the zip project file to the teaching assistant.

#### **5.1 Reflection:**

At the beginning of this project, I used XGBoost to predict PM2.5 concentrations. However, I gradually realized that atmospheric systems are highly nonlinear and chaotic, making them difficult to model using only machine learning. This motivated me to explore Physical AI by combining physical equations with neural networks to make predictions more physically meaningful.

Another important part of this project was implementing the diffusion model. I spent a lot of time understanding mathematics and developing my own numerical methods. Later, I discovered that libraries like Dinosaur could already handle many of these physical computations. Although this made me realize that I could have saved time, implementing the methods myself helped me better understand PDEs and numerical modeling. I learned that choosing the right existing tools is just as important as understanding the mathematics behind them.

**5.2 Progress Check:**

We have completed the first version of the pde_weak code and tested the model to obtain initial error results. The basic implementation and initial tests are complete, but error analysis and model optimization are still in progress. We have not yet identified the main sources of error or improved the model's accuracy and stability. Looking back, we could have included clearer error analysis and numerical stability tests in our original spec.
