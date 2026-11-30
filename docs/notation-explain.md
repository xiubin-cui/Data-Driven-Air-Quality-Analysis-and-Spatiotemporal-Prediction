### $\mathbf{e}_\theta$ and $\mathbf{e}_\phi$

The symbols $\mathbf{e}_\theta$ and $\mathbf{e}_\phi$ represent the **local horizontal basis vectors** on a curved spherical surface—such as the Earth in geophysics, oceanography, and atmospheric science.

Instead of using a fixed global grid ($x, y, z$) that points straight through the planet or out into space, these two vectors create a flat, 2D compass right at your feet, tangent to the surface, wherever you stand on the sphere.

#### Breaking Down the Terms

- **Tangent vectors:** Imagine resting a flat sheet of paper on a globe so it touches at a single point (say, San Diego). Any arrow drawn flat on that paper is tangent to the sphere. Because wind, ocean currents, and ships move _along_ the surface rather than burrowing underground or flying into space, horizontal motion is described entirely within this local tangent plane.
- **Unit vectors:** Both $\mathbf{e}_\theta$ and $\mathbf{e}_\phi$ have a length (magnitude) of exactly $1$. They carry pure directional information without adding scale, so multiplying a speed $u$ by $\mathbf{e}_\theta$ simply means "moving at speed $u$ due east."
- **Orthogonal (perpendicular):** East and north meet at a $90^\circ$ angle everywhere on the globe (except at the North and South Poles, where these directions become undefined). Together with the vertical upward vector $\mathbf{e}_r$, they form a complete 3D right-handed coordinate system: $(\mathbf{e}_\theta, \mathbf{e}_\phi, \mathbf{e}_r)$ corresponds directly to _(East, North, Up)_.

---

### $dA = R^2 \cos\phi \, d\theta \, d\phi$

The expression **$dA = R^2 \cos\phi \, d\theta \, d\phi$** represents the area of an infinitesimally small, nearly rectangular patch on the surface of a sphere of radius $R$ (such as the Earth).

Because a sphere curves, a $1^\circ \times 1^\circ$ grid square at the equator has a much larger physical area than a $1^\circ \times 1^\circ$ grid square near the North Pole. This formula calculates the true physical area of that grid patch at any latitude $\phi$.

#### How the Formula is Built

When you slice a sphere along two closely spaced lines of longitude ($d\theta$ apart) and two closely spaced lines of latitude ($d\phi$ apart), the tiny patch between them acts like a flat rectangle with area $\text{Base} \times \text{Height}$:

1. **North–South Height ($R \, d\phi$):** Lines of longitude (meridians) are all great circles with the full radius $R$ of the sphere. Moving north by a tiny latitude angle $d\phi$ (in radians) covers an arc length of:

$\text{Height} = R \, d\phi$

_Notice this does not depend on where you are—1 degree of latitude is always the same distance (~111 km on Earth) from the equator to the poles._

2. **East–West Base ($R \cos\phi \, d\theta$):** Lines of latitude (parallels) shrink as you move away from the equator toward the poles. At latitude $\phi$, the horizontal circle of latitude has a smaller effective radius of $r_{\text{circle}} = R \cos\phi$. Moving east by a tiny longitude angle $d\theta$ covers an arc length of:

$\text{Base} = (R \cos\phi) \, d\theta$

3. **Multiplying Them Together:** $dA = \text{Base} \times \text{Height}  = (R \cos\phi \, d\theta)(R \, d\phi) = R^2 \cos\phi \, d\theta \, d\phi$

---

### $\Omega$ and $\Omega_h$

The symbols **$\Omega$** and **$\Omega_h$** represent the transition from an **exact, continuous mathematical surface** (like a smooth sphere) to a **computer-friendly approximation** built out of flat triangles (a mesh). This is the foundational setup for solving equations on spheres in numerical weather prediction, climate modeling, and computational fluid dynamics (specifically the Finite Element or Finite Volume methods).

#### 1. $\Omega$: The Continuous Spherical Domain

- **What it is:** The true, smooth, unbroken 2D surface of the sphere (for example, $S^2$ of radius $R$).
- **Mathematical meaning:** Every single point on the sphere exists in $\Omega$ with infinite resolution. Smooth quantities like temperature $T(\theta, \phi)$, pressure, or wind velocity $\mathbf{u}(\theta, \phi)$ vary continuously across $\Omega$, and calculus operations (derivatives and surface integrals over $dA$) are exact.
- **The problem:** Computers cannot store infinitely many points or solve continuous differential equations directly over an entire smooth globe.

#### 2. $\Omega_h$: The Discretized Triangular Mesh

- **What it is:** An approximation of the sphere made by tiling its surface with a finite number of flat (or slightly curved) **triangles**, much like a geodesic dome or a soccer ball.
- **Why the subscript $h$?** In numerical analysis, **$h$** stands for the **mesh size** (typically the maximum edge length or diameter of the triangles in the grid):
- **Large $h$:** A coarse mesh with big triangles (fast to compute, low detail).
- **Small $h$:** A fine mesh with tiny triangles (high detail, closer to the true sphere).
- **Limit as $h \to 0$:** As the triangles shrink infinitely small, the faceted mesh $\Omega_h$ converges back to the smooth continuous sphere $\Omega$.

#### Side-by-Side Comparison

| Feature                 | Continuous Domain ($\Omega$)                    | Discretized Triangular Mesh ($\Omega_h$)                                                                                                                         |
| ----------------------- | ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Geometry**            | Perfectly smooth curved sphere                  | Polyhedral surface of joined triangles ($T_i$)                                                                                                                   |
| **Points / Resolution** | Infinite (every point on the sphere)            | Finite set of **vertices** (nodes), **edges**, and **faces**                                                                                                     |
| **Surface Area ($dA$)** | Exact continuous integral $\int_\Omega f \, dA$ | Sum of integrals over individual triangles $\sum_{T \in \Omega_h} \int_T f_h \, dA_h$                                                                            |
| **Why Triangular?**     | N/A                                             | Unlike latitude-longitude grids, triangular (icosahedral) meshes avoid the **"pole problem"** where grid cells pinch to zero width at the North and South Poles. |

---

### Scalar outputs of the Source/Sink and Diffusivity Multilayer Perceptrons (MLPs)

In physics-informed machine learning (PINNs) or neural PDE solvers on spherical domains ($\Omega$ / $\Omega_h$), a **Source/Sink MLP** and a **Diffusivity MLP** are neural networks trained to learn unknown physical parameters or forcing terms directly from data and governing equations (such as the advection-diffusion equation).

Rather than predicting a full vector field (like wind velocity $\mathbf{u}$), both networks output a **single scalar value** at each point in space and time $(\theta, \phi, t)$.

#### 1. Scalar Output of the Source/Sink MLP ($f$ or $S$)

- **Physical Meaning:** Represents the local rate at which a quantity (heat, moisture, pollutant concentration, or mass) is being **created (source)** or **destroyed/removed (sink)** at a given location on the sphere.
- **Mathematical Form:** $S_\theta(\mathbf{x}, t) \in \mathbb{R}$ _(where $\mathbf{x} = (\theta, \phi)$ is the position on the sphere and $t$ is time)._
- **Sign Convention:**
  - **$S > 0$ (Source):** Net injection or generation (e.g., evaporation adding moisture to the atmosphere, solar heating, or an emissions smokestack).
  - **$S < 0$ (Sink):** Net removal or decay (e.g., precipitation removing moisture, radiative cooling, or chemical absorption).
  - **$S = 0$:** Pure conservation—the quantity is only moved around by wind/currents, neither created nor destroyed.
- **Output Activation:** Typically **linear** (unconstrained), because sources and sinks can be either positive or negative.

#### 2. Scalar Output of the Diffusivity MLP ($D$ or $\kappa$)

- **Physical Meaning:** Represents the **diffusivity coefficient**—how rapidly a substance or heat spreads out from areas of high concentration to areas of low concentration due to molecular diffusion or sub-grid turbulent mixing.
- **Mathematical Form:** $D_\theta(\mathbf{x}, t) \in \mathbb{R}_{>0}$
- **Physical Constraints:**
  - **$D > 0$ (Strictly Positive):** In physical systems, diffusion always smooths gradients out (heat flows from hot to cold). A negative diffusivity ($D < 0$) would cause concentrations to spontaneously spike into infinity, making the PDE mathematically ill-posed and numerically unstable.
  - **Spatially Varying:** Using an MLP allows $D$ to vary across the globe rather than assuming a single constant number everywhere.
- **Output Activation:** Almost always passed through a positivity-enforcing function like **Softplus** ($\ln(1 + e^x)$), **Exponential** ($e^x$), or **ReLU + $\epsilon$** to guarantee $D > 0$ throughout training.

---

### **$\Delta\theta$** and **$\Delta\phi$**

The symbols **$\Delta\theta$** and **$\Delta\phi$** represent the **finite angular spacing** between adjacent points on a regular latitude–longitude grid, set here to **$0.75^\circ$** in both directions.

Unlike the infinitesimally small calculus differentials ($d\theta, d\phi$) used to derive continuous equations, capital delta ($\Delta$) denotes a concrete, fixed step size used in real-world datasets (such as the ECMWF ERA5 atmospheric reanalysis dataset, which famously uses a $0.75^\circ$ or $0.25^\circ$ grid).

#### 1. Grid Dimensions on the Globe

Because a full circle around the Earth is $360^\circ$ in longitude and pole-to-pole spans $180^\circ$ in latitude, a uniform $0.75^\circ \times 0.75^\circ$ grid divides the entire Earth into:

- **Longitude ($\theta$):** $\frac{360^\circ}{0.75^\circ} = \mathbf{480\text{ grid points}}$ around each parallel.
- **Latitude ($\phi$):** $\frac{180^\circ}{0.75^\circ} + 1 = \mathbf{241\text{ grid points}}$ from the South Pole ($-90^\circ$) to the North Pole ($+90^\circ$).
- **Total Global Grid Cells:** $480 \times 241 = \mathbf{115,680\text{ points}}$ per vertical level and time step.

---

### $q \in \{AB, BC, CA\}$

The notation **$q \in \{AB, BC, CA\}$** defines the **3-point edge-midpoint quadrature rule** used to numerically approximate integrals over each triangle $T$ in your discretized mesh $\Omega_h$.

When solving PDEs on a triangular mesh (such as in the Finite Element Method), computers cannot evaluate continuous surface integrals $\int_T f \, dA$ analytically for complicated neural network outputs like your Source/Sink or Diffusivity MLPs. Instead, **numerical quadrature** approximates the integral by sampling the function at a few strategic points ($q$) and taking a weighted average.

#### 1. Geometry of the Quadrature Points ($AB, BC, CA$)

Consider a single triangle $T$ in your mesh $\Omega_h$ with three vertices labeled **$A$**, **$B$**, and **$C$**: $\mathbf{x}_{AB} = \frac{1}{2}(\mathbf{x}_A + \mathbf{x}_B)$ / $\mathbf{x}_{BC} = \frac{1}{2}(\mathbf{x}_B + \mathbf{x}_C)$ / $\mathbf{x}_{CA} = \frac{1}{2}(\mathbf{x}_C + \mathbf{x}_A)$.

The set $\{AB, BC, CA\}$ simply indexes these three edge midpoints as the evaluation locations $q$ for that triangle.

#### 2. The Quadrature Formula

For a triangle $T$ with surface area $\vert{}T\vert{}$, the 3-point edge-midpoint quadrature rule assigns an **equal weight of $\frac{1}{3}$** to each midpoint:

$\int_T f(\mathbf{x}) \, dA \approx \vert{}T\vert{} \sum_{q \in \{AB, BC, CA\}} \frac{1}{3} \, f(\mathbf{x}_q) = \frac{\vert{}T\vert{}}{3} \Big( f(\mathbf{x}_{AB}) + f(\mathbf{x}_{BC}) + f(\mathbf{x}_{CA}) \Big)$

- **Why $\frac{1}{3}$?** The weights must sum to $1$ so that integrating a constant function $f(\mathbf{x}) = 1$ yields the exact area of the triangle ($\vert{}T\vert{}$). By symmetry, all three edge midpoints share equal importance.
- **Accuracy (Degree of Precision = 2):** Despite only evaluating 3 points, this rule is **exact for all linear AND quadratic polynomials** over the triangle—making it substantially more accurate than evaluating at the vertices or at a single center point (centroid), while remaining computationally fast.

---

### Directional Stiffness Weights $\alpha_T$ and $\beta_T$

In a piecewise-linear Finite Element Method (FEM) on a spherical domain discretized by a triangular mesh $\mathcal{T}_h$, the symbols $\alpha_T$ and $\beta_T$ denote the **integrated directional stiffness weights** associated with an element $T \in \mathcal{T}_h$. They encapsulate both the Riemannian metric distortion of spherical coordinates and any directional (orthotropic) diffusivity within $T$.

#### 1. Variational Formulation and Coordinate Mapping

Consider the weak form of the horizontal diffusion operator $-\nabla_h \cdot (\mathbf{D}\nabla_h c)$ on a sphere of radius $R$, parameterized by longitude $\theta \in [0, 2\pi)$ and latitude $\phi \in (-\frac{\pi}{2}, \frac{\pi}{2})$. In the local orthonormal tangent basis $\{\mathbf{e}_\theta, \mathbf{e}_\phi\}$, the surface gradient and area element are:
$$\nabla_h c = \frac{1}{R\cos\phi}\frac{\partial c}{\partial \theta}\,\mathbf{e}_\theta + \frac{1}{R}\frac{\partial c}{\partial \phi}\,\mathbf{e}_\phi, \qquad dA = R^2 \cos\phi \, d\theta \, d\phi$$

Assuming the diffusivity tensor $\mathbf{D}$ is diagonal in the local tangent frame, $\mathbf{D}(\theta, \phi) = \operatorname{diag}(D_\theta, D_\phi)$ with $D_\theta, D_\phi > 0$, the local bilinear form over element $T$ for $P_1$ Lagrange basis functions $\{\psi_i\}_{i=1}^3$ is:

$$K_{ij}^{(T)} = \int_T \big(\mathbf{D}\nabla_h \psi_i\big) \cdot \nabla_h \psi_j \, dA$$

Substituting the coordinate expressions for $\nabla_h$ and $dA$ cancels the factor $R^2$, transforming the physical surface integral into a parametric integral over the element's $(\theta, \phi)$-footprint, denoted $\widehat{T}$:

$$K_{ij}^{(T)} = \iint_{\widehat{T}} \left( \frac{D_\theta(\theta,\phi)}{\cos\phi} \frac{\partial \psi_i}{\partial \theta}\frac{\partial \psi_j}{\partial \theta} + D_\phi(\theta,\phi)\cos\phi \frac{\partial \psi_i}{\partial \phi}\frac{\partial \psi_j}{\partial \phi} \right) d\theta \, d\phi$$

#### 2. Definition of $\alpha_T$ and $\beta_T$

Because $\psi_i$ is affine in $(\theta, \phi)$ on $\widehat{T}$, its parametric partial derivatives $\partial_\theta \psi_i$ and $\partial_\phi \psi_i$ are constant across the element and factor out of the integral. This yields the exact decomposition:

$$K_{ij}^{(T)} = \alpha_T \frac{\partial \psi_i}{\partial \theta}\frac{\partial \psi_j}{\partial \theta} + \beta_T \frac{\partial \psi_i}{\partial \phi}\frac{\partial \psi_j}{\partial \phi}$$

where the scalar element weights $\alpha_T, \beta_T > 0$ are defined by:

$$\alpha_T := \iint_{\widehat{T}} \frac{D_\theta(\theta,\phi)}{\cos\phi} \, d\theta \, d\phi, \qquad \beta_T := \iint_{\widehat{T}} D_\phi(\theta,\phi)\cos\phi \, d\theta \, d\phi$$

- **Geometric Anisotropy:** As $\vert{}\phi\vert{} \to \frac{\pi}{2}$ (approaching the poles), $\cos\phi \to 0$. Consequently, $\alpha_T$ grows via the metric factor $(\cos\phi)^{-1}$, whereas $\beta_T$ diminishes via $\cos\phi$. _(Note: Elements touching the poles require specialized treatment or non-singular local charts to avoid the coordinate singularity at $\cos\phi = 0$.)_
- **Physical Anisotropy:** In geophysical fluid dynamics, mixing along zonal jets frequently differs from meridional mixing ($D_\theta \neq D_\phi$). When parameterized by a neural network or spatially varying field, $D_\theta$ and $D_\phi$ are absorbed directly into $\alpha_T$ and $\beta_T$, respectively.

#### 3. Numerical Quadrature and Assembly

In practice, $\alpha_T$ and $\beta_T$ are approximated using a 3-point edge-midpoint quadrature rule (exact for quadratic polynomials on $\widehat{T}$) with nodes $\{\mathbf{x}_q\}_{q=1}^3$ and parametric triangle area $\vert{}\widehat{T}\vert{} = \iint_{\widehat{T}} d\theta\,d\phi$:

$$\alpha_T \approx \frac{\vert{}\widehat{T}\vert{}}{3} \sum_{q=1}^3 \frac{D_\theta(\mathbf{x}_q)}{\cos\phi_q}, \qquad \beta_T \approx \frac{\vert{}\widehat{T}\vert{}}{3} \sum_{q=1}^3 D_\phi(\mathbf{x}_q)\cos\phi_q$$

| Weight     | Coordinate Axis                | Defining Integral                                                            | Physical & Geometric Role                                                                                                        |
| ---------- | ------------------------------ | ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| $\alpha_T$ | Zonal ($\mathbf{e}_\theta$)    | $\displaystyle\iint_{\widehat{T}} \frac{D_\theta}{\cos\phi}\,d\theta\,d\phi$ | Scales $\partial_\theta \psi_i \partial_\theta \psi_j$; captures zonal diffusivity and polar meridian convergence ($\sec\phi$).  |
| $\beta_T$  | Meridional ($\mathbf{e}_\phi$) | $\displaystyle\iint_{\widehat{T}} D_\phi\cos\phi\,d\theta\,d\phi$            | Scales $\partial_\phi \psi_i \partial_\phi \psi_j$; captures meridional diffusivity and spherical area contraction ($\cos\phi$). |

---

### The weak form of the horizontal diffusion operator $-\nabla_h \cdot (\mathbf{D}\nabla_h c)$

The weak form of the horizontal diffusion operator on a sphere is derived by multiplying the strong operator $-\nabla_h \cdot (\mathbf{D}\nabla_h c)$ by a smooth test function $v$, integrating over the surface area of the sphere, and applying the divergence theorem.

On a sphere $S^2$ of radius $R$ with no boundary, the weak form is the bilinear form: $$a(c, v) = \int_{S^2} (\mathbf{D}\nabla_h c) \cdot \nabla_h v \, dA$$

In spherical coordinates with longitude $\theta \in [0, 2\pi)$ and latitude $\phi \in (-\frac{\pi}{2}, \frac{\pi}{2})$, this becomes: $$a(c, v) = \int_{-\pi/2}^{\pi/2} \int_0^{2\pi} (\mathbf{D}\nabla_h c) \cdot \nabla_h v \, R^2 \cos\phi \, d\theta \, d\phi$$

#### Step-by-Step Derivation

1. **Surface Area Element ($dA$):** On a sphere of radius $R$, arc lengths along longitude and latitude are $ds_\theta = R\cos\phi \, d\theta$ and $ds_\phi = R \, d\phi$. Multiplying these gives the area element: $$dA = R^2 \cos\phi \, d\theta \, d\phi$$
2. **Horizontal Gradient ($\nabla_h$):** In the local orthonormal basis $\{\hat{\mathbf{e}}_\theta, \hat{\mathbf{e}}_\phi\}$ (pointing east and north), the horizontal gradient of a scalar field $c(\theta, \phi)$ is: $$\nabla_h c = \begin{pmatrix} \frac{1}{R\cos\phi} \frac{\partial c}{\partial \theta} \\ \frac{1}{R} \frac{\partial c}{\partial \phi} \end{pmatrix}$$
3. **Integration by Parts on a Closed Surface:** Multiply the strong operator by a test function $v \in H^1(S^2)$ and integrate over the sphere: $$\int_{S^2} -\nabla_h \cdot (\mathbf{D}\nabla_h c) \, v \, dA = \int_{S^2} (\mathbf{D}\nabla_h c) \cdot \nabla_h v \, dA - \int_{S^2} \nabla_h \cdot (v \mathbf{D}\nabla_h c) \, dA$$
   By the surface divergence theorem, the second integral vanishes because the sphere is a closed manifold with no boundary ($\partial S^2 = \emptyset$).

4. **Coordinate Expansion:** Representing the diffusion tensor $\mathbf{D}$ in the local $\{\hat{\mathbf{e}}_\theta, \hat{\mathbf{e}}_\phi\}$ basis as a $2 \times 2$ matrix: $\mathbf{D}(\theta, \phi) = \begin{pmatrix} D_{\theta\theta} & D_{\theta\phi} \\ D_{\phi\theta} & D_{\phi\phi} \end{pmatrix}$

Substituting $\nabla_h c$, $\nabla_h v$, and $dA$ yields the explicit coordinate weak form: $$a(c, v) = \int_{-\pi/2}^{\pi/2} \int_0^{2\pi} \begin{pmatrix} \frac{1}{R\cos\phi}\frac{\partial v}{\partial \theta} & \frac{1}{R}\frac{\partial v}{\partial \phi} \end{pmatrix} \begin{pmatrix} D_{\theta\theta} & D_{\theta\phi} \\ D_{\phi\theta} & D_{\phi\phi} \end{pmatrix} \begin{pmatrix} \frac{1}{R\cos\phi}\frac{\partial c}{\partial \theta} \\ \frac{1}{R}\frac{\partial c}{\partial \phi} \end{pmatrix} R^2 \cos\phi \, d\theta \, d\phi$$

Simplifying the $R^2$ factors gives: $$a(c, v) = \int_{-\pi/2}^{\pi/2} \int_0^{2\pi} \left[ \frac{D_{\theta\theta}}{\cos\phi} \frac{\partial c}{\partial \theta}\frac{\partial v}{\partial \theta} + D_{\theta\phi}\frac{\partial c}{\partial \phi}\frac{\partial v}{\partial \theta} + D_{\phi\theta}\frac{\partial c}{\partial \theta}\frac{\partial v}{\partial \phi} + D_{\phi\phi}\cos\phi \frac{\partial c}{\partial \phi}\frac{\partial v}{\partial \phi} \right] d\theta \, d\phi$$

_(Note: In finite element methods, evaluating directly on 3D Cartesian element coordinates on a triangulated mesh is often preferred over longitude-latitude coordinates to avoid the $\frac{1}{\cos\phi}$ singularity at the poles $\phi = \pm \frac{\pi}{2}$.)_

---

Example 2: Latitude-Dependent Anisotropic Diffusion (Atmospheric/Ocean Modeling)

In global climate models, zonal (east–west) mixing is often much stronger than meridional (north–south) mixing, and diffusivity varies with latitude. Let $\mathbf{D}(\phi) = \text{diag}(K_\theta(\phi), K_\phi(\phi))$.

**Weak form:**

$$a(c, v) = \int_{-\pi/2}^{\pi/2} \int_0^{2\pi} \left( \frac{K_\theta(\phi)}{\cos\phi}\frac{\partial c}{\partial \theta}\frac{\partial v}{\partial \theta} + K_\phi(\phi)\cos\phi \frac{\partial c}{\partial \phi}\frac{\partial v}{\partial \phi} \right) d\theta \, d\phi$$

---

### advection–diffusion–reaction equation:

To obtain the **weak form** of the full $\text{PM}_{2.5}$ advection–diffusion–reaction equation on $\mathbb{S}^2_R$, multiply every term by a smooth test function $\psi(\theta, \phi) \in H^1(\mathbb{S}^2_R)$ and integrate over the entire surface of the sphere using $dA = R^2 \cos\phi \, d\theta \, d\phi$.

### 1. Integral Form of the Full Equation

$$\int_{\mathbb{S}^2_R} \frac{\partial C}{\partial t} \psi \, dA + \int_{\mathbb{S}^2_R} (\mathbf{u} \cdot \nabla_S C) \psi \, dA = \int_{\mathbb{S}^2_R} \nabla_S \cdot (K \nabla_S C) \psi \, dA + \int_{\mathbb{S}^2_R} S \psi \, dA$$

Because $\mathbb{S}^2_R$ is a closed surface with no boundary ($\partial \mathbb{S}^2_R = \emptyset$), applying the surface divergence theorem to the diffusion term gives:

$$\int_{\mathbb{S}^2_R} \nabla_S \cdot (K \nabla_S C) \psi \, dA = -\int_{\mathbb{S}^2_R} K \nabla_S C \cdot \nabla_S \psi \, dA$$

Rearranging all terms containing the unknown concentration $C$ to the left-hand side and the known source/sink term $S$ to the right-hand side yields the **coordinate-free weak form**:

$$\int_{\mathbb{S}^2_R} \frac{\partial C}{\partial t} \psi \, dA + \int_{\mathbb{S}^2_R} (\mathbf{u} \cdot \nabla_S C) \psi \, dA + \int_{\mathbb{S}^2_R} K (\nabla_S C \cdot \nabla_S \psi) \, dA = \int_{\mathbb{S}^2_R} S \psi \, dA$$

---

### 2. Explicit Spherical Coordinate Expansion

Using your definitions for $\nabla_S$, $\mathbf{u} = u\mathbf{e}_\theta + v\mathbf{e}_\phi$, and $dA = R^2 \cos\phi \, d\theta \, d\phi$, each integral expands explicitly in $(\theta, \phi)$:

1. **Time Derivative (Mass Term):**

$$\int_{-\pi/2}^{\pi/2} \int_0^{2\pi} \frac{\partial C}{\partial t} \psi \, R^2 \cos\phi \, d\theta \, d\phi$$

2. **Advection Term:**
   Since $\mathbf{u} \cdot \nabla_S C = \frac{u}{R\cos\phi}\frac{\partial C}{\partial \theta} + \frac{v}{R}\frac{\partial C}{\partial \phi}$, multiplying by $\psi \, R^2 \cos\phi$ cancels one factor of $R$ and the $\cos\phi$ in the zonal term:

$$\int_{-\pi/2}^{\pi/2} \int_0^{2\pi} R \left( u \frac{\partial C}{\partial \theta} + v \cos\phi \frac{\partial C}{\partial \phi} \right) \psi \, d\theta \, d\phi$$

3. **Diffusion Term:**
   Since $K$ is a scalar diffusivity here ($\mathbf{D} = K\mathbf{I}$), the $R^2$ factors cancel completely:

$$\int_{-\pi/2}^{\pi/2} \int_0^{2\pi} K \left( \frac{1}{\cos\phi} \frac{\partial C}{\partial \theta}\frac{\partial \psi}{\partial \theta} + \cos\phi \frac{\partial C}{\partial \phi}\frac{\partial \psi}{\partial \phi} \right) d\theta \, d\phi$$

4. **Source/Sink Term:**

$$\int_{-\pi/2}^{\pi/2} \int_0^{2\pi} S \psi \, R^2 \cos\phi \, d\theta \, d\phi$$

_(Note: Because the global integral of the strong diffusion operator $\int_{\mathbb{S}^2*R} \nabla_S \cdot (K \nabla_S C) \, dA = 0$ when testing with $\psi \equiv 1$, this weak formulation naturally guarantees global mass conservation of $\text{PM}*{2.5}$ in the absence of net sources/sinks $S$ and divergent wind fields.)\_
