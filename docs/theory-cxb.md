# Physics-Informed Machine Learning for Global PM$_{2.5}$ Evolution

Atmospheric aerosols are fine solid or liquid particles suspended in the atmosphere, and $\text{PM}_{2.5}$ denotes particulate matter with an aerodynamic diameter of $2.5\,\mu\text{m}$ or less. Its global concentration and spatial distribution are controlled by natural and anthropogenic emissions, atmospheric transport, chemical transformations, and wet or dry deposition. This document presents the unified mathematical formulation of the hybrid physics-informed machine learning model. The model couples a spherical finite-element discretization of the atmospheric advection–diffusion–reaction equation with pointwise neural parameterizations of sub-grid diffusivity and net source/sink dynamics to simulate the global evolution of surface $\text{PM}_{2.5}$ concentration.

---

## 1. Geometry and Differential Operators on the Sphere

### 1.1 Coordinate Chart and Local Tangent Frame

The Earth's surface is modeled as the two-dimensional spherical manifold of radius $R = 6.371 \times 10^6\text{ m}$,

$$
\Omega := \mathbb{S}^2_R = \left\{ \mathbf{x} \in \mathbb{R}^3 : \|\mathbf{x}\|_2 = R \right\}  \quad \text{(Continuous spherical manifold of radius $R$)}
$$

Points on $\mathbb{S}^2_R$ are parameterized by geographic longitude $\theta \in [0, 2\pi)$ (periodic with $\theta \equiv \theta + 2\pi$) and geographic latitude $\phi \in [-\tfrac{\pi}{2}, \tfrac{\pi}{2}]$ via the embedding (`EarthGrid.__init__` in `model.py`):

$$
\mathbf{x}(\theta, \phi) = R \begin{pmatrix} \cos\phi\cos\theta \\ \cos\phi\sin\theta \\ \sin\phi \end{pmatrix} \quad \text{(3D Cartesian position vector on $\mathbb{S}^2_R$)}
$$

with the North and South Poles at $\mathbf{x}(\theta, \pm\tfrac{\pi}{2}) = (0, 0, \pm R)^\top$.

Away from the poles ($\phi \in (-\tfrac{\pi}{2}, \tfrac{\pi}{2})$), the coordinate map is a smooth diffeomorphism, and normalizing the coordinate tangent vectors $\partial_\theta \mathbf{x}$ and $\partial_\phi \mathbf{x}$ yields the **local orthonormal horizontal basis** spanning the tangent plane $T_{\mathbf{x}}\mathbb{S}^2_R$:

$$
\mathbf{e}_\theta(\theta) = \begin{pmatrix} -\sin\theta \\ \cos\theta \\ 0 \end{pmatrix}, \qquad
\mathbf{e}_\phi(\theta, \phi) = \begin{pmatrix} -\sin\phi\cos\theta \\ -\sin\phi\sin\theta \\ \cos\phi \end{pmatrix} \quad \text{(Local orthonormal basis vectors (east, north))}
$$

Here $\mathbf{e}_\theta$ points due east (zonal) and $\mathbf{e}_\phi$ points due north (meridional). Together with the outward unit radial vector $\mathbf{e}_r = \mathbf{x}/R$, the triple $(\mathbf{e}_\theta, \mathbf{e}_\phi, \mathbf{e}_r)$ forms a right-handed orthonormal frame at every non-polar point on $\mathbb{S}^2_R$ ($\mathbf{e}_\theta \times \mathbf{e}_\phi = \mathbf{e}_r$). Horizontal atmospheric motion lies entirely in $T_{\mathbf{x}}\mathbb{S}^2_R$, so the horizontal wind velocity takes the form

$$
\mathbf{u}(\theta, \phi, t) = u(\theta, \phi, t)\,\mathbf{e}_\theta + v(\theta, \phi, t)\,\mathbf{e}_\phi \quad \text{(Horizontal 10 m wind velocity (ERA5 `u10`, `v10`))}
$$

### 1.2 Induced Metric, Surface Area Element, and Surface Operators

From $\partial_\theta \mathbf{x} = R\cos\phi\,\mathbf{e}_\theta$ and $\partial_\phi \mathbf{x} = R\,\mathbf{e}_\phi$, the induced Riemannian line element on $\mathbb{S}^2_R$ is

$$
ds^2 = (R\cos\phi\, d\theta)^2 + (R\, d\phi)^2.
$$

An infinitesimal coordinate patch $[\theta, \theta + d\theta] \times [\phi, \phi + d\phi]$ therefore has meridional arc length $ds_\phi = R\, d\phi$ (independent of latitude) and zonal arc length $ds_\theta = R\cos\phi\, d\theta$ (which contracts toward the poles as the parallel radius $R\cos\phi \to 0$). Its physical **surface area element** is

$$
dA = \left\|\frac{\partial \mathbf{x}}{\partial \theta} \times \frac{\partial \mathbf{x}}{\partial \phi}\right\|_2 d\theta\, d\phi = R^2 \cos\phi \, d\theta \, d\phi \quad \text{(Infinitesimal spherical surface area element)}
$$

In the local orthonormal frame $\{\mathbf{e}_\theta, \mathbf{e}_\phi\}$, the **surface gradient** of a differentiable scalar field $f(\theta, \phi)$ and the **surface divergence** of a smooth tangent vector field $\mathbf{F} = F_\theta \mathbf{e}_\theta + F_\phi \mathbf{e}_\phi$ are

$$

\nabla_S f = \frac{1}{R\cos\phi}\frac{\partial f}{\partial \theta}\,\mathbf{e}_\theta + \frac{1}{R}\frac{\partial f}{\partial \phi}\,\mathbf{e}_\phi, \quad \text{(Surface gradient)} \qquad
\nabla_S \cdot \mathbf{F} = \frac{1}{R\cos\phi}\left( \frac{\partial F_\theta}{\partial \theta} + \frac{\partial}{\partial \phi}\big(\cos\phi\, F_\phi\big) \right) \quad \text{(Surface divergence operators)}
$$

---

## 2. Governing Equation and Weak Formulation

### 2.1 Strong Form

Let $C(\theta, \phi, t) \ge 0$ denote the surface $\text{PM}_{2.5}$ mass concentration ($\mu\text{g}\,\text{m}^{-3}$). Its spatiotemporal evolution on $\mathbb{S}^2_R \times (0, t_{\max}]$ is governed by the spherical advection–diffusion–reaction equation:

$$
\frac{\partial C}{\partial t} + \mathbf{u} \cdot \nabla_S C = \nabla_S \cdot (K \nabla_S C) + S \quad \text{(advection-diffusion-reaction equation)}
$$

where:

- $C(\theta, \phi, t)$ : ==Surface $\text{PM}_{2.5}$ mass concentration== (EAC4 `pm2p5`)
- $\mathbf{u} = u\mathbf{e}_\theta + v\mathbf{e}_\phi$ ($\text{m}\,\text{s}^{-1}$) is the prescribed ==horizontal 10 m wind velocity== from ERA5 (`u10`, `v10`),
- $K(\theta, \phi, t) > 0$ ($\text{m}^2\,\text{s}^{-1}$) is the scalar isotropic ==horizontal eddy diffusivity==,
- $S(\theta, \phi, t) \in \mathbb{R}$ ($\mu\text{g}\,\text{m}^{-3}\,\text{s}^{-1}$) is the ==net local source/sink rate== ($S > 0$: emission or secondary formation; $S < 0$: dry/wet deposition or chemical loss; $S = 0$: pure transport).

Physically, the three spatial and reactive processes play distinct roles: 

1. **advection** $\mathbf{u} \cdot \nabla_S C$ governs directional transport by the resolved horizontal wind
2. **diffusion** $\nabla_S \cdot (K \nabla_S C)$ models sub-grid turbulent redistribution with space–time-varying mixing strength $K$; 
3. **source/sink term** $S$ aggregates local production and removal. In the structured production–removal formulation (Section 3.2), $S$ is explicitly decomposed into a non-negative production rate and a first-order linear removal sink:

$$
S(\theta, \phi, t) = L(\theta, \phi, t) - \lambda(\theta, \phi, t)\, C(\theta, \phi, t),
$$

where $L(\theta, \phi, t) > 0$ ($\mu\text{g}\,\text{m}^{-3}\,\text{s}^{-1}$) represents local emission and secondary aerosol production and $\lambda(\theta, \phi, t) > 0$ ($\text{s}^{-1}$) is the first-order removal rate coefficient (dry/wet deposition and linear chemical loss).

Substituting the surface differential operators from Section 1.2 into the strong-form advection and diffusion terms yields their explicit spherical-coordinate expansions:

$$
\mathbf{u} \cdot \nabla_S C = \frac{u}{R\cos\phi}\frac{\partial C}{\partial \theta} + \frac{v}{R}\frac{\partial C}{\partial \phi},
\qquad
\nabla_S \cdot (K \nabla_S C)
= \frac{1}{R^2\cos^2\phi}\frac{\partial}{\partial \theta}\!\left(K\frac{\partial C}{\partial \theta}\right)
+ \frac{1}{R^2\cos\phi}\frac{\partial}{\partial \phi}\!\left(K\cos\phi\,\frac{\partial C}{\partial \phi}\right).
$$

Because this strong form requires second-order spatial differentiability of $C$ and exhibits a $\sec^2\phi$ polar factor in the zonal diffusion term, we pass to a weak formulation prior to discretization.

### 2.2 Coordinate-Free Weak Formulation

Let $V := H^1(\mathbb{S}^2_R)$ be the first-order Sobolev space of square-integrable functions on $\mathbb{S}^2_R$ with square-integrable weak surface gradients. Multiplying the strong PDE by a test function $\psi \in V$ and integrating over $\Omega = \mathbb{S}^2_R$ gives

$$
\int_{\mathbb{S}^2_R} \frac{\partial C}{\partial t}\psi\, dA
+ \int_{\mathbb{S}^2_R} (\mathbf{u} \cdot \nabla_S C)\psi\, dA
= \int_{\mathbb{S}^2_R} \nabla_S \cdot (K \nabla_S C)\,\psi\, dA
+ \int_{\mathbb{S}^2_R} S\psi\, dA.
$$

By the product rule $\nabla_S \cdot (\psi K \nabla_S C) = \psi\,\nabla_S \cdot (K \nabla_S C) + K (\nabla_S C \cdot \nabla_S \psi)$ and the **surface divergence theorem** on the **closed manifold** $\mathbb{S}^2_R$ ($\partial \mathbb{S}^2_R = \emptyset$), the boundary-flux integral vanishes identically:

$$
\int_{\mathbb{S}^2_R} \nabla_S \cdot (K \nabla_S C)\,\psi\, dA
= \underbrace{\int_{\mathbb{S}^2_R} \nabla_S \cdot (\psi K \nabla_S C)\, dA}_{=\,0}
- \int_{\mathbb{S}^2_R} K (\nabla_S C \cdot \nabla_S \psi)\, dA.
$$

Moving all terms acting on $C$ to the left-hand side yields the **coordinate-free weak problem**: find $C(\cdot, t) \in V$ such that for all $\psi \in V$,

$$
\int_{\mathbb{S}^2_R} \frac{\partial C}{\partial t}\psi\, dA
+ \int_{\mathbb{S}^2_R} (\mathbf{u} \cdot \nabla_S C)\psi\, dA
+ \int_{\mathbb{S}^2_R} K (\nabla_S C \cdot \nabla_S \psi)\, dA
= \int_{\mathbb{S}^2_R} S\psi\, dA.
$$

Transferring one spatial derivative from $C$ onto $\psi$ reduces the regularity requirement from classical $C^2$ solutions to weak $H^1(\mathbb{S}^2_R)$ solutions, permitting continuous piecewise-linear ($P_1$) finite-element approximations. By contrast with a bounded Euclidean domain $\Omega \subset \mathbb{R}^2$—where integration by parts produces a boundary flux $\int_{\partial\Omega} \psi K \nabla C \cdot \mathbf{n}\, ds$ that vanishes only under a homogeneous Neumann (zero diffusive flux) boundary condition $K\nabla C \cdot \mathbf{n} = 0$ on $\partial\Omega$—the closed manifold $\mathbb{S}^2_R$ ($\partial \mathbb{S}^2_R = \emptyset$, with periodic longitude) satisfies zero boundary flux automatically.

**Global Mass Balance.** Testing with the constant function $\psi \equiv 1 \in V$ gives $\nabla_S \psi \equiv \mathbf{0}$, so the diffusion integral vanishes identically. Rewriting $\mathbf{u} \cdot \nabla_S C = \nabla_S \cdot (C\mathbf{u}) - C(\nabla_S \cdot \mathbf{u})$ and applying the surface divergence theorem(on the closed manifold $\mathbb{S}^2_R$ ($\partial \mathbb{S}^2_R = \emptyset$), the boundary-flux integral vanishes identically) once more yields

$$
\frac{d}{dt}\int_{\mathbb{S}^2_R} C\, dA = \int_{\mathbb{S}^2_R} S\, dA + \int_{\mathbb{S}^2_R} C (\nabla_S \cdot \mathbf{u})\, dA.
$$

Hence diffusion never creates or destroys global $\text{PM}_{2.5}$ mass, and total global mass is exactly conserved whenever $S \equiv 0$ and the horizontal wind field is divergence-free ($\nabla_S \cdot \mathbf{u} = 0$). Under the structured decomposition $S = L - \lambda C$, the source integral separates cleanly into global production minus first-order global removal, $\int_{\mathbb{S}^2_R} (L - \lambda C)\, dA$.

### 2.3 Explicit Spherical Coordinate Expansion

Substituting $\nabla_S$, $\mathbf{u} = u\mathbf{e}_\theta + v\mathbf{e}_\phi$, and $dA = R^2\cos\phi\, d\theta\, d\phi$ into each term of the weak form gives:

1. **Mass (Time-Derivative) Term:**
   $$
   \int_{\mathbb{S}^2_R} \frac{\partial C}{\partial t}\psi\, dA = \int_{-\pi/2}^{\pi/2}\int_0^{2\pi} \frac{\partial C}{\partial t}\,\psi\, R^2\cos\phi\, d\theta\, d\phi.
   $$
2. **Advection Term:** Since $\mathbf{u} \cdot \nabla_S C = \frac{u}{R\cos\phi}\frac{\partial C}{\partial \theta} + \frac{v}{R}\frac{\partial C}{\partial \phi}$, multiplying by $R^2\cos\phi$ cancels one factor of $R$ and the zonal $\cos\phi$:
   $$
   \int_{\mathbb{S}^2_R} (\mathbf{u} \cdot \nabla_S C)\psi\, dA = \int_{-\pi/2}^{\pi/2}\int_0^{2\pi} R\left( u\frac{\partial C}{\partial \theta} + v\cos\phi\,\frac{\partial C}{\partial \phi} \right)\psi\, d\theta\, d\phi.
   $$
3. **Diffusion Term:** Expanding $\nabla_S C \cdot \nabla_S \psi$ cancels $R^2$ completely:
   $$
   \int_{\mathbb{S}^2_R} K (\nabla_S C \cdot \nabla_S \psi)\, dA  = \int_{-\pi/2}^{\pi/2}\int_0^{2\pi} K\left( \frac{1}{\cos\phi}\frac{\partial C}{\partial \theta}\frac{\partial \psi}{\partial \theta} + \cos\phi\,\frac{\partial C}{\partial \phi}\frac{\partial \psi}{\partial \phi} \right) d\theta\, d\phi.
   $$
4. **Source/Sink Term:**
   $$
   \int_{\mathbb{S}^2_R} S\psi\, dA  =  \int_{-\pi/2}^{\pi/2}\int_0^{2\pi} S\psi\, R^2\cos\phi\, d\theta\, d\phi.
   $$

### 2.4 Remark on General Anisotropic Diffusivity

More generally, horizontal mixing can be described by a symmetric positive-definite $2 \times 2$ diffusivity tensor $\mathbf{D}(\theta, \phi) = \begin{pmatrix} D_{\theta\theta} & D_{\theta\phi} \\ D_{\phi\theta} & D_{\phi\phi} \end{pmatrix}$ in the $\{\mathbf{e}_\theta, \mathbf{e}_\phi\}$ basis. The weak diffusion bilinear form $a(C, \psi) = \int_{\mathbb{S}^2_R} (\mathbf{D}\nabla_S C)\cdot\nabla_S \psi\, dA$ then expands as

$$
a(C, \psi) = \int_{-\pi/2}^{\pi/2}\int_0^{2\pi}
\left[
  \frac{D_{\theta\theta}}{\cos\phi}\frac{\partial C}{\partial \theta}\frac{\partial \psi}{\partial \theta}
  + D_{\theta\phi}\frac{\partial C}{\partial \phi}\frac{\partial \psi}{\partial \theta}
  + D_{\phi\theta}\frac{\partial C}{\partial \theta}\frac{\partial \psi}{\partial \phi}
  + D_{\phi\phi}\cos\phi\,\frac{\partial C}{\partial \phi}\frac{\partial \psi}{\partial \phi}
\right] d\theta\, d\phi.
$$

In the orthotropic case $\mathbf{D} = \operatorname{diag}(D_\theta, D_\phi)$, the cross-terms vanish and zonal/meridional diffusivities separate cleanly. The current implementation in `model.py` adopts the **isotropic specialization** $\mathbf{D} = K\mathbf{I}$ ($D_{\theta\theta} = D_{\phi\phi} = K$, $D_{\theta\phi} = D_{\phi\theta} = 0$).

### 2.5 Comparison of Strong and Weak Formulations

The table below contrasts the classical strong formulation (typically discretized via finite differences) with the weak formulation adopted here (discretized via Galerkin finite elements):

| Aspect                               | Strong Formulation (Finite Differences)                                            | Weak Formulation (Finite Elements)                                                                              |
| :----------------------------------- | :--------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- |
| **Solution regularity**              | Requires higher spatial regularity (classical $C^2$ derivatives for diffusion)     | Accommodates lower regularity ($H^1(\mathbb{S}^2_R)$ weak derivatives)                                          |
| **Spatial approximation**            | Direct stencil approximation of first- and second-order derivatives                | First-order derivatives of $P_1$ basis functions combined with element-wise quadrature                          |
| **Computational structure**          | Lightweight node-wise stencil operations without mesh assembly                     | Independent element-level quadrature and local operators followed by global assembly                            |
| **Parallelism**                      | Naturally supports grid-based node-wise parallel evaluation                        | Supports embarrassingly parallel element-wise computation prior to scatter-add assembly                         |
| **Spherical metrics & conservation** | Metric derivatives and flux conservation require specialized conservative stencils | Area element $dA$ and exact diffusive mass conservation arise naturally from integration by parts               |
| **Numerical stability**              | Depends on stencil and time-stepping scheme                                        | Depends on discretization and time-stepping; advection-dominated regimes may require stabilization (e.g., SUPG) |

---

## 3. Machine Learning Parameterization

While advection is driven directly by the resolved ERA5 horizontal wind $\mathbf{u}$, the unresolved sub-grid diffusivity $K$ and net source/sink rate $S$ are parameterized by pointwise neural networks (`SourceSink` and `Diffusivity` in `encoder.py`) evaluated at every grid node $(i, j)$ and time step. Crucially, the learned closures predict only the sub-grid physical coefficients ($K$, and $S$ or $(L, \lambda)$) and do not replace the governing advection–diffusion–reaction equation.

### 3.1 Input Fields and Preprocessing

From `utilize.py`, the forcing fields on the global $241 \times 480$ grid are preprocessed (with non-finite entries sanitized to $0$) as follows:

- $C$: CAMS EAC4 surface $\text{PM}_{2.5}$ converted from $\text{kg}\,\text{m}^{-3}$ to $\mu\text{g}\,\text{m}^{-3}$ via $C = \max(C_{\text{raw}}, 0)\times 10^9$ (`pm2p5_ug`);
- $\text{ssrd}$: ERA5 3-hour accumulated downward surface solar radiation ($\text{J}\,\text{m}^{-2}$) converted to mean radiative flux ($\text{W}\,\text{m}^{-2}$) via $\text{ssrd} = \max(\text{ssrd}_{\text{raw}}, 0)/\Delta t$ with $\Delta t = 10{,}800\text{ s}$ (`ssrd_wm2`);
- $\text{blh}$ ($\text{m}$), $\text{t2m}$ ($\text{K}$), $\text{d2m}$ ($\text{K}$), and wind components $u = \text{u10}$, $v = \text{v10}$ ($\text{m}\,\text{s}^{-1}$) from ERA5.

The resolved 10 m winds (`u10`, `v10`) enter exclusively through the physical advection operator and are not passed as neural-network inputs; total precipitation (`tp`) is not used. Letting $\mathbf{z}_{i,j}(t) := (\text{blh}_{i,j}(t),\, \text{t2m}_{i,j}(t),\, \text{d2m}_{i,j}(t),\, \text{ssrd}_{i,j}(t))^\top \in \mathbb{R}^4$ denote the local meteorological feature vector, the roles of the physical variables are summarized below:

| Variable                                                | Role in the Model                                                                                                                                                                           |
| :------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| $\text{blh},\, \text{t2m},\, \text{d2m},\, \text{ssrd}$ | Shared meteorological inputs $\mathbf{z}_{i,j}(t)$ to the diffusivity and structured source/sink networks                                                                                   |
| $\text{u10},\, \text{v10}$                              | Eastward ($u$) and northward ($v$) 10 m wind components in the resolved advection operator (excluded from ML inputs)                                                                        |
| $\text{PM}_{2.5}$ ($C$)                                 | Advected/diffused state variable; enters the structured source/sink parameterization linearly via the removal sink $-\lambda C$ (and as a direct input in the unconstrained baseline $f_S$) |

Both networks share a pointwise MLP architecture of hidden width $16$ with $\operatorname{SiLU}(z) = z / (1 + e^{-z})$ activation and a linear output layer. In the baseline single-hidden-layer ($L_h = 1$, scalar output) formulation,

$$
f(\mathbf{z}) = \mathbf{w}_2^\top \operatorname{SiLU}(W_1 \mathbf{z} + \mathbf{b}_1) + b_2 \in \mathbb{R}, \qquad
W_1 \in \mathbb{R}^{16 \times d_{\text{in}}},\; \mathbf{b}_1, \mathbf{w}_2 \in \mathbb{R}^{16},\; b_2 \in \mathbb{R}.
$$

In the deeper $L_h$-hidden-layer generalization ($L_h = 3$ hidden layers of width $16$ with $d_{\text{out}} \in \{1, 2\}$ outputs), the network composes $L_h$ affine-$\operatorname{SiLU}$ layers followed by a linear readout:

$$
\mathbf{h}^{(0)} = \mathbf{z} \in \mathbb{R}^{d_{\text{in}}}, \qquad
\mathbf{h}^{(\ell)} = \operatorname{SiLU}\!\big(W_\ell \mathbf{h}^{(\ell-1)} + \mathbf{b}_\ell\big) \in \mathbb{R}^{16}\;\; (\ell = 1, \dots, L_h), \qquad
\mathbf{f}(\mathbf{z}) = W_{\text{out}}\mathbf{h}^{(L_h)} + \mathbf{b}_{\text{out}} \in \mathbb{R}^{d_{\text{out}}}.
$$

### 3.2 Source/Sink Network ($S$)

$S(\theta, \phi, t) \in \mathbb{R}$ ($\mu\text{g}\,\text{m}^{-3}\,\text{s}^{-1}$) is the ==net local source/sink rate==.

**Unconstrained Direct Formulation (Baseline).** With $d_{\text{in}} = 5$, the source/sink parameterization combines the globally shared MLP $f_S$ with a learnable, spatially varying per-node scale matrix $S_s \in \mathbb{R}^{241 \times 480}$:

$$
S_{i,j}(t) = S_s(i, j)\, f_S\!\big(C_{i,j}(t),\, \text{blh}_{i,j}(t),\, \text{t2m}_{i,j}(t),\, \text{d2m}_{i,j}(t),\, \text{ssrd}_{i,j}(t)\big) \in \mathbb{R}.
$$

The output is unconstrained in sign so that $S > 0$ represents net production/emission and $S < 0$ represents net removal/deposition. At initialization, $S_s \equiv 0$, so $S \equiv 0$ prior to training (pure physical transport).

**Structured Production–Removal Formulation ($S = L - \lambda C$).** To enforce physically consistent sign structure and prevent concentration-independent sinks from driving $C$ negative, the structured `SourceSink` parameterization reads only the four meteorological inputs $\mathbf{z}_{i,j}(t)$ ($d_{\text{in}} = 4$) and produces two scalar heads $(f_L, f_\lambda) \in \mathbb{R}^2$ ($d_{\text{out}} = 2$), modulated by learnable per-node scale matrices $L_s, \lambda_s \in \mathbb{R}^{241 \times 480}$ and a constant shift bias $b_0 = 4$. With $\Delta t = 10{,}800\text{ s}$ and $\operatorname{sigmoid}(z) = (1 + e^{-z})^{-1}$,

$$
L_{i,j}(t) = \frac{\operatorname{softplus}\!\big(L_s(i, j)\, f_L(\mathbf{z}_{i,j}(t)) - 4\big)}{\Delta t} > 0, \qquad
\lambda_{i,j}(t) = \operatorname{sigmoid}\!\big(\lambda_s(i, j)\, f_\lambda(\mathbf{z}_{i,j}(t)) - 4\big)\,\frac{0.5}{\Delta t} \in \left(0,\, \frac{0.5}{\Delta t}\right),
$$

and the net tendency passed to the PDE time step is

$$
S_{i,j}(t) = L_{i,j}(t) - \lambda_{i,j}(t)\, C_{i,j}(t) \in \mathbb{R} \quad (\mu\text{g}\,\text{m}^{-3}\,\text{s}^{-1}).
$$

Because $\operatorname{softplus}(z) > 0$ and $\operatorname{sigmoid}(z) \in (0, 1)$ strictly for all finite $z \in \mathbb{R}$, this construction guarantees $L > 0$ and $0 < \lambda < 0.5/\Delta t$ everywhere. Two numerical properties follow immediately:

1. **Near-zero initialization:** With $L_s \equiv 0$ and $\lambda_s \equiv 0$, the $-4$ bias yields $\operatorname{softplus}(-4) = \ln(1 + e^{-4}) \approx 1.81 \times 10^{-2}$ ($L\Delta t \approx 0.018\,\mu\text{g}\,\text{m}^{-3}$ per step) and $\operatorname{sigmoid}(-4) = (1 + e^4)^{-1} \approx 1.80 \times 10^{-2}$ ($\lambda\Delta t \approx 0.009 < 1\%$ removal per step), keeping an untrained model close to pure physical transport.
2. **Positivity-safe explicit removal:** Since $\lambda\Delta t < 0.5 < 1$, the first-order decay multiplier satisfies $1 - \lambda\Delta t > 0.5 > 0$, ensuring that explicit linear removal cannot overshoot below zero on its own within a single step.

### 3.3 Diffusivity Network ($K$):

$K(\theta, \phi, t) > 0$ ($\text{m}^2\,\text{s}^{-1}$) is the scalar isotropic ==horizontal eddy diffusivity==, With $d_{\text{in}} = 4$, the horizontal eddy diffusivity combines the shared MLP $f_K$ with a learnable per-node scale matrix $K_s \in \mathbb{R}^{241 \times 480}$ passed through a Softplus map $\operatorname{softplus}(z) = \ln(1 + e^z)$:

$$
K_{i,j}(t) = \operatorname{softplus}\!\Big(K_s(i, j)\, f_K\!\big(\text{blh}_{i,j}(t),\, \text{t2m}_{i,j}(t),\, \text{d2m}_{i,j}(t),\, \text{ssrd}_{i,j}(t)\big)\Big) > 0.
$$

Enforcing $K > 0$ everywhere guarantees ellipticity of the spatial diffusion operator and parabolic well-posedness (a negative diffusivity would induce backward-diffusion blow-up). At initialization, $K_s \equiv 0$, yielding a uniform positive baseline $K_{i,j} = \ln 2 \approx 0.693\text{ m}^2\,\text{s}^{-1}$.

---

## 4. Spatial Discretization (Galerkin Finite Element Method)

To solve the weak formulation numerically, we project $V = H^1(\mathbb{S}^2_R)$ onto a finite-dimensional Galerkin subspace $V_h \subset V$ of continuous piecewise-linear ($P_1$) finite elements defined over a conforming triangulated approximation $\overline{\Omega}_h = \bigcup_{e=1}^{N_e} \overline{T}_e$ of the continuous sphere $\Omega = \mathbb{S}^2_R$. Letting $N_{\text{node}} := N_\phi N_\theta$ denote the total number of mesh nodes, the discrete trial space and solution expansion are

$$
V_h = \operatorname{span}\{N_1, N_2, \dots, N_{N_{\text{node}}}\} \subset V, \qquad
C_h(\boldsymbol{\xi}, t) = \sum_{m=1}^{N_{\text{node}}} C_m(t)\, N_m(\boldsymbol{\xi}).
$$

Choosing the Galerkin test functions $\psi = N_k$ ($k = 1, \dots, N_{\text{node}}$) and decomposing global surface integrals into element sums via $\int_{\Omega_h} f\, dA = \sum_{e=1}^{N_e} \int_{T_e} f\, dA$ transforms the continuous weak problem into an element-assembled finite-dimensional system:

$$
\sum_{e=1}^{N_e} \left[
\int_{T_e} N_k \frac{\partial C_h}{\partial t}\, dA
+ \int_{T_e} N_k (\mathbf{u} \cdot \nabla_S C_h)\, dA
+ \int_{T_e} K (\nabla_S C_h \cdot \nabla_S N_k)\, dA
- \int_{T_e} N_k S_h\, dA
\right] = 0,
$$

allowing all element-level operators to be evaluated independently in parallel prior to global assembly.

### 4.1 Latitude–Longitude Grid, Triangulation, and Polar Singularity Treatment

The domain is discretized on a uniform latitude–longitude grid (`EarthGrid` in `model.py`) with finite angular resolution

$$
\Delta\theta = \Delta\phi = 0.75^\circ = \frac{\pi}{240}\text{ rad}.
$$

The nodal coordinates are indexed north-to-south in latitude and eastward (periodically) in longitude:

$$
\phi_i = \frac{\pi}{2} - i\,\Delta\phi \quad (i = 0, 1, \dots, N_\phi - 1,\; N_\phi = 241), \qquad
\theta_j = j\,\Delta\theta \quad (j = 0, 1, \dots, N_\theta - 1,\; N_\theta = 480),
$$

giving $N_\phi \times N_\theta = 115{,}680$ grid nodes, with zonal wrap-around $j_e = (j + 1) \bmod 480$ (where the eastward longitude step across the periodic seam from $\theta_{N_\theta - 1}$ to $\theta_0$ remains the positive $+\Delta\theta$). Although the angular spacing is uniform, the corresponding physical distances between neighboring grid nodes vary with latitude:

$$
\Delta s_\theta(\phi) = R\cos\phi\,\Delta\theta \approx 83.4\cos\phi\text{ km}, \qquad
\Delta s_\phi = R\,\Delta\phi \approx 83.4\text{ km},
$$

so spherical metric factors must be preserved in both spatial derivatives and surface integrals.

In the $(\theta, \phi)$ parametric plane, each latitude–longitude cell $[\theta_j, \theta_{j+1}] \times [\phi_{i+1}, \phi_i]$ ($i = 0, \dots, 239$, where $\phi_{i+1} = \phi_i - \Delta\phi < \phi_i$) is split along the SW–NE diagonal connecting $(\theta_j, \phi_{i+1})$ to $(\theta_{j+1}, \phi_i)$ into two right triangles, each having a horizontal base $AB$ on one latitude row $\phi_{\text{base}}$ and an apex $C$ on the adjacent row $\phi_{\text{vert}}$:

1. **North-based triangle $T_1$ (`north`):** base $A = (\theta_j, \phi_i)$, $B = (\theta_{j+1}, \phi_i)$ on $\phi_{\text{base}} = \phi_i$, and apex $C = (\theta_j, \phi_{i+1})$ on $\phi_{\text{vert}} = \phi_{i+1}$ (so $\phi_{\text{vert}} - \phi_{\text{base}} = -\Delta\phi < 0$).
2. **South-based triangle $T_2$ (`south`):** base $A = (\theta_j, \phi_{i+1})$, $B = (\theta_{j+1}, \phi_{i+1})$ on $\phi_{\text{base}} = \phi_{i+1}$, and apex $C = (\theta_{j+1}, \phi_i)$ on $\phi_{\text{vert}} = \phi_i$ (so $\phi_{\text{vert}} - \phi_{\text{base}} = +\Delta\phi > 0$).

**Exact Spherical Element Area.** Integrating $dA = R^2\cos\phi\, d\theta\, d\phi$ over a right parametric triangle $\widehat{T}$ whose zonal width tapers linearly from $\Delta\theta$ at $\phi_{\text{base}}$ to $0$ at $\phi_{\text{vert}}$ yields the exact closed-form spherical surface area (`EarthGrid.triangle_area` in `model.py`), with signed latitude step $h_\phi := \phi_{\text{vert}} - \phi_{\text{base}}$ ($|h_\phi| = \Delta\phi$):

$$
|T|_{\text{exact}} = \iint_{\widehat{T}} R^2\cos\phi\, d\theta\, d\phi
= R^2 \Delta\theta\,\frac{\cos\phi_{\text{base}} - \cos\phi_{\text{vert}} - h_\phi\sin\phi_{\text{base}}}{|h_\phi|}.
$$

**Elimination of Polar Singularities.** In the northernmost band ($i = 0$, touching $\phi_0 = +\tfrac{\pi}{2}$), the base $AB$ of $T_1$ lies on the North Pole where $\cos\phi_0 = 0$; physically this edge collapses to a single point (zero area) and mathematically $\sec\phi_{\text{base}}$ diverges. Symmetrically, in the southernmost band ($i = 239$, touching $\phi_{240} = -\tfrac{\pi}{2}$), the base $AB$ of $T_2$ collapses onto the South Pole. Both `_build_mass` and `residual_vector` in `model.py` therefore **omit** these two degenerate polar-base triangle strips:

- Active north-based triangles $T_1$: bands $i = 1, \dots, 239$ ($239 \times 480$ elements);
- Active south-based triangles $T_2$: bands $i = 0, \dots, 238$ ($239 \times 480$ elements);
- Total active elements: $N_e = 2(N_\phi - 2)N_\theta = 229{,}440$.

Because every retained polar-cap triangle touches a pole only at its apex $C$, all edge midpoints lie strictly at latitudes $\phi_{\text{base}}$ or $\phi_{\text{mid}} = \frac{1}{2}(\phi_{\text{base}} + \phi_{\text{vert}}) \in (-\tfrac{\pi}{2}, \tfrac{\pi}{2})$, ensuring $\cos\phi_q > 0$ strictly everywhere and avoiding the $\frac{1}{\cos\phi}$ coordinate singularity without requiring a separate icosahedral chart.

_(Implementation note: in `assemble`, the global state arrays retain the rectangular shape $(241, 480)$, so each polar row $i \in \{0, 240\}$ stores $480$ per-column entries, each receiving the apex contribution of its adjacent polar triangle and thus positive lumped mass.)_

### 4.2 Piecewise-Linear ($P_1$) Basis Functions and Parametric Gradients

Writing parametric coordinates as $\boldsymbol{\xi} = (\theta, \phi)$, on each parametric triangle $\widehat{T}$ with vertices $\{A, B, C\}$, the $P_1$ Lagrange basis functions $\{N_A, N_B, N_C\}$ are affine in $(\theta, \phi)$, satisfy $N_i(\boldsymbol{\xi}_j) = \delta_{ij}$, and form a partition of unity $\sum_{i \in \{A, B, C\}} N_i(\theta, \phi) \equiv 1$.

Evaluating the basis functions at the three edge midpoints $q \in \{BC, CA, AB\}$ gives the nodal values:

$$
\begin{pmatrix}
N_A(\boldsymbol{\xi}_{BC}) & N_B(\boldsymbol{\xi}_{BC}) & N_C(\boldsymbol{\xi}_{BC}) \\
N_A(\boldsymbol{\xi}_{CA}) & N_B(\boldsymbol{\xi}_{CA}) & N_C(\boldsymbol{\xi}_{CA}) \\
N_A(\boldsymbol{\xi}_{AB}) & N_B(\boldsymbol{\xi}_{AB}) & N_C(\boldsymbol{\xi}_{AB})
\end{pmatrix}
=
\begin{pmatrix}
0 & \tfrac{1}{2} & \tfrac{1}{2} \\
\tfrac{1}{2} & 0 & \tfrac{1}{2} \\
\tfrac{1}{2} & \tfrac{1}{2} & 0
\end{pmatrix}.
$$

Because each $N_i$ is affine in $(\theta, \phi)$, its **parametric partial derivatives** $(\partial_\theta N_i, \partial_\phi N_i)$ are constant across $\widehat{T}$ (note that the physical spherical gradient $\nabla_S N_i$ still varies with $\phi$ through the metric factor $\frac{1}{R\cos\phi}$). Letting $h_\phi = \phi_{\text{vert}} - \phi_{\text{base}} = \pm\Delta\phi$ and indicator $\chi := \mathbb{I}(h_\phi > 0) \in \{0, 1\}$, `weak_pde.test_function` computes the exact constant parametric gradients $\mathbf{g}_\theta = (\partial_\theta N_A, \partial_\theta N_B, \partial_\theta N_C)^\top$ and $\mathbf{g}_\phi = (\partial_\phi N_A, \partial_\phi N_B, \partial_\phi N_C)^\top$:

$$
\begin{pmatrix} \partial_\theta N_A & \partial_\phi N_A \\ \partial_\theta N_B & \partial_\phi N_B \\ \partial_\theta N_C & \partial_\phi N_C \end{pmatrix}
=
\begin{pmatrix}
-\dfrac{1}{\Delta\theta} & \dfrac{\chi - 1}{h_\phi} \\[8pt]
\dfrac{1}{\Delta\theta} & -\dfrac{\chi}{h_\phi} \\[8pt]
0 & \dfrac{1}{h_\phi}
\end{pmatrix},
$$

which explicitly evaluates to:

- **North-based $T_1$** ($h_\phi = -\Delta\phi$, $\chi = 0$): $\mathbf{g}_\theta = (-\tfrac{1}{\Delta\theta},\, \tfrac{1}{\Delta\theta},\, 0)^\top$, $\mathbf{g}_\phi = (\tfrac{1}{\Delta\phi},\, 0,\, -\tfrac{1}{\Delta\phi})^\top$.
- **South-based $T_2$** ($h_\phi = +\Delta\phi$, $\chi = 1$): $\mathbf{g}_\theta = (-\tfrac{1}{\Delta\theta},\, \tfrac{1}{\Delta\theta},\, 0)^\top$, $\mathbf{g}_\phi = (0,\, -\tfrac{1}{\Delta\phi},\, \tfrac{1}{\Delta\phi})^\top$.

In both orientations, $\mathbf{1}^\top \mathbf{g}_\theta = 0$ and $\mathbf{1}^\top \mathbf{g}_\phi = 0$, reflecting $\nabla_{(\theta,\phi)}(N_A + N_B + N_C) = \mathbf{0}$.

### 4.3 Three-Point Edge-Midpoint Quadrature

In general, a $Q$-point triangular Gaussian quadrature rule approximates an integral over $\widehat{T}$ using normalized weights $\hat{w}_q$ satisfying $\sum_{q=1}^Q \hat{w}_q = 1$:

$$
\iint_{\widehat{T}} g(\theta, \phi)\, d\theta\, d\phi \approx |\widehat{T}| \sum_{q=1}^{Q} \hat{w}_q\, g(\boldsymbol{\xi}_q), \qquad
\int_T f(\theta, \phi)\, dA \approx R^2 |\widehat{T}| \sum_{q=1}^{Q} \hat{w}_q\, f(\boldsymbol{\xi}_q)\cos\phi_q.
$$

Here, integrals over $\widehat{T}$ are approximated by the symmetric **3-point edge-midpoint quadrature rule** ($Q = 3$, $\hat{w}_q = \tfrac{1}{3}$), which evaluates the integrand at the three parametric edge midpoints $q \in \{BC, CA, AB\}$:

$$
\boldsymbol{\xi}_{AB} = \tfrac{1}{2}(\boldsymbol{\xi}_A + \boldsymbol{\xi}_B), \qquad
\boldsymbol{\xi}_{BC} = \tfrac{1}{2}(\boldsymbol{\xi}_B + \boldsymbol{\xi}_C), \qquad
\boldsymbol{\xi}_{CA} = \tfrac{1}{2}(\boldsymbol{\xi}_C + \boldsymbol{\xi}_A).
$$

Each right triangle $\widehat{T}$ has parametric area $|\widehat{T}| = \frac{1}{2}\Delta\theta\,\Delta\phi$. Assigning equal weight $\frac{1}{3}$ to each midpoint defines the **parametric quadrature weight** $w_T$ and the corresponding **spherical-area quadrature weight** $W_T$:

$$
w_T := \frac{|\widehat{T}|}{3} = \frac{\Delta\theta\,\Delta\phi}{6}, \qquad
W_T := R^2 w_T = \frac{R^2 \Delta\theta\,\Delta\phi}{6}.
$$

For any smooth integrand $g(\theta, \phi)$ on $\widehat{T}$ and $f(\theta, \phi)$ on $T$,

$$
\iint_{\widehat{T}} g(\theta, \phi)\, d\theta\, d\phi \approx w_T \sum_{q \in \{BC, CA, AB\}} g(\boldsymbol{\xi}_q), \qquad
\int_T f(\theta, \phi)\, dA \approx W_T \sum_{q \in \{BC, CA, AB\}} f(\boldsymbol{\xi}_q)\cos\phi_q.
$$

This quadrature rule has **degree of precision 2**: it integrates all polynomials in $(\theta, \phi)$ of total degree $\le 2$ exactly. Because $A$ and $B$ share latitude $\phi_{\text{base}}$ and $C$ lies on $\phi_{\text{vert}}$, the midpoint latitudes are

$$
\phi_{AB} = \phi_{\text{base}}, \qquad \phi_{BC} = \phi_{CA} = \phi_{\text{mid}} := \frac{\phi_{\text{base}} + \phi_{\text{vert}}}{2},
$$

reducing the spherical surface quadrature formula on any active element to

$$
\int_T f(\theta, \phi)\, dA \approx W_T \Big[ f_{AB}\cos\phi_{\text{base}} + (f_{BC} + f_{CA})\cos\phi_{\text{mid}} \Big],
$$

where for cell $(i, j)$ (with $\phi_{i+1} = \phi_i - \Delta\phi$ and $\phi_{\text{mid}} = \phi_i - \tfrac{\Delta\phi}{2}$), the explicit midpoint coordinates are:

- **North-based $T_1$** ($\phi_{\text{base}} = \phi_i$): $\boldsymbol{\xi}_{AB} = (\theta_j + \tfrac{\Delta\theta}{2}, \phi_i)$, $\boldsymbol{\xi}_{BC} = (\theta_j + \tfrac{\Delta\theta}{2}, \phi_{\text{mid}})$, $\boldsymbol{\xi}_{CA} = (\theta_j, \phi_{\text{mid}})$;
- **South-based $T_2$** ($\phi_{\text{base}} = \phi_{i+1}$): $\boldsymbol{\xi}_{AB} = (\theta_j + \tfrac{\Delta\theta}{2}, \phi_{i+1})$, $\boldsymbol{\xi}_{BC} = (\theta_{j+1}, \phi_{\text{mid}})$, $\boldsymbol{\xi}_{CA} = (\theta_j + \tfrac{\Delta\theta}{2}, \phi_{\text{mid}})$.

Spatially varying nodal fields ($K, u, v$) are interpolated piecewise-linearly onto the edge midpoints by pairwise averaging, e.g. $K_{AB} = \tfrac{1}{2}(K_A + K_B)$, $K_{BC} = \tfrac{1}{2}(K_B + K_C)$, $K_{CA} = \tfrac{1}{2}(K_C + K_A)$, and analogously for $u_q, v_q$.

### 4.4 Element Matrices and Structural Properties

#### Lumped Mass Matrix ($M^{(T)}$)

To avoid solving a linear system at every explicit time step, the consistent element mass matrix $M_{ij}^{\text{cons},(T)} = \int_T N_i N_j\, dA$ is diagonalized via **row-sum lumping**. Using the partition of unity $\sum_{j \in \{A,B,C\}} N_j \equiv 1$,

$$
M_{ii}^{(T)} = \sum_{j \in \{A,B,C\}} \int_T N_i N_j\, dA = \int_T N_i\, dA \approx W_T \sum_{q \in \{BC, CA, AB\}} N_i(\boldsymbol{\xi}_q)\cos\phi_q.
$$

Substituting $N_i(\boldsymbol{\xi}_q) \in \{0, \tfrac{1}{2}\}$ and the midpoint latitudes yields the explicit diagonal entries (`weak_pde.lumped_mass` in `model.py`):

$$
M_{AA}^{(T)} = M_{BB}^{(T)} = \frac{W_T}{2}\big(\cos\phi_{\text{base}} + \cos\phi_{\text{mid}}\big), \qquad
M_{CC}^{(T)} = W_T \cos\phi_{\text{mid}}.
$$

Note that $M_{ii}^{(T)} > 0$ strictly on every active element, and summing $M_{AA}^{(T)} + M_{BB}^{(T)} + M_{CC}^{(T)} = W_T(\cos\phi_{\text{base}} + 2\cos\phi_{\text{mid}})$ recovers the 3-point quadrature approximation of $|T|$, whose global sum approximates $4\pi R^2$ to relative accuracy $< 10^{-4}$ (`test_UT3_lumped_mass_covers_sphere`).

#### Diffusion Matrix ($D^{(T)}$) and Directional Stiffness Weights ($\alpha_T, \beta_T$)

From the coordinate weak form of isotropic diffusion (where $R^2$ cancels completely), the local stiffness entry $D_{ij}^{(T)} = \int_T K\,\nabla_S N_i \cdot \nabla_S N_j\, dA$ factors the constant parametric derivatives out of the integral:

$$
D_{ij}^{(T)}
= \iint_{\widehat{T}} K\left( \frac{1}{\cos\phi}\frac{\partial N_i}{\partial \theta}\frac{\partial N_j}{\partial \theta} + \cos\phi\,\frac{\partial N_i}{\partial \phi}\frac{\partial N_j}{\partial \phi} \right) d\theta\, d\phi
= \alpha_T\,\frac{\partial N_i}{\partial \theta}\frac{\partial N_j}{\partial \theta} + \beta_T\,\frac{\partial N_i}{\partial \phi}\frac{\partial N_j}{\partial \phi}.
$$

In matrix form (`weak_pde.diffusion_matrix` in `model.py`), this is the rank-2 outer-product decomposition

$$
D^{(T)} = \alpha_T\,\mathbf{g}_\theta \mathbf{g}_\theta^\top + \beta_T\,\mathbf{g}_\phi \mathbf{g}_\phi^\top,
$$

where the **integrated directional stiffness weights** $\alpha_T, \beta_T > 0$ are defined and approximated by 3-point midpoint quadrature (using the _parametric_ weight $w_T$, not $W_T$) as:

$$
\alpha_T := \iint_{\widehat{T}} \frac{K(\theta, \phi)}{\cos\phi}\, d\theta\, d\phi
\approx w_T \sum_{q \in \{BC, CA, AB\}} \frac{K_q}{\cos\phi_q}
= w_T \left( \frac{K_{AB}}{\cos\phi_{\text{base}}} + \frac{K_{BC} + K_{CA}}{\cos\phi_{\text{mid}}} \right),
$$

$$
\beta_T := \iint_{\widehat{T}} K(\theta, \phi)\cos\phi\, d\theta\, d\phi
\approx w_T \sum_{q \in \{BC, CA, AB\}} K_q\cos\phi_q
= w_T \Big( K_{AB}\cos\phi_{\text{base}} + (K_{BC} + K_{CA})\cos\phi_{\text{mid}} \Big).
$$

_(In the orthotropic generalization $\mathbf{D} = \operatorname{diag}(D_\theta, D*\phi)$, $K$ is simply replaced by $D*\theta$ in $\alpha_T$ and by $D_\phi$ in $\beta_T$.)\_

**Explicit $3 \times 3$ Element Matrices.** Defining the normalized directional conductances (absorbing the squared angular spacings into $\alpha_T$ and $\beta_T$),

$$
\tilde{\alpha}_T := \frac{\alpha_T}{\Delta\theta^2}
= \frac{\Delta\phi}{6\Delta\theta}\left( \frac{K_{AB}}{\cos\phi_{\text{base}}} + \frac{K_{BC} + K_{CA}}{\cos\phi_{\text{mid}}} \right), \qquad
\tilde{\beta}_T := \frac{\beta_T}{\Delta\phi^2}
= \frac{\Delta\theta}{6\Delta\phi}\Big( K_{AB}\cos\phi_{\text{base}} + (K_{BC} + K_{CA})\cos\phi_{\text{mid}} \Big),
$$

where both geometric prefactors equal $\tfrac{1}{6}$ on the uniform grid $\Delta\theta = \Delta\phi$, expanding $D^{(T)} = \alpha_T \mathbf{g}_\theta \mathbf{g}_\theta^\top + \beta_T \mathbf{g}_\phi \mathbf{g}_\phi^\top$ for the two triangle orientations yields the closed-form $3 \times 3$ element diffusion matrices:

$$
D^{(T_1)} = \begin{pmatrix}
\tilde{\alpha}_T + \tilde{\beta}_T & -\tilde{\alpha}_T & -\tilde{\beta}_T \\
-\tilde{\alpha}_T & \tilde{\alpha}_T & 0 \\
-\tilde{\beta}_T & 0 & \tilde{\beta}_T
\end{pmatrix}, \qquad
D^{(T_2)} = \begin{pmatrix}
\tilde{\alpha}_T & -\tilde{\alpha}_T & 0 \\
-\tilde{\alpha}_T & \tilde{\alpha}_T + \tilde{\beta}_T & -\tilde{\beta}_T \\
0 & -\tilde{\beta}_T & \tilde{\beta}_T
\end{pmatrix}.
$$

This explicit form directly exhibits the symmetric graph-Laplacian structure (non-positive off-diagonals and zero row/column sums) on every active element.

Key geometric and algebraic properties of $D^{(T)}$:

- **Metric Anisotropy:** As $|\phi| \to \tfrac{\pi}{2}$, converging meridians amplify the zonal weight $\alpha_T$ via $\sec\phi = (\cos\phi)^{-1}$ while contracting the meridional weight $\beta_T$ via $\cos\phi$.
- **Symmetry and Positive Semidefiniteness:** Since $\alpha_T, \beta_T > 0$, $D^{(T)} = (D^{(T)})^\top$ and $\mathbf{c}^\top D^{(T)} \mathbf{c} = \alpha_T (\mathbf{g}_\theta^\top \mathbf{c})^2 + \beta_T (\mathbf{g}_\phi^\top \mathbf{c})^2 \ge 0$ for all $\mathbf{c} \in \mathbb{R}^3$.
- **Zero Row and Column Sums:** Because $\mathbf{g}_\theta^\top \mathbf{1} = \mathbf{g}_\phi^\top \mathbf{1} = 0$, we have $D^{(T)}\mathbf{1} = \mathbf{0}$ and $\mathbf{1}^\top D^{(T)} = \mathbf{0}$. Globally, this guarantees both zero diffusive flux for constant fields ($D\mathbf{1} = \mathbf{0}$) and exact discrete mass conservation of diffusion ($\mathbf{1}^\top D\mathbf{C} = 0$).

#### Advection Matrix ($A^{(T)}$)

From the coordinate weak form of advection,

$$
A_{ij}^{(T)} = \int_T N_i (\mathbf{u} \cdot \nabla_S N_j)\, dA
= \iint_{\widehat{T}} N_i \, R\left( u\frac{\partial N_j}{\partial \theta} + v\cos\phi\,\frac{\partial N_j}{\partial \phi} \right) d\theta\, d\phi.
$$

Defining the advective projection at edge midpoint $q \in \{BC, CA, AB\}$ for basis function $N_j$ as

$$
s_{q, j} := R\left( u_q \frac{\partial N_j}{\partial \theta} + v_q \cos\phi_q\,\frac{\partial N_j}{\partial \phi} \right) \quad \text{(Projected advective rate at midpoint $q$ for basis $j$)}
$$

applying the 3-point midpoint rule with $N_i(\boldsymbol{\xi}_q) = \tfrac{1}{2}$ on the two edges incident to vertex $i$ (and $0$ on the opposite edge) yields the rows of $A^{(T)}$ (`weak_pde.advection_matrix` in `model.py`):

$$
A_{Aj}^{(T)} = \frac{w_T}{2}\big(s_{CA, j} + s_{AB, j}\big), \qquad
A_{Bj}^{(T)} = \frac{w_T}{2}\big(s_{BC, j} + s_{AB, j}\big), \qquad
A_{Cj}^{(T)} = \frac{w_T}{2}\big(s_{BC, j} + s_{CA, j}\big).
$$

**Explicit Rank-2 Decomposition and $3 \times 3$ Element Matrices.** Factoring out the constant parametric derivatives $\mathbf{g}_\theta$ and $\mathbf{g}_\phi$, define the zonal and meridional advective flux vectors $\boldsymbol{\gamma}_T = (\gamma_A, \gamma_B, \gamma_C)^\top$ and $\boldsymbol{\eta}_T = (\eta_A, \eta_B, \eta_C)^\top$:

$$
\boldsymbol{\gamma}_T := \frac{R w_T}{2\Delta\theta}
\begin{pmatrix} u_{AB} + u_{CA} \\ u_{AB} + u_{BC} \\ u_{BC} + u_{CA} \end{pmatrix}
= \frac{R\,\Delta\phi}{12}
\begin{pmatrix} u_{AB} + u_{CA} \\ u_{AB} + u_{BC} \\ u_{BC} + u_{CA} \end{pmatrix},
\qquad
\boldsymbol{\eta}_T := \frac{R w_T}{2 h_\phi}
\begin{pmatrix}
v_{AB}\cos\phi_{\text{base}} + v_{CA}\cos\phi_{\text{mid}} \\
v_{AB}\cos\phi_{\text{base}} + v_{BC}\cos\phi_{\text{mid}} \\
(v_{BC} + v_{CA})\cos\phi_{\text{mid}}
\end{pmatrix}
= \operatorname{sgn}(h_\phi)\frac{R\,\Delta\theta}{12}
\begin{pmatrix}
v_{AB}\cos\phi_{\text{base}} + v_{CA}\cos\phi_{\text{mid}} \\
v_{AB}\cos\phi_{\text{base}} + v_{BC}\cos\phi_{\text{mid}} \\
(v_{BC} + v_{CA})\cos\phi_{\text{mid}}
\end{pmatrix}.
$$

With $\chi = \mathbb{I}(h_\phi > 0)$, the element advection matrix admits the unified rank-2 form $A^{(T)} = \boldsymbol{\gamma}_T(-1,\; 1,\; 0) + \boldsymbol{\eta}_T(\chi - 1,\; -\chi,\; 1)$, which expands explicitly for north-based $T_1$ ($\chi = 0$, $h_\phi = -\Delta\phi$) and south-based $T_2$ ($\chi = 1$, $h_\phi = +\Delta\phi$) to:

$$
A^{(T_1)} = \begin{pmatrix}
-\gamma_A - \eta_A & \gamma_A & \eta_A \\
-\gamma_B - \eta_B & \gamma_B & \eta_B \\
-\gamma_C - \eta_C & \gamma_C & \eta_C
\end{pmatrix}, \qquad
A^{(T_2)} = \begin{pmatrix}
-\gamma_A & \gamma_A - \eta_A & \eta_A \\
-\gamma_B & \gamma_B - \eta_B & \eta_B \\
-\gamma_C & \gamma_C - \eta_C & \eta_C
\end{pmatrix}.
$$

Key algebraic properties of $A^{(T)}$:

- **Zero Row-Sum (Constant-State Consistency):** Since $\sum_j \partial_\theta N_j = \sum_j \partial_\phi N_j = 0$, we have $\sum_j s_{q, j} = 0$ for each $q$, and hence $\sum_{j \in \{A,B,C\}} A_{ij}^{(T)} = 0$ for every $i$. Globally, $A\mathbf{1} = \mathbf{0}$, so a spatially uniform concentration field produces zero spatial transport residual $\mathbf{r}(c_0\mathbf{1}) = -(A + D)(c_0\mathbf{1}) = \mathbf{0}$ regardless of wind or diffusivity (verified to machine precision in `test_UT5_constant_field_residual`).
- **Non-Symmetry and Mass Balance:** Unlike $D^{(T)}$, $A^{(T)}$ is non-symmetric because it encodes directional transport along $\mathbf{u}$. Consequently, zero row-sums ($A\mathbf{1} = \mathbf{0}$) ensure _constant-state preservation_ rather than unconditional mass conservation; discrete global mass $\mathbf{1}^\top M \mathbf{C}$ is conserved under pure advection only when the discrete wind divergence contribution $\mathbf{1}^\top A \mathbf{C}$ vanishes.

---

## 5. Temporal Discretization and Training Objective

### 5.1 Semi-Discrete System and Explicit Forward Euler Integration

Assembling the element contributions over all $N_e$ active triangles and applying the same mass lumping to the right-hand side ($\int_{\Omega_h} N_i S_h\, dA \approx M_{ii} S_i$) yields the semi-discrete ODE system for the nodal concentration vector $\mathbf{C}(t) \in \mathbb{R}^{N_\phi N_\theta}$:

$$
M\frac{d\mathbf{C}}{dt} + (A + D)\mathbf{C} = M\mathbf{S},
\qquad \Longleftrightarrow \qquad
\frac{d\mathbf{C}}{dt} = \mathbf{S} + M^{-1}\mathbf{r}(\mathbf{C}),
$$

where $\mathbf{r}(\mathbf{C}) := -(A + D)\mathbf{C}$ is the assembled spatial transport residual vector. In `assemble.residual_vector` (`model.py`), $\mathbf{r}(\mathbf{C})$ is computed **matrix-free** in batched element form without explicitly forming sparse global matrices $A$ and $D$, and because $M$ is strictly diagonal with $M_{ii} > 0$, $M^{-1}$ reduces to element-wise division. Under the structured production–removal decomposition $\mathbf{S} = \mathbf{L} - \boldsymbol{\lambda} \odot \mathbf{C}$ (where $\odot$ denotes element-wise Hadamard multiplication), the semi-discrete ODE takes the explicit form

$$
M\frac{d\mathbf{C}}{dt} + (A + D)\mathbf{C} = M(\mathbf{L} - \boldsymbol{\lambda} \odot \mathbf{C}),
\qquad \Longleftrightarrow \qquad
\frac{d\mathbf{C}}{dt} = -M^{-1}(A + D)\mathbf{C} + \mathbf{L} - \boldsymbol{\lambda} \odot \mathbf{C}.
$$

Advancing from discrete time level $t_n = n\Delta t$ to $t_{n+1} = (n+1)\Delta t$ uses the explicit first-order **forward Euler** scheme (`Model.C_predict` in `model.py`), followed by an element-wise non-negativity projection (`clamp_min(0)`) that sets any negative concentration values to zero after the step:

$$
\mathbf{C}^{n+1} = \max\!\Big(\mathbf{C}^n + \Delta t \big( \mathbf{S}^n + M^{-1}\mathbf{r}^n \big),\; \mathbf{0}\Big)
= \max\!\Big(\mathbf{C}^n - \Delta t\, M^{-1}\big(A^n \mathbf{C}^n + D^n \mathbf{C}^n\big) + \Delta t\,\mathbf{S}^n,\; \mathbf{0}\Big),
$$

which, under the structured parameterization $\mathbf{S}^n = \mathbf{L}^n - \boldsymbol{\lambda}^n \odot \mathbf{C}^n$, writes explicitly as

$$
\mathbf{C}^{n+1} = \max\!\Big(\mathbf{C}^n - \Delta t\, M^{-1}\big(A^n \mathbf{C}^n + D^n \mathbf{C}^n\big) + \Delta t\big(\mathbf{L}^n - \boldsymbol{\lambda}^n \odot \mathbf{C}^n\big),\; \mathbf{0}\Big).
$$

The integration step size matches the 3-hourly reanalysis observation interval directly without temporal sub-stepping:

$$
\Delta t = 3\text{ h} = 10{,}800\text{ s}.
$$

At each time level $t_n$, the forcing fields ($\mathbf{u}^n$, $K^n$, and $\mathbf{S}^n$ or $\mathbf{L}^n, \boldsymbol{\lambda}^n$) are evaluated once at $t_n$, advancing $\mathbf{C}^n$ in a single unsubdivided step to $\mathbf{C}^{n+1}$ for direct comparison against the observation at $t_{n+1}$.

_(Remark on stability and positivity: as an explicit Euler discretization of an advection–diffusion equation, numerical stability requires the effective advective Courant number and diffusive Fourier number to remain bounded—an especially tight constraint near the poles where zonal grid spacing $\Delta s_\theta = R\cos\phi\,\Delta\theta$ shrinks. While the unclamped forward Euler update does not algebraically guarantee non-negativity under strong transport, the structured removal bound $\lambda\Delta t < 0.5$ prevents first-order decay alone from crossing zero, and the post-step projection $\max(\cdot, \mathbf{0})$ in `Model.C_predict` enforces $\mathbf{C}^{n+1} \ge \mathbf{0}$ strictly; forecast non-negativity is further verified in `test_FT5_trained_forecast_non_negative`.)\_

### 5.2 Area-Weighted Loss and Optimization

In `main.py`, the learnable parameters $\Theta = \{S_s, K_s, \text{MLP}_S, \text{MLP}_K\}$ (or $\Theta = \{L_s, \lambda_s, K_s, \text{MLP}_{L,\lambda}, \text{MLP}_K\}$ under the structured parameterization) are trained on one-step-ahead forecasts $\widehat{\mathbf{C}}^{n+1}$ against observed EAC4 targets $\mathbf{C}^{\text{obs}, n+1}$. To prevent polar grid clustering from distorting global error metrics, each node is weighted by its normalized lumped surface area:

$$
\omega_{i,j} := \frac{M_{i,j}}{\sum_{i'=0}^{N_\phi-1}\sum_{j'=0}^{N_\theta-1} M_{i',j'}}, \qquad \sum_{i,j} \omega_{i,j} = 1.
$$

The per-step training objective is the **area-weighted Smooth L1 (Huber) loss** with transition threshold $\delta = 1.0\,\mu\text{g}\,\text{m}^{-3}$ (`beta=1.0` in `F.smooth_l1_loss`):

$$
\mathcal{L}_n(\Theta) = \sum_{i=0}^{N_\phi-1}\sum_{j=0}^{N_\theta-1} \omega_{i,j}\, \ell_\delta\!\big(\widehat{C}^{n+1}_{i,j} - C^{\text{obs}, n+1}_{i,j}\big),
\qquad
\ell_\delta(e) = \begin{cases}
\dfrac{e^2}{2\delta}, & |e| < \delta, \\[6pt]
|e| - \dfrac{\delta}{2}, & |e| \ge \delta,
\end{cases}
$$

monitored alongside the area-weighted MAE $\sum_{i,j} \omega_{i,j} |\widehat{C}^{n+1}_{i,j} - C^{\text{obs}, n+1}_{i,j}|$. Parameters are updated via Adam with global gradient-norm clipping ($\|\nabla_\Theta \mathcal{L}_n\|_2 \le 1.0$) and RMS-scaled per-group learning rates for $S_s$, $K_s$, and the shared MLP weights.

---

## 6. Notation Reference

### Geometry, Coordinates, and Function Spaces

| Symbol                                             | Description                                                                                                        | Units / Value                      |
| :------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- | :--------------------------------- |
| $R$                                                | Mean radius of the Earth (`R_EARTH`)                                                                               | $6.371 \times 10^6\text{ m}$       |
| $\Omega = \mathbb{S}^2_R$                          | Continuous spherical manifold of radius $R$                                                                        | —                                  |
| $\Omega_h$                                         | Triangulated discrete mesh approximating $\Omega$                                                                  | $N_e = 229{,}440$ active triangles |
| $\boldsymbol{\xi} = (\theta, \phi)$                | Parametric coordinates: longitude $\theta \in [0, 2\pi)$ and latitude $\phi \in [-\tfrac{\pi}{2}, \tfrac{\pi}{2}]$ | $\text{rad}$                       |
| $\mathbf{x}(\theta, \phi)$                         | 3D Cartesian position vector on $\mathbb{S}^2_R$                                                                   | $\text{m}$                         |
| $\mathbf{e}_\theta, \mathbf{e}_\phi, \mathbf{e}_r$ | Local orthonormal basis vectors (east, north, radially outward)                                                    | dimensionless                      |
| $dA$                                               | Infinitesimal spherical surface area element ($R^2\cos\phi\, d\theta\, d\phi$)                                     | $\text{m}^2$                       |
| $\nabla_S,\; \nabla_S \cdot$                       | Spherical surface gradient and surface divergence operators                                                        | $\text{m}^{-1}$                    |
| $V = H^1(\mathbb{S}^2_R),\; V_h$                   | First-order Sobolev space on $\mathbb{S}^2_R$ and its $P_1$ FEM subspace                                           | —                                  |
| $\psi$                                             | Continuous test function in $V$                                                                                    | —                                  |

### Physical Fields and Neural Parameterizations

| Symbol                                                   | Description                                                                                                                  | Units / Domain                              |
| :------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------ |
| $t,\; t_n,\; \Delta t$                                   | Continuous time, discrete time $n\Delta t$, and 3-hourly time step (`d_t`)                                                   | $\text{s}$ ($\Delta t = 10{,}800\text{ s}$) |
| $C(\theta, \phi, t)$                                     | Surface $\text{PM}_{2.5}$ mass concentration (EAC4 `pm2p5`)                                                                  | $\mu\text{g}\,\text{m}^{-3}$ ($\ge 0$)      |
| $\mathbf{u} = u\mathbf{e}_\theta + v\mathbf{e}_\phi$     | Horizontal 10 m wind velocity (ERA5 `u10`, `v10`)                                                                            | $\text{m}\,\text{s}^{-1}$                   |
| $K(\theta, \phi, t)$                                     | Scalar isotropic horizontal eddy diffusivity ($> 0$)                                                                         | $\text{m}^2\,\text{s}^{-1}$                 |
| $\mathbf{D}$                                             | General $2 \times 2$ horizontal diffusivity tensor (isotropic case: $\mathbf{D} = K\mathbf{I}$)                              | $\text{m}^2\,\text{s}^{-1}$                 |
| $S(\theta, \phi, t)$                                     | Net local $\text{PM}_{2.5}$ source ($S>0$) / sink ($S<0$) rate                                                               | $\mu\text{g}\,\text{m}^{-3}\,\text{s}^{-1}$ |
| $L(\theta, \phi, t)$                                     | Non-negative local $\text{PM}_{2.5}$ production/emission rate ($> 0$)                                                        | $\mu\text{g}\,\text{m}^{-3}\,\text{s}^{-1}$ |
| $\lambda(\theta, \phi, t)$                               | First-order $\text{PM}_{2.5}$ removal rate coefficient ($0 < \lambda < 0.5/\Delta t$)                                        | $\text{s}^{-1}$                             |
| $\text{blh},\; \text{t2m},\; \text{d2m},\; \text{ssrd}$  | Boundary-layer height ($\text{m}$), 2 m temp ($\text{K}$), 2 m dewpoint ($\text{K}$), solar flux ($\text{W}\,\text{m}^{-2}$) | ERA5 forcings                               |
| $f_S,\; f_K;\; f_L,\; f_\lambda$                         | Pointwise width-16 SiLU MLPs ($L_h \in \{1, 3\}$ hidden layers) for source/sink, diffusivity, production, and removal        | $\mathbb{R}$                                |
| $S_s(i, j),\; K_s(i, j);\; L_s(i, j),\; \lambda_s(i, j)$ | Learnable per-node spatial scaling matrices (`source_scale`, `k_scale`, `lambda_scale`)                                      | $\mathbb{R}^{241 \times 480}$               |

### Finite-Element Discretization and Training

| Symbol                                            | Description                                                                                                                      | Units / Value                                                                                                          |
| :------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- |
| $\Delta\theta, \Delta\phi$                        | Regular grid spacing (`d_lon`, `d_lat`)                                                                                          | $0.75^\circ = \pi/240\text{ rad}$                                                                                      |
| $\Delta s_\theta(\phi),\; \Delta s_\phi$          | Physical zonal ($R\cos\phi\,\Delta\theta$) and meridional ($R\,\Delta\phi$) grid spacings                                        | $\text{m}$                                                                                                             |
| $N_\phi, N_\theta;\; N_{\text{node}}$             | Number of latitude rows ($241$), longitude columns ($480$), and total nodes ($N_\phi N_\theta$)                                  | $115{,}680$ nodes                                                                                                      |
| $C_h(\boldsymbol{\xi}, t)$                        | Discrete Galerkin finite-element concentration field in $V_h$                                                                    | $\mu\text{g}\,\text{m}^{-3}$                                                                                           |
| $T, T_1, T_2;\; \widehat{T}$                      | Spherical triangular element (north/south-based) and its $(\theta, \phi)$-footprint                                              | —                                                                                                                      |
| $h_\phi,\; \chi$                                  | Signed element latitude step $\phi_{\text{vert}} - \phi_{\text{base}} = \pm\Delta\phi$ and indicator $\mathbb{I}(h_\phi > 0)$    | $\text{rad},\; \{0, 1\}$                                                                                               |
| $N_i$ ($i \in \{A, B, C\}$)                       | Continuous piecewise-linear ($P_1$) nodal Lagrange basis functions                                                               | dimensionless                                                                                                          |
| $\mathbf{g}_\theta, \mathbf{g}_\phi$              | Element vectors of constant parametric basis derivatives $(\partial_\theta N_i)$, $(\partial_\phi N_i)$                          | $\text{rad}^{-1}$                                                                                                      |
| $q \in \{BC, CA, AB\};\; \hat{w}_q$               | Three edge-midpoint quadrature nodes on triangle $T$ and normalized weights ($\sum_q \hat{w}_q = 1$, $\hat{w}_q = \tfrac{1}{3}$) | —, dimensionless                                                                                                       |
| $w_T,\; W_T$                                      | Parametric weight $\frac{\Delta\theta\Delta\phi}{6}$ and spherical-area weight $\frac{R^2\Delta\theta\Delta\phi}{6}$             | $\text{rad}^2,\; \text{m}^2$                                                                                           |
| $\alpha_T,\; \beta_T$                             | Integrated zonal ($\sec\phi$-weighted) and meridional ($\cos\phi$-weighted) stiffness weights                                    | $\text{m}^2\,\text{s}^{-1}\,\text{rad}^2$                                                                              |
| $\tilde{\alpha}_T,\; \tilde{\beta}_T$             | Normalized directional element conductances ($\alpha_T/\Delta\theta^2$, $\beta_T/\Delta\phi^2$)                                  | $\text{m}^2\,\text{s}^{-1}$                                                                                            |
| $s_{q, j}$                                        | Projected advective rate at midpoint $q$ for basis $j$                                                                           | $\text{m}^2\,\text{s}^{-1}\,\text{rad}^{-1}$                                                                           |
| $\boldsymbol{\gamma}_T,\; \boldsymbol{\eta}_T$    | Element zonal and meridional advective flux vectors                                                                              | $\text{m}^2\,\text{s}^{-1}$                                                                                            |
| $M,\; D,\; A$                                     | Globally assembled lumped mass, diffusion, and advection matrices                                                                | $\text{m}^2,\; \text{m}^2\,\text{s}^{-1},\; \text{m}^2\,\text{s}^{-1}$                                                 |
| $\mathbf{C}^n,\; \mathbf{S}^n,\; \mathbf{r}^n$    | Nodal concentration, source/sink, and spatial residual $\mathbf{r} = -(A+D)\mathbf{C}$ vectors                                   | $\mu\text{g}\,\text{m}^{-3},\; \mu\text{g}\,\text{m}^{-3}\,\text{s}^{-1},\; \mu\text{g}\,\text{m}^{-1}\,\text{s}^{-1}$ |
| $\mathbf{L}^n,\; \boldsymbol{\lambda}^n,\; \odot$ | Nodal production vector, first-order removal vector, and element-wise (Hadamard) product                                         | $\mu\text{g}\,\text{m}^{-3}\,\text{s}^{-1},\; \text{s}^{-1},\; \text{—}$                                               |
| $\omega_{i,j},\; \mathcal{L}_n,\; \delta$         | Normalized lumped-area nodal weights, area-weighted Smooth L1 loss, and Huber threshold                                          | dimensionless, $\mu\text{g}\,\text{m}^{-3}$, $1.0\,\mu\text{g}\,\text{m}^{-3}$                                         |
