# Technical Audit: Rank Inversion and Dynamic Error Amplification in Cylindrical Galerkin ROM

## 1. Executive Summary & Core Discovery

This audit inspects the mathematical and thermophysical origins of **Rank Inversion** in the 2D Axisymmetric Cylindrical POD-Galerkin Reduced Order Model (ROM) for the ALTAYR Packed Bed Thermal Energy Storage (PBTES).

### Key Findings:
- **Radial Biot Number**: $Bi_r = 1.5879 \approx 1.59$ (Governing regime: intermediate conjugate conduction-loss where steep boundary layers develop near the vessel wall $r = R$).
- **Off-Diagonal Dissipative Cross-Coupling**: In operator $\mathbf{L}$, the mode 1-to-mode 3 coupling $|L_{31}| = 1.7246e-05\text{ s}^{-1}$ is **2.02x** larger than the mode 1 self-dissipation $|L_{11}| = 8.5206e-06\text{ s}^{-1}$.
- **The Rank Inversion Phenomenon**:
  * While static POD projection error decreases monotonically from Rank 1 ($17.11\text{ K}$) to Rank 2 ($6.79\text{ K}$) and Rank 3 ($4.28\text{ K}$),
  * The **dynamic active RMSE exhibits rank inversion**: Rank 2 achieves **$28.53\text{ K}$** while Rank 3 degrades to **$59.85\text{ K}$** (+109.8% error increase).
  * In the full 94.9-hour cycle, Rank 3 error amplifies by **$30.50\times$** over static truncation ($130.55\text{ K}$ dynamic vs $4.28\text{ K}$ static), whereas Rank 2 amplifies by only $10.01\times$ ($67.99\text{ K}$).

---

## 2. Autonomous Dissipation Operator $\mathbf{L}$ Inspection

The autonomous dissipation matrix $\mathbf{L}$ accounts for 2D thermal conduction (axial $\alpha_z \partial_{zz}$ and radial $\alpha_r \Delta_r$) projected onto the orthonormal cylindrical POD modes $\Phi_m(r, z)$ under the cylindrical volume quadrature metric $\mathbf{W}_{2d}$:

```
  [-8.52060357e-06, -1.41665777e-06, -1.77143619e-05]
  [-1.58951237e-06, -1.51843564e-05, +7.27263838e-06]
  [-1.72462526e-05, +6.93577637e-06, -7.27665891e-05]
```

### Matrix Entries and Spectral Properties:
- **$L_{11} = L[0, 0]$**: `-8.52060357e-06` $\text{s}^{-1}$ (Decay timescale $\tau_1 \approx 32.60\text{ h}$)
- **$L_{31} = L[2, 0]$**: `-1.72462526e-05` $\text{s}^{-1}$ (Cross-coupling from axial bulk mode 1 into radial mode 3)
- **$L_{33} = L[2, 2]$**: `-7.27665891e-05` $\text{s}^{-1}$ (Decay timescale $\tau_3 \approx 3.82\text{ h}$)
- **Coupling Ratio $|L_{31}| / |L_{11}|$**: **`2.0241`** (~2.02x)
- **Eigenvalues $\lambda(\mathbf{L})$ [$\text{s}^{-1}$]**: `[-7.789183e-05, -1.540545e-05, -3.174268e-06]`
- **Spectral Abscissa $\max \mathrm{Re}(\lambda(\mathbf{L}))$**: `-3.174268e-06` $\text{s}^{-1}$ (Strictly negative, dissipative stability verified: **True**)
- **Condition Number $\kappa(\mathbf{L})$**: `24.5419`

---

## 3. Radial Biot Number and Heat Transfer Physics

The ALTAYR packed bed containment is characterized by the following thermophysical properties:
- Internal Radius $R = 0.2500\text{ m}$
- Overall Wall Loss Coefficient $U_{\text{wall}} = 0.5021\text{ W/(m}^2\cdot\text{K)}$
- Bed Volumetric Heat Capacity $(\rho c)_b = 1.5120e+06\text{ J/(m}^3\cdot\text{K)}$
- Radial Effective Thermal Diffusivity $\alpha_r = 5.2282e-08\text{ m}^2/\text{s}$

### Conduction-Loss Calculation:
$$
k_{\text{eff}, r} = (\rho c)_b \alpha_r = (1.5120e+06) \times (5.2282e-08) = 7.905038e-02\text{ W/(m}\cdot\text{K)}
$$
$$
Bi_r = \frac{U_{\text{wall}} R}{k_{\text{eff}, r}} = \frac{0.5021 \times 0.2500}{7.905038e-02} = 1.587911 \approx 1.59
$$

### Thermophysical Significance:
- Because $Bi_r \approx 1.59 > 0.1$, the system is in the **intermediate Biot regime**. The internal radial thermal conduction resistance ($R_{\text{cond}} \sim R / k_{\text{eff},r}$) is greater than the external containment wall convection-loss resistance ($R_{\text{wall}} \sim 1 / U_{\text{wall}}$).
- Consequently, steep radial thermal gradients form between the core ($r = 0$) and boundary ($r = R$).
- POD Mode 3 represents precisely this boundary-layer thermal profile. However, because $Bi_r \sim 1.59$, any residual discrepancy in the boundary loss vector $\mathbf{B}_{\text{wall}}$ or ambient driving temperature creates persistent modal forcing.

---

## 4. Static Truncation vs Dynamic Forward Error Amplification

| Rank $r$ | Static POD Truncation RMSE [K] | Dynamic Vol RMSE (Active) [K] | Active Amplification Factor | Dynamic Vol RMSE (Global) [K] | Global Amplification Factor | Inversion Flag |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 17.11 | 56.41 | **3.30x** | 64.03 | **3.74x** | Nominal |
| 2 | 6.79 | 28.53 | **4.20x** | 67.99 | **10.01x** | Nominal |
| 3 | 4.28 | 59.85 | **13.98x** | 130.55 | **30.50x** | **RANK INVERSION** |

### Detailed Breakdown by Operational Phase:
- **Rank 1**: Static $17.11\text{ K} \rightarrow$ Dynamic Active $56.41\text{ K}$ (**$3.30\times$** amplification). Global full-record: $64.03\text{ K}$ ($3.74\times$).
- **Rank 2**: Static $6.79\text{ K} \rightarrow$ Dynamic Active $28.53\text{ K}$ (**$4.20\times$** amplification). Global full-record: $67.99\text{ K}$ ($10.01\times$).
- **Rank 3**: Static $4.28\text{ K} \rightarrow$ Dynamic Active $59.85\text{ K}$ (**$13.98\times$ / $\sim 14.0\times$** amplification). Global full-record: $130.55\text{ K}$ (**$30.50\times$ / $\sim 30.5\times$**).

---

## 5. Physical and Dynamical Origin of Rank Inversion

### Why Does Rank 3 Degrade Dynamic Performance?
1. **Strong Off-Diagonal Excitation ($|L_{31}| / |L_{11}| = 2.02$)**:
   Mode 1 stores over 95% of the total thermal variance. The large negative off-diagonal entry $L_{31} = -1.7246 \times 10^{-5}$ acts as a continuous energy pump, transferring energy from the massive axial thermal wavefront into the radial boundary mode $a_3$.
2. **Timescale Disparity & High Stiffness**:
   Mode 3 exhibits a rapid dissipative timescale ($\tau_3 \sim 3.8\text{ h}$) compared to Mode 1 ($\tau_1 \sim 32.6\text{ h}$). During long unforced standby periods (66.8 hours of natural cooling), mode 3 acts as a high-gain transmitter of any steady-state bias in the boundary loss modeling, driving standby RMSE from $73.09\text{ K}$ (Rank 2) to $148.87\text{ K}$ (Rank 3).
3. **Optimal Model Order Compromise**:
   - **Rank 2 is the dynamic sweet spot** for unassisted autonomous ODE forward integration (Active RMSE $28.53\text{ K}$, well below Path D anchor $44.24\text{ K}$).
   - **Rank 3 requires feedback correction or closed-loop state estimation** (e.g., Extended Kalman Filtering) to prevent open-loop drift of the sensitive radial boundary mode.

---

## 6. Verification & Quality Checklist
1. **Units & Dimensional Consistency**: Explicit SI units verified across all physical parameters ($R\in[\text{m}]$, $U_{\text{wall}}\in[\text{W/(m}^2\cdot\text{K)}]$, $k_{\text{eff},r}\in[\text{W/(m}\cdot\text{K)}]$, $Bi_r\in[-]$).
2. **Matrix L Dissipativity**: All eigenvalues have negative real parts ($\max \mathrm{Re}(\lambda) = -3.1743 \times 10^{-6}\text{ s}^{-1} < 0$).
3. **Numerical Concordance**: Exact match with benchmark reports `a3_cylindrical_galerkin_report.md` and `a4_cylindrical_benchmark_report.md`.
