# Authoritative Thermophysical Parameter Baseline · ALTAYR PBTES Facility
## Reference: `output/text/r1_thermophysical_properties.md` · Resolves Audit Finding F-09
### Status: VERIFIED · Physics-First First Law Baseline · `# @verified: physics-consistent`

| Symbol | Parameter Description | Value | Uncertainty | SI Units | Physical / Mathematical Formulation |
|:---:|:---|:---:|:---:|:---:|:---|
| $\varepsilon$ | Bed void fraction (porosity) | **0.4** | ±0.02 | [-] | Ratio of interstitial void volume to total storage vessel volume |
| $d_p$ | Equivalent ceramic pebble diameter | **15** | ±0.5 | [mm] | Mean Sauter equivalent spherical diameter of ceramic packing pebbles |
| $\rho_s$ | Ceramic solid density | **2400** | ±25.0 | [kg/m^3] | Apparent particle density of sintered alumina/silicate ceramics |
| $c_s$ | Ceramic solid specific heat capacity | **1050** | ±20.0 | [J/(kg K)] | Mean solid specific heat evaluated across operating range (20–600 °C) |
| $(\rho c)_b$ | Effective bed volumetric heat capacity | **1.5120e+06** | ±50000.0 | [J/(m^3 K)] | (1 - \varepsilon)\rho_s c_s + \varepsilon \rho_f c_f (porous mixture average) |
| $C_{\text{bed}}$ | Total bed lumped heat capacitance | **148.4403** | ±5.0 | [kJ/K] | (\rho c)_b V_{\text{tank}} |
| $M_s$ | Total solid packing ceramic mass | **141.3717** | ±3.0 | [kg] | (1 - \varepsilon)\rho_s V_{\text{tank}} |
| $R$ | Inner vessel radius | **0.25** | ±1.00e-03 | [m] | Internal radius of cylindrical storage container |
| $H$ | Active packed-bed height | **0.5** | ±2.00e-03 | [m] | Axial span between upper (A0) and lower (A10) distributor plates |
| $V_{\text{tank}}$ | Storage vessel total volume | **0.0982** | ±5.00e-04 | [m^3] | \pi R^2 H |
| $A_{\text{wall}}$ | Lateral cylindrical wall area | **0.7854** | ±5.00e-03 | [m^2] | 2 \pi R H |
| $\lambda_{\text{wall}}$ | Containment wall loss rate constant | **2.6566e-06** | ±1.00e-07 | [s^-1] | First-principles exponential loss coefficient from passive standby decay |
| $UA_{\text{wall}}$ | Containment shell thermal conductance | **0.3944** | ±0.015 | [W/K] | C_{\text{bed}} \lambda_{\text{wall}} = (\rho c)_b V_{\text{tank}} \lambda_{\text{wall}} |
| $U_{\text{wall}}$ | Overall shell heat transfer coefficient | **0.5021** | ±0.02 | [W/(m^2 K)] | UA_{\text{wall}} / A_{\text{wall}} |
| $T_{\text{amb}}$ | Ambient reference temperature | **20** | ±1.0 | [°C] | Standard environmental reference dead state temperature (293.15 K) |

### Fluid (Atmospheric Air) Thermophysical Correlations:
- **Specific Heat Capacity:** $c_{pf}(T) = 1005.0 + 0.05 \cdot (T - 293.15)\text{ [J/(kg K)]}$
- **Equation of State Density:** $\rho_f(T) = \frac{P_{\text{amb}}}{R_{\text{air}} T}\text{ [kg/m}^3\text{]}$ ($P_{\text{amb}} = 101{,}325\text{ Pa}$, $R_{\text{air}} = 287.058\text{ J/(kg K)}$)
