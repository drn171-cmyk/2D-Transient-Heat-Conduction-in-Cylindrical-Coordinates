This repository contains a numerical solver for 2D transient heat conduction within a cylindrical sector using Finite Difference Methods (FDM). It calculates temperature distributions over time and evaluates heat dissipation rates across different boundaries.

## Physical Domain and Boundary Conditions
* **Geometry:** 90-degree cylindrical sector (r, phi).
* **Face 1 (phi = 0):** Constant temperature (100°C).
* **Face 2 (phi = pi/2):** Constant temperature (50°C).
* **Outer Face (r = b):** Constant temperature (0°C).

## Numerical Approach
* **Method:** Implicit Finite Difference Scheme.
* **Solver:** Iterative method with a defined convergence tolerance (1e-5).
* **Singularity Handling:** Specialized node updating at the center (r = 0) to prevent coordinate singularities.
* **Analysis:** Calculates boundary heat dissipation rates using Fourier's Law of Heat Conduction.

## Key Features
* Investigates the effect of grid resolution ($N=10, 25, 50$) on the radial temperature profile.
* Visualizes the final 2D temperature distribution using polar contour plots.
* Computes heat flux ($W/m$) across all boundaries.

## How to Run
1. Install dependencies: `pip install numpy matplotlib`
2. Run the simulation: `python heat_conduction_2d.py`
