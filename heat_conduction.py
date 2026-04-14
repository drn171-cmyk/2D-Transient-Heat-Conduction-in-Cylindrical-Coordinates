"""
2D Radial Heat Conduction Analysis
Numerical solution of heat dissipation and temperature profiles
using finite difference methods in polar coordinates.
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Define Physical and Geometric Constants ---
b = 0.025               # Outer radius (m)
t_1 = 100.0             # Temperature at Face 1 (C)
t_2 = 50.0              # Temperature at Face 2 (C)
t_3 = 0.0               # Temperature at outer boundary (C)
phi_max = math.pi / 2   # Angular sector (90 degrees)
alpha = 1.0             # Thermal diffusivity
total_time = 0.005      # Total simulation time
M = 25                  # Angular grid points
K = 50                  # Time steps
max_iter = 100          # Maximum iterations for implicit solver
tolerance = 1e-5        # Convergence tolerance

# --- 2. Parameters for Mesh Refinement ---
n_list = [10, 25, 50]
results = []
r_arrays = []

print("Starting 2D Heat Conduction Simulation...")

# --- 3. Main Loop for Different Radial Grid Sizes ---
for N in n_list:
    delta_r = 1 / (N - 1)
    delta_phi = phi_max / (M - 1)
    delta_t = total_time / (K - 1)
    
    tau = b**2 / alpha
    alpha_prime = (b**2 / alpha) / tau
    
    r = np.linspace(0, 1, N)
    phi = np.linspace(0, phi_max, M)
    
    # Initialize Temperature Matrix [Radius, Angle, Time]
    T = np.zeros((N, M, K))
    T[:, :, 0] = 0
    
    # Apply Boundary Conditions
    T[:, 0, :] = t_1
    T[:, M-1, :] = t_2
    T[N-1, :, :] = t_3
    
    # Corner averaging to prevent singularities
    T[N-1, 0, :] = (t_1 + t_3) / 2
    T[N-1, M-1, :] = (t_2 + t_3) / 2
    
    for k in range(0, K - 1):
        T[:, :, k+1] = np.copy(T[:, :, k])
        
        for iteration in range(max_iter):
            max_error = 0.0
            
            for i in range(1, N - 1):
                for j in range(1, M - 1):
                    Ar = delta_t / (2 * alpha_prime * delta_r**2)
                    Br = delta_t / (4 * alpha_prime * r[i] * delta_r)
                    Cphi = delta_t / (2 * alpha_prime * (r[i]**2) * (delta_phi**2))
                    
                    rhs = (T[i, j, k] * (1 - 2*Ar - 2*Cphi) + 
                           T[i+1, j, k] * (Ar + Br) + 
                           T[i-1, j, k] * (Ar - Br) + 
                           T[i, j+1, k] * Cphi + 
                           T[i, j-1, k] * Cphi)
                           
                    lhs_neighbors = (T[i+1, j, k+1] * (Ar + Br) + 
                                     T[i-1, j, k+1] * (Ar - Br) + 
                                     T[i, j+1, k+1] * Cphi + 
                                     T[i, j-1, k+1] * Cphi)
                    
                    t_new = (rhs + lhs_neighbors) / (1 + 2*Ar + 2*Cphi)
                    
                    error = abs(t_new - T[i, j, k+1])
                    if error > max_error:
                        max_error = error
                        
                    T[i, j, k+1] = t_new
                    
            # Central Node (r=0) updating
            sum_neighbors = np.sum(T[1, :, k+1] - T[0, 0, k+1])
            T[0, :, k+1] = T[0, 0, k+1] + (4 * alpha_prime * delta_t / (M * delta_r**2)) * sum_neighbors
            
            if max_error < tolerance:
                break
                
    results.append(T[:, :, -1])
    r_arrays.append(r)

# --- 4. Plotting Comparative Graphs ---
plt.figure(figsize=(10, 6))
mid_angle_index = M // 2

for idx, N in enumerate(n_list):
    plt.plot(r_arrays[idx], results[idx][:, mid_angle_index], marker='o', linestyle='-', label=f'N={N}')

plt.title('Radial Temperature Profile Comparison (phi = pi/4)')
plt.xlabel('Dimensionless Radius (r/b)')
plt.ylabel('Temperature (°C)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# --- 5. Calculating Heat Dissipation (Fourier's Law) ---
t_final = results[-1]
r_dim = r_arrays[-1] * b
delta_r_dim = (1 / (50 - 1)) * b
k_cond = 1.0  # Thermal conductivity (W/mK)

# Heat Dissipation from First Face (phi = 0)
dt_dphi_1 = (t_final[1:, 1] - t_final[1:, 0]) / delta_phi
q_flux_1 = (k_cond / r_dim[1:]) * dt_dphi_1
q_1 = np.trapz(q_flux_1, r_dim[1:])

# Heat Dissipation from Second Face (phi = pi/2)
dt_dphi_2 = (t_final[1:, -1] - t_final[1:, -2]) / delta_phi
q_flux_2 = -k_cond * (1 / r_dim[1:]) * dt_dphi_2
q_2 = np.trapz(q_flux_2, r_dim[1:])

# Heat Dissipation from Outer Surface (r = b)
dt_dr_3 = (t_final[-1, :] - t_final[-2, :]) / delta_r_dim
q_flux_3 = -k_cond * dt_dr_3
q_3 = np.trapz(q_flux_3, dx=b * delta_phi)

print("\n" + "="*50)
print("   HEAT DISSIPATION RESULTS (N=50, k=1 W/mK)")
print("="*50)
print(f"Face 1 (phi=0, 100°C)     : {q_1:.4f} W/m")
print(f"Face 2 (phi=pi/2, 50°C)   : {q_2:.4f} W/m")
print(f"Outer Face (r=b, 0°C)     : {q_3:.4f} W/m")
print("="*50)

# --- 6. Plotting Final Temperature Polar Contour ---
r_mesh, phi_mesh = np.meshgrid(r_arrays[-1] * b, np.linspace(0, phi_max, M), indexing='ij')

fig, ax = plt.subplots(subplot_kw=dict(projection='polar'), figsize=(8, 6))
contour = ax.contourf(phi_mesh, r_mesh, t_final, cmap='jet', levels=30)
ax.set_thetamin(0)
ax.set_thetamax(90)
plt.colorbar(contour, label='Temperature (°C)')
plt.title('Final Temperature Distribution (N=50)\n', pad=20)
plt.show()
