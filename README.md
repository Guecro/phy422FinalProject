# Evaluating Symplectic and Non-Symplectic Integrators in Classical Hamiltonian Systems

### 1 Overview and Theoretical Background

A Hamiltonian system is a physical system whose time evolution is governed by by canonical coordinates, generalized position $q$ and generalized momentum $p$, and a scalar Hamiltonian function $H(q, p)= T(p) + V(q)$ representing the total energy of the system. In conservative classical systems, such as ideal pendulums or celestial orbits, two fundamental dynamic properties hold. First, the total energy remains strictly cosntant along physical trajectories, meaning the time derivative of the Hamiltonian is zero. Second, the phase-space flow genetated by the Hamiltonian preserces the canonical differential 2-form, a property known as Liouville's Theorem. Geometrically, this means that while an ensemble of initial conditions in phase space may stretch or deform over time, its total encolosed volume or area is stricly invariant.

When integrating Hamiltonian equations of motion numerically, continuous time is discretized into finite time steps $\Delta t$. Standard differential equation solvers treat the Hamiltonian system as a generic set of ordinary differential equations, entirely neglecting the underlying geometric structure of phase-space. Non-symplectic integrators, such as the Explicit Euler method ro the classical fourth-order Runge-Kutta (RK4) method, do not preserve the symplectic canonical structure. At each time step, truncation errors systematically violate phase-space volume conservation. Over long integration scales, these local errors accumulate unidirectionally, manifesting as non-physical energy drift where the simulations exhibits spurious damping or artificial exponential explosion. In constrast, symplectic integrators, such as Symplectic Euler or Velocity Verlet, are explicitly constructed as canonical transformations at each step. Rather than solving the exact Hamiltonian approximately, symplectic algorithms exactly solve a nearby shadow Hamiltonian. As a consequence, energy errors remain strictly bounded within a narrow band for arbitrarily long time spans without long-term numerical dissipation.

### 2 Numerical Schemes Under Investigation

We analyze four numerical integrators implemented in Python to constrast local precision against geometric fidelity. The Explicit Euler method serves as our non-symplectic, first-order baseline. It updates the state using the current time step's values, defined by $q_{n+1}=q_n+\frac{p_n}{m}\Delta t$ and $p_{n+1}=p_n-V'(q_n)\Delta$, which rapidly leads to exponential phase-space area growth. Conversely, the Symplectic Euler method modifies this approach slightly but profoundly by evaluating the position update using the newly calculated momentum: $p_{n+1}=p_n-V'(q_n)\Delta t$ followed by $q_{n+1}=q_n+\frac{p_{n+1}}{m}\Delta t$. This simple shift ensures the method stricly preserves phase-space area. To evaluate higher-order approaches, we also implement the Velocity Verlet (or Leapfrog) method, a second-order symplectic scheme widely used in molecular and orbital dynamics for its optimal balance of structure preservation and computational efficiency. Finally, the classical RK4 method is included as a standard high-order, non-symplectic benchmark; while it offers extremly low local error per step, it inevitable exhibits continuous, unbound energy drift over long integration horizons.

### 3 Physical Systems and Analytical Solutions

To evaluate these methods, we investigate three classical systems ranging from simple benchmarks to nonlinear phase-space dynamics. The first is the Simple Harmonic Oscillator, a one-dimensional analytical benchmark governed by the Hamiltonian $H(q, p) = \frac{p^2}{2m} + \frac{1}{2}kq^2$. The analytical solutions are exact sinusoids, taking the form

$$q(t)=A\cos\left(\omega t+\phi\right),\quad p(t)=-m\omega A\sin\left(\omega t +\phi\right),$$

where $\omega=\sqrt{k/m}$. This system provides a clean, easily verifiable baseline to quantify global energy drift and observe phase-space trajectory spiraling.

The second system is the Planar Kepler Problem, serving as a two-dimensional central-force benchmark. It is defined by the Hamiltonian

$$H(x,y, p_x, p_y) = \frac{p_x^2+p_y^2}{2m}-\frac{GMm}{\sqrt{x^2+y^2}}.$$

The exact physical trajectory follows a closed Keplerian ellipse with conserved angular momentum and a strictly conserved Laplace-Runge-Lenz vector. By simulating this system, we can demonstrate how non-symplectic schemes artificially induce non-physical perihelion precession or orbital decay over thousands of revolutions, whereas symplectic schemes successfully maintain stable, closed orbits.

The third system introduces nonlinear phase-space topology via the Nonlinear Pendulum, governed by

$$H(q,p) = \frac{p^2}{2mL^2}-mgL\cos(q).$$

Unlike the harmonic oscillator, the pendulum's period depends strongly on its amplitude, and its phase-space contains a separatrix that distinctly divides librational (oscillatory) from rotational motion. This system allow sus to evaluate how each integrator preserves intricate phase-space loops and stability regions nera nonlinear resonance boundaries.

### 4 Project Deliverables and Computational Pipeline

The final output of this project will consist of modular Python scripts utilizing NumPy, Scipy, and Matplotlib to implement the four integrators across all three physical systems. These scripts will generate quantitative diagnostics and visualizations, focusing heavily on relative energy error plots, and phase-space trajectory plots demonstrating area preservation versus spiral divergence. These computational results will culminate in a comprehensive Beamer presentation detailing the theoretical derivations, analytical solutions, numerical benchmarks, and real-world implications of structure-preserving algorithms in Classical Mechanics.