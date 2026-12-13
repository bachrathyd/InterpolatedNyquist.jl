# Examples

`InterpolatedNyquist.jl` handles a wide variety of dynamical systems.

## 1. Standard 4th-Order Delayed System
A common benchmark for delay-induced instability in high-order systems.

```julia
using InterpolatedNyquist
using GLMakie

# Define characteristic equation: λ^4 + λ^2 + ... + P*exp(-τλ)
function D_4th(λ::T, p) where T
    P, D = p
    τ = T(0.5); ζ = T(0.02)
    return (T(0.03) * λ^4 + λ^2 + T(2) * ζ * λ + one(T) + P * exp(-τ * λ) + D * λ * exp(-τ * λ))
end

# Multi-threaded parameter sweep
Pv = LinRange(-2.0, 4.0, 60)
Dv = LinRange(-2.0, 5.0, 50)
params_vec = vec([(p, d) for p in Pv, d in Dv])

Z_ints, Z_raws, min_Ds, σ_ests, ω_crits = calculate_unstable_roots_p_vec(D_4th, params_vec)
```

## 2. Neutral Delay Differential Equations (NDDE)
Systems where the derivative depends on delayed derivatives. These systems often have infinitely many unstable roots and require robust solvers.

```julia
function D_neutral(λ::T, p) where T
    k, τ = p
    return λ + T(1.0) + k * λ * exp(-τ * λ)
end

p = (0.5, 1.0)
Z, _ = calculate_unstable_roots_direct(D_neutral, p)
```

## 3. Extracting Characteristic Equations from State-Space Models
If you have a DDE defined in the `DifferentialEquations.jl` format, you can extract its characteristic equation $D(\lambda, p)$ at any point.

```julia
using InterpolatedNyquist
using StaticArrays

# Turning model: d²x/dt² + 0.1 dx/dt + x = p * x(t - 0.5)
function turning_model(u, h, p, t)
    return SA[u[2], -u[1] - 0.1*u[2] + p[1]*h(p, t-0.5)[1]]
end

# Evaluate D(1.0 + 1.0im) for the parameter p = [2.0]
λ_test = 1.0 + 1.0im
p_test = [2.0]
D_val = get_D_from_model(turning_model, λ_test, p_test, Val(2))
```

## 4. Stability Boundary Refinement (MDBM)
For high-precision boundary tracing without high-resolution global grids.

```julia
using InterpolatedNyquist          # uses MultiDimensionalBisectionMethod.jl v1.2

# Axis list for parameters (P, D, ω): plain tick vectors or `:name => ticks` pairs
axlist = (:P => LinRange(-2.0, 4.0, 13), :D => LinRange(-2.0, 5.0, 15), :ω => LinRange(0.0, 100.0, 21))
ω_coars = LinRange(0.0, 100.0, 50)

# Automatic enrichment and triangulation
boundary_mdbm, p_uniq, Ncirc, mesh_points, mesh_faces, mesh_colors, edge2plot_xyz = 
    argument_principle_solver_with_MDBM(D_4th, axlist, ω_coars)
```

### Boundary by the dominant-root objective, uniform or adaptive

```julia
ax2 = (:P => LinRange(-1.5, 2.0, 20), :D => LinRange(-0.5, 2.5, 20))
# uniform: every bracketing cell is halved Niter times
res = sensitivity_mapping_with_MDBM(D_4th, ax2; backend = :unwrap, n_power_max = 4, Niter = 4)
# adaptive: cells are halved only while the estimated point error exceeds abstol
# (relative to the box width); keep abstol <= 1e-3, looser values can lose lobe branches
res = sensitivity_mapping_with_MDBM(D_4th, ax2; backend = :unwrap, n_power_max = 4, Niter = 8, abstol = 3e-4)
```

### Stable region with the dominant real part as colour

The region mode of MDBM (`f = nothing`, a constraint, side data) refines only the cells cut by
the stability boundary and interpolates σ of the dominant root inside:

```julia
reg = stability_region_with_MDBM(D_4th, ax2; backend = :unwrap, n_power_max = 4, abstol = 1e-3)
reg.R.points, reg.R.simplices          # triangulated stable region
reg.σ                                  # dominant real part at reg.R.points
inside, σ = locate_in_region(reg, 0.5, 1.0)
```

On the paper examples this classifies stable/unstable as accurately as a 160×160 grid with
11–37× fewer evaluations; an accurate interior colour (`sidedatatol > 0`) costs about as many
evaluations as a grid of the same accuracy (`benchmark/mdbm/README.md`).

## 6. Root Refinement
The tracked root estimate is refined by default; refinement costs only a few
percent of the phase integration, so there is no reason to switch it off.

```julia
# Newton-Raphson, 4 steps -- the DEFAULT (cheapest and most accurate)
zi, zr, md, es, wc = calculate_unstable_roots_direct(D_4th, (1.0, 0.5))

# Taylor (Poly-3): more conservative when the seed is poor -- it picks the
# nearest root of a local cubic instead of following the Newton flow
zi, zr, md, es, wc = calculate_unstable_roots_direct(D_4th, (1.0, 0.5),
    refinement_method=:Polynomial, refinement_degree=3)

# :Linear returns the unrefined tracked estimate
zi, zr, md, es, wc = calculate_unstable_roots_direct(D_4th, (1.0, 0.5),
    refinement_method=:Linear)

# Post-processing individual root estimates
initial_root = es + 1im * wc
refined_root = refine_roots(D_4th, (1.0, 0.5), initial_root; method=:Newton, steps=4)
```

!!! note "The dominant root away from the boundary"
    The *deepest* |D| minimum belongs to the rightmost root near the stability
    boundary, but a different branch may dip deeper elsewhere. When the true
    dominant root is needed across a whole chart, track several minima, refine
    all of them and take the maximal real part:

    ```julia
    zi, zr, md, es, wc = calculate_unstable_roots_direct(D_4th, (1.0, 0.5);
        n_roots_to_track=10)
    sigma_dominant = maximum(filter(isfinite, es))
    ```
