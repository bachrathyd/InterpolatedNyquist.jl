# Core logic for Method 1: MDBM Enrichment
# This file is part of InterpolatedNyquist.jl

using Statistics
using DSP: unwrap
using DelaunayTriangulation
using GeometryBasics
using Interpolations

"""
    calculate_encirclement_number(D_values, omega_values; n_power_max=0)

Calculates the number of encirclements of the origin for a given list of complex values `D_values`
corresponding to a list of frequencies `omega_values`.
"""
function calculate_encirclement_number(D_values::AbstractVector{<:Complex}, omega_values::AbstractVector{<:Real}; n_power_max::Real=0)
    if length(D_values) != length(omega_values)
        error("D_values and omega_values must have the same length.")
    end
    if length(D_values) < 2
        return Float64(n_power_max / 2)
    end

    # Sort by omega to trace the path correctly
    perm = sortperm(omega_values)
    omega_sorted = omega_values[perm]
    D_sorted = D_values[perm]

    # Filter unique omega values
    mask = unique(i -> omega_sorted[i], 1:length(omega_sorted))
    omega_unique = omega_sorted[mask]
    D_unique = D_sorted[mask]

    if length(D_unique) < 2
        return Float64(n_power_max / 2)
    end

    # Calculate phase and unwrap to get continuous phase change
    angles = angle.(D_unique)
    unwrapped_angles = unwrap(angles)
    total_phase_change = unwrapped_angles[end] - unwrapped_angles[1]

    # Number of encirclements
    N = -total_phase_change / (2π)

    # Add contribution from poles at infinity
    return N + n_power_max / 2
end

"""
    calculate_encirclement_number(D_func, omega_values, p; n_power_max=0, σ=0.0)

Calculates the number of encirclements by evaluating a characteristic equation `D_func(λ, p)` where `λ = σ + 1im * ω`.
"""
function calculate_encirclement_number(D_func::Function, omega_values::AbstractVector{<:Real}, p; n_power_max::Real=0, σ=0.0)
    D_complex = [D_func(σ + 1im * ω, p) for ω in omega_values]
    return calculate_encirclement_number(D_complex, omega_values; n_power_max=n_power_max)
end

"""
    argument_principle_with_MDBM(D_func, mdbm, omega_coars; σ=0.0, n_power_max=nothing)

Enriches a coarse grid evaluation of the argument principle with MDBM results.
Assumes the last axis of the MDBM problem is ω.

`n_power_max` is the leading order of `D`. Pass it when it is known -- it is
then exact, it is used for every parameter point, and the per-point estimation
is skipped entirely. Leave it as `nothing` to have it estimated at each
parameter point via [`get_n_power_max`](@ref).
"""
function argument_principle_with_MDBM(D_func, mdbm, omega_coars; σ=0.0, n_power_max=nothing)
    # 1. Get data from MDBM
    D_re_im = getevaluatedfunctionvalues(mdbm)
    D_comp = [D[1] + 1im * D[2] for D in D_re_im]

    xyz_val = getevaluatedpoints(mdbm)
    
    # Assume the last axis is omega
    n_axes = length(xyz_val)
    p_axes = xyz_val[1:n_axes-1]
    omega_vals = xyz_val[n_axes]

    # 2. Group results by parameter collection for efficiency
    grouped_results = Dict{Any, Vector{Tuple{Float64, ComplexF64}}}()
    for i in 1:length(omega_vals)
        # Handle different parameter collection types
        p_val = if n_axes > 2
             Tuple(a[i] for a in p_axes)
        else
             p_axes[1][i]
        end
        
        datapoint = (omega_vals[i], D_comp[i])
        if !haskey(grouped_results, p_val)
            grouped_results[p_val] = []
        end
        push!(grouped_results[p_val], datapoint)
    end

    p_uniq_keys = collect(keys(grouped_results))
    Ncirc = zeros(length(p_uniq_keys))

    # 3. Loop over unique parameter collections and calculate Ncirc
    for (i, p_val) in enumerate(p_uniq_keys)
        # a. Get MDBM results for this point
        mdbm_results = grouped_results[p_val]
        om_mdbm = getindex.(mdbm_results, 1)
        D_mdbm = getindex.(mdbm_results, 2)

        # b. Calculate D for the extra low-res points
        D_extra = [D_func(σ + 1im * ω, p_val) for ω in omega_coars]

        # c. The leading order: use the value the caller supplied, otherwise
        #    estimate it for this parameter set (see get_n_power_max).
        n_pow = n_power_max === nothing ? get_n_power_max(D_func, p_val, σ) :
                                          Float64(n_power_max)

        # d. Combine MDBM, extra, and symmetric points
        om_combined = vcat(om_mdbm, omega_coars)
        D_combined = vcat(D_mdbm, D_extra)
        om_full = vcat(om_combined, -om_combined)
        D_full = vcat(D_combined, conj.(D_combined))

        # e. Use the dedicated function to calculate encirclement number
        Ncirc[i] = calculate_encirclement_number(D_full, om_full; n_power_max=n_pow)
    end

    return p_uniq_keys, Ncirc
end

"""
    triangulation_of_MDBM_results(mdbm, p_uniq, color_values)

Triangulates the MDBM results for visualization using `color_values` for the mesh.
"""
function triangulation_of_MDBM_results(mdbm, p_uniq, color_values)
    xyz_sol = getinterpolatedsolution(mdbm)
    
    # Assuming 2 parameter dimensions for plotting
    pts_solution = [Point2f(xyz_sol[1][i], xyz_sol[2][i]) for i in 1:length(xyz_sol[1])]
    
    # Correctly handle p_uniq which might be Tuples
    pts_sampled = map(p_uniq) do p
        if p isa Tuple
            Point2f(p[1], p[2])
        else
            Point2f(p, 0.0)
        end
    end
    
    all_pts = vcat(pts_solution, pts_sampled)
    n_sol = length(pts_solution)

    DT1 = MDBM.connect(mdbm)
    edge2plot_xyz = [reduce(hcat, [i_sol[getindex.(DT1, 1)], i_sol[getindex.(DT1, 2)], fill(NaN, length(DT1))])'[:] for i_sol in xyz_sol]

    # 2. Triangulate with constraints
    const_edges = Set{Tuple{Int,Int}}(DT1)
    tri = triangulate(all_pts, segments=const_edges)

    # 3. Build a "Decomposed" Mesh
    mesh_points = Point2f[]
    mesh_faces = GeometryBasics.TriangleFace{Int}[]
    mesh_colors = Float32[]
    face_count = 0

    for T in each_triangle(tri)
        u, v, w = T
        u > 0 && v > 0 && w > 0 || continue

        # Calculate average color_values for this triangle (only for sampled points)
        vals = [color_values[idx-n_sol] for idx in (u, v, w) if idx > n_sol]

        if !isempty(vals)
            avg_c = Float32(mean(vals))
            push!(mesh_points, all_pts[u], all_pts[v], all_pts[w])
            push!(mesh_faces, GeometryBasics.TriangleFace(face_count * 3 + 1, face_count * 3 + 2, face_count * 3 + 3))
            append!(mesh_colors, [avg_c, avg_c, avg_c])
            face_count += 1
        end
    end
    return mesh_points, mesh_faces, mesh_colors, edge2plot_xyz
end

"""
    argument_principle_solver_with_MDBM(D_func, axlist, ω_coars; σ=0.0, n_power_max=nothing, Niter=4, solve_kwargs...)

Complete workflow for MDBM enrichment using brute-force evaluation for background.
`solve_kwargs` are passed to `MultiDimensionalBisectionMethod.solve!`.

`n_power_max`: the leading order of `D`; pass it when known, otherwise it is
estimated per parameter point. See [`calculate_unstable_roots_p_vec`](@ref).
"""
function argument_principle_solver_with_MDBM(D_func, axlist, ω_coars; σ=0.0, n_power_max=nothing, Niter=4,
                                             solve_kwargs...)
    
    function Dchar_foo_ReIm(p_all...)
        # Assume last parameter is ω, rest are p
        ω = p_all[end]
        p = if length(p_all) > 2 
            Tuple(p_all[1:end-1])
        else
            p_all[1]
        end
        D = D_func(σ + 1im * ω, p)
        return real(D), imag(D)
    end

    @info "Boundary Tracing (MDBM)"
    boundary_mdbm = MDBM.MDBMProblem(Dchar_foo_ReIm, axlist)
    MDBM.solve!(boundary_mdbm, Niter; verbosity=1, neighbourcheck=:end, normp=10.0, ncubetolerance=0.6,
                solve_kwargs...)

    @info "Stability Verification (Enrichment)"
    p_uniq, Ncirc = argument_principle_with_MDBM(D_func, boundary_mdbm, ω_coars; σ=σ,
        n_power_max=n_power_max)

    @info "Triangulation"
    mesh_points, mesh_faces, mesh_colors, edge2plot_xyz = triangulation_of_MDBM_results(boundary_mdbm, p_uniq, Ncirc)

    return boundary_mdbm, p_uniq, Ncirc, mesh_points, mesh_faces, mesh_colors, edge2plot_xyz
end

"""
    sensitivity_mapping_with_MDBM(D_func, axlist; σ=0.0, ω_max=nothing, Niter=4, n_roots=5,
                                  backend=:direct, abstol=nothing, solve_kwargs...)

HIGH-LEVEL: Uses the integration-based sensitivity metric (estimated σ) as the MDBM objective.
This provides the most robust and informative stability map.

The objective is built from the **dominant** root -- `n_roots` tracked minima of
`|D|`, all refined, maximal real part -- rather than from the single closest
minimum. The distinction is essential here, not cosmetic: the closest minimum
switches root branch wherever another mode overtakes it, so its `σ_est` jumps
discontinuously. MDBM fits a linear model within each cell and across such a
jump it produces a *spurious* zero, i.e. a phantom boundary point in the middle
of the stable domain. The dominant root passes through a branch crossing
continuously, so the objective is continuous and the traced set contains only
genuine boundary points. Pass `n_roots=1` to recover the old (cheaper,
discontinuous) behaviour.

Keywords:
- `backend`: `:direct` (adaptive phase ODE, [`calculate_unstable_roots_direct`](@ref);
  default `ω_max = 1e6`) or `:unwrap` (step-controlled phase march,
  [`calculate_unstable_roots_unwrap`](@ref); default `ω_max = 1e5`, 4–40× cheaper per point).
  `backend_kwargs` go to that function, e.g. `(hmax = 0.1, ωband = 6.0)`.
- `abstol`: `nothing` (default) halves every bracketing cell `Niter` times (uniform
  refinement). A number switches to adaptive refinement with this tolerance *relative to the
  box width of each axis*; `Niter` is then an upper limit. Use `abstol ≤ 1e-3`: at looser
  tolerances whole lobe branches were lost in our tests, and with the `:direct` backend the
  adaptive mode was not reliable (see `benchmark/mdbm/README.md`).
- `solve_kwargs` go to `MultiDimensionalBisectionMethod.solve!`
  (e.g. `interpolationorder = 0`, `neighbourcheck = :every`, `timelimit`).
"""
function sensitivity_mapping_with_MDBM(D_func, axlist; σ=0.0, ω_max=nothing, Niter=4, n_roots::Int=5,
                                       n_power_max=nothing, backend::Symbol=:direct, backend_kwargs=(;),
                                       abstol=nothing, solve_kwargs...)

    function mdbm_objective(p_all...)::Float64
        p = length(p_all) > 1 ? Tuple(p_all) : p_all[1]
        zi, zr, md, es, wc = _roots_by_backend(D_func, p, σ, backend, ω_max, n_roots, n_power_max, backend_kwargs)
        sign_val = (max(zi, 0) == 0) ? 1.0 : -1.0
        # `es` holds the absolute real parts of the tracked roots; the dominant
        # one is the largest. Its distance to the integration line λ = σ + im*ω
        # is |σ_dom - σ|. If the root estimate is undefined (e.g. D is constant
        # because a gain parameter is zero, so D' ≡ 0), return a large signed
        # value: far from the boundary.
        σ_dom = n_roots == 1 ? es : maximum(filter(isfinite, es); init=-Inf)
        g = sign_val * abs(σ_dom - σ)
        return isfinite(g) ? g : sign_val * 1.0e3
    end

    @info "High-Fidelity Boundary Tracing (MDBM + adaptive phase integration)"
    boundary_mdbm = MDBM.MDBMProblem(mdbm_objective, axlist)
    MDBM.solve!(boundary_mdbm, Niter; verbosity=1, neighbourcheck=:end, normp=10.0, ncubetolerance=0.6,
                _adaptive_kwargs(abstol, axlist)..., solve_kwargs...)

    # Extract results for triangulation
    eval_points = getevaluatedpoints(boundary_mdbm)
    n_axes = length(eval_points)
    p_axes = eval_points[1:n_axes]
    
    # Reconstruct parameter collections
    p_uniq = if n_axes > 1
        [Tuple(p_axes[j][i] for j in 1:n_axes) for i in 1:length(p_axes[1])]
    else
        p_axes[1]
    end
    
    # Get the sensitivity values (objective function values)
    sensitivity_vals = getevaluatedfunctionvalues(boundary_mdbm)
    sensitivity_vals_flat = [v[1] for v in sensitivity_vals]

    @info "Triangulation of Sensitivity Field"
    mesh_points, mesh_faces, mesh_colors, edge2plot_xyz = triangulation_of_MDBM_results(boundary_mdbm, p_uniq, sensitivity_vals_flat)

    return boundary_mdbm, p_uniq, sensitivity_vals_flat, mesh_points, mesh_faces, mesh_colors, edge2plot_xyz
end

# ---- helpers shared by the MDBM entry points ------------------------------------------------

_axis_ticks(ax::Pair) = ax.second
_axis_ticks(ax) = hasproperty(ax, :ticks) ? ax.ticks : ax
_axis_widths(axlist) = map(ax -> (t = _axis_ticks(ax); Float64(maximum(t) - minimum(t))), Tuple(axlist))

# `abstol` relative to the box width of every axis -> adaptive keywords of `solve!`.
# The evaluation cap guards against runaway refinement where the objective jumps.
_adaptive_kwargs(::Nothing, axlist) = (;)
_adaptive_kwargs(abstol, axlist) = (abstol = Tuple(abstol .* _axis_widths(axlist)), refinementratio = 0.5,
                                    selection = :count, evaluationlimit = 300_000)

function _roots_by_backend(D_func, p, σ, backend, ω_max, n_roots, n_power_max, backend_kwargs)
    if backend === :direct
        return calculate_unstable_roots_direct(D_func, p, σ; ω_max = something(ω_max, 1e6),
            n_roots_to_track = n_roots, n_power_max = n_power_max, backend_kwargs...)
    elseif backend === :unwrap
        return calculate_unstable_roots_unwrap(D_func, p, σ; ω_max = something(ω_max, 1e5),
            n_roots_to_track = n_roots, n_power_max = n_power_max, backend_kwargs...)
    end
    throw(ArgumentError("backend must be :direct or :unwrap, got :$backend"))
end

"""
    stability_region_with_MDBM(D_func, axlist; σ=0.0, backend=:unwrap, Niter=8, abstol=1e-3,
                               sidedatatol=0.0, n_roots=5, n_power_max=nothing, ω_max=nothing,
                               backend_kwargs=(;), solve_kwargs...)

The stable **region** of a two-parameter family (not only its boundary) with the real part of
the dominant root as colour, by the region mode of MultiDimensionalBisectionMethod.jl
(`f = nothing`, a constraint, side data).

- constraint `c(p) = (Z == 0 ? +1 : -1)·|σ_dom - σ|`: positive where no root is to the right
  of `Re λ = σ`; zero on the stability boundary;
- side data: `σ_dom`, the largest real part among the `n_roots` tracked roots.

Both come from one evaluation of the root counter per parameter point (cached). The cells
cut by the boundary are refined adaptively to `abstol` (relative to the box width of each
axis); `Niter` is the upper limit of the steps. With `sidedatatol > 0` (in the unit of σ)
cells inside the region are refined in addition where `σ_dom` varies by more than
`sidedatatol` over the cell.

`axlist` is a vector or tuple of tick vectors (or `:name => ticks` pairs); the initial grid
should resolve every lobe (20×20 was enough for the examples of the paper).

Returns a `NamedTuple`:
- `problem`: the solved `MDBMProblem`;
- `R`: the `Reconstruction` of the stable region (`R.points`, `R.simplices` = triangles);
- `σ`: the dominant real part at every `R.points[i]`, linearly interpolated from the
  evaluated points;
- `evaluations`: number of root-counter calls.

Use [`locate_in_region`](@ref) to query a point. Measured on three examples (see
`benchmark/mdbm/README.md`): with `abstol = 1e-3` the classification error equals a 160×160
brute-force grid with 11–37× fewer evaluations. The interior colour is coarse without
`sidedatatol`; to make it as accurate as a grid of `n×n` points about as many evaluations are
needed as for that grid, because `σ_dom` varies over the whole region.
"""
function stability_region_with_MDBM(D_func, axlist; σ=0.0, backend::Symbol=:unwrap, Niter::Int=8,
                                    abstol=1e-3, sidedatatol=0.0, n_roots::Int=5, n_power_max=nothing,
                                    ω_max=nothing, backend_kwargs=(;), verbosity=0, solve_kwargs...)
    length(axlist) == 2 || throw(ArgumentError("stability_region_with_MDBM needs exactly two parameter axes"))
    cache = Dict{NTuple{2,Float64},NTuple{2,Float64}}()
    lk = ReentrantLock()
    function evaluate(x, y)
        key = (Float64(x), Float64(y))
        v = lock(() -> get(cache, key, nothing), lk)
        v === nothing || return v
        r = _roots_by_backend(D_func, key, σ, backend, ω_max, n_roots, n_power_max, backend_kwargs)
        zi, es = r[1], r[4]
        σd = n_roots == 1 ? Float64(es) : maximum(filter(isfinite, es); init = -Inf)
        stable = max(zi, 0) == 0
        c = (stable ? 1.0 : -1.0) * abs(σd - σ)
        # undefined root estimate (e.g. D independent of λ): far from the boundary
        v = (isfinite(c) ? c : (stable ? 1.0e3 : -1.0e3), isfinite(σd) ? σd : NaN)
        lock(() -> (cache[key] = v), lk)
        return v
    end
    constraint(x, y)::Float64 = evaluate(x, y)[1]
    sidedata(x, y)::Float64 = evaluate(x, y)[2]

    problem = MDBM.MDBMProblem(nothing, axlist; constraint = constraint, sidedata = sidedata)
    sdkw = sidedatatol > 0 ? (sidedatatol = sidedatatol, sidedatametric = identity) : (;)
    MDBM.solve!(problem, Niter; verbosity = verbosity, _adaptive_kwargs(abstol, axlist)..., sdkw...,
                solve_kwargs...)
    R = MDBM.reconstruct(problem)
    σv = MDBM.interpolatesidedata(problem, R)
    return (problem = problem, R = R, σ = σv, evaluations = length(cache))
end

"""
    locate_in_region(region, x, y) -> (inside::Bool, σ)

Whether `(x, y)` lies in the stable region returned by [`stability_region_with_MDBM`](@ref),
and the interpolated dominant real part there (`NaN` outside). Linear search over the
triangles: meant for checks and a moderate number of queries.
"""
function locate_in_region(region, x, y)
    R, σv = region.R, region.σ
    for (a, b, c) in R.simplices
        A, B, C = R.points[a], R.points[b], R.points[c]
        d = (B[2] - C[2]) * (A[1] - C[1]) + (C[1] - B[1]) * (A[2] - C[2])
        d == 0 && continue
        l1 = ((B[2] - C[2]) * (x - C[1]) + (C[1] - B[1]) * (y - C[2])) / d
        l2 = ((C[2] - A[2]) * (x - C[1]) + (A[1] - C[1]) * (y - C[2])) / d
        l3 = 1 - l1 - l2
        min(l1, l2, l3) >= -1e-12 && return true, l1 * σv[a] + l2 * σv[b] + l3 * σv[c]
    end
    return false, NaN
end
