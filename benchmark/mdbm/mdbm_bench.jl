# MDBM.jl v0.2.2 (old) vs MultiDimensionalBisectionMethod.jl v1.2.0 (new, uniform and adaptive)
# on the stability-boundary objective of InterpolatedNyquist (root distance with the sign of Z):
#   g(p) = (Z == 0 ? +1 : -1) * |σ_dom(p)|,   σ_dom = max Re of 5 tracked roots
# Backends: the unwrap march (≈10 µs per point) and the phase ODE (≈1 ms per point).
# Accuracy: distance of every interpolated point to a fine reference trace (new, uniform, 7 levels),
# in units of the box width (both parameters scaled to [0, 1]).
#   julia -t 12 benchmark/mdbm/mdbm_bench.jl
using Pkg
Pkg.activate(@__DIR__)
const INQ = normpath(joinpath(@__DIR__, "..", ".."))   # this repository
if !isfile(joinpath(@__DIR__, "Manifest.toml"))
    Pkg.develop(PackageSpec(path = INQ))
    Pkg.add(PackageSpec(name = "MultiDimensionalBisectionMethod", version = "1.2"))
    Pkg.add(PackageSpec(name = "MDBM", version = "0.2.2"))
    Pkg.add("StaticArrays")
end
using InterpolatedNyquist, StaticArrays, Printf, Statistics
import MDBM as MOLD
import MultiDimensionalBisectionMethod as MNEW

# ---- systems (paper/scripts/studies/systems.jl, s08_gallery.jl) ------------------------------
function D_fourth(λ::T, p) where T
    P, D = p
    return T(0.03) * λ^4 + λ^2 + 2T(0.02) * λ + one(T) + (P + D * λ) * exp(-T(0.5) * λ)
end
function D_showcase(λ::T, p) where T
    P, D = p
    m1, m2, m3, k1, k2, c1, c2, τ = 1.0, 0.3, 0.2, -1.0, 1.0, 0.05, 0.05, 0.5
    m23 = m2 + m3
    a11 = m1 * λ^2 + (c1 + c2) * λ + (k1 + k2) + (P + D * λ) * exp(-τ * λ)
    a12 = -(c2 * λ + k2)
    return a11 * (m23 * λ^2 + c2 * λ + k2) - a12 * a12
end
function D_turning(λ::T, p) where T
    Ω, w = p
    M1 = λ^2 + 2 * T(0.02) * λ + one(T)
    M2 = λ^2 + 2 * T(0.03) * T(2.4) * λ + T(2.4)^2
    return M1 * M2 + w * (1 - exp(-(2π / Ω) * λ)) * (M2 + T(0.45) * M1)
end
const SYSTEMS = [
    (name = "fourth",   D = D_fourth,   xr = (-1.5, 2.0), yr = (-0.5, 2.5), n = 4.0, kw = (;)),
    (name = "showcase", D = D_showcase, xr = (0.5, 3.0),  yr = (-0.5, 3.5), n = 4.0, kw = (hmax = 0.1, ωband = 6.0)),
    (name = "turning",  D = D_turning,  xr = (0.10, 1.2), yr = (0.01, 1.1), n = 4.0, kw = (hmax = 0.05, ωband = 5.0)),
]

const NEVAL = Threads.Atomic{Int}(0)
function objective(sys, backend)
    function g(x, y)::Float64
        Threads.atomic_add!(NEVAL, 1)
        r = backend === :unwrap ?
            calculate_unstable_roots_unwrap(sys.D, (x, y), 0.0; n_roots_to_track = 5, n_power_max = sys.n,
                                            ω_max = 1e5, sys.kw...) :
            calculate_unstable_roots_direct(sys.D, (x, y), 0.0; n_roots_to_track = 5, n_power_max = sys.n,
                                            ω_max = 1e4)
        zi, es = r[1], r[4]
        s = max(zi, 0) == 0 ? 1.0 : -1.0
        σd = maximum(filter(isfinite, es); init = -Inf)
        v = s * abs(σd)
        return isfinite(v) ? v : s * 1e3
    end
end

const N0 = 20
axes_old(sys) = [LinRange(sys.xr..., N0), LinRange(sys.yr..., N0)]
axes_new(sys) = (:x => LinRange(sys.xr..., N0), :y => LinRange(sys.yr..., N0))

normpts(sys, x, y) = [SVector((x[i] - sys.xr[1]) / (sys.xr[2] - sys.xr[1]),
                              (y[i] - sys.yr[1]) / (sys.yr[2] - sys.yr[1])) for i in eachindex(x)]
function errors(P, R)
    e = zeros(length(P))
    Threads.@threads for i in eachindex(P)
        m = Inf
        @inbounds for r in R
            d = (P[i][1] - r[1])^2 + (P[i][2] - r[2])^2
            d < m && (m = d)
        end
        e[i] = sqrt(m)
    end
    return e
end

run_old(sys, g, L; order = 0) = begin
    p = MOLD.MDBM_Problem(g, axes_old(sys))
    MOLD.solve!(p, L; verbosity = 0, interpolationorder = order)
    order == 0 && MOLD.interpolate!(p; interpolationorder = 1)     # as the paper: bracket with order 0, points of order 1
    x, y = MOLD.getinterpolatedsolution(p)
    (x, y)
end
run_new(sys, g, L; kw...) = begin
    p = MNEW.MDBMProblem(g, axes_new(sys))
    MNEW.solve!(p, L; verbosity = 0, kw...)
    x, y = MNEW.getinterpolatedsolution(p)
    (x, y)
end

function measure(f; reps = 3)
    best = Inf; out = nothing; ne = 0
    for _ in 1:reps
        NEVAL[] = 0
        t = @elapsed (out = f())
        if t < best; best = t; ne = NEVAL[]; end
    end
    return out, best, ne
end

function bench(backend; systems = SYSTEMS, reps = 3)
    println("\n================ backend = $backend, $(Threads.nthreads()) threads ================")
    for sys in systems
        g = objective(sys, backend)
        # warm-up (compile everything once on a 2-level run)
        run_old(sys, g, 1); run_new(sys, g, 1); run_new(sys, g, 2; abstol = 0.05 .* (sys.xr[2] - sys.xr[1], sys.yr[2] - sys.yr[1]), refinementratio = 0.5, selection = :count)
        NEVAL[] = 0
        tref = @elapsed (refres = run_new(sys, g, 7)); xr, yr = refres
        R = normpts(sys, xr, yr)
        t1 = let s = time(); for _ in 1:200; g(0.5 * sum(sys.xr), 0.5 * sum(sys.yr)); end; (time() - s) / 200 end
        @printf("\n%s: reference = new uniform, 7 levels (%d points, %d evaluations, %.1f s); one evaluation ≈ %.1f µs (1 thread)\n",
                sys.name, length(xr), NEVAL[], tref, 1e6t1)
        @printf("  %-34s %8s %9s %9s %9s %9s %9s\n", "method", "levels", "evals", "time [s]", "points", "median e", "max e")
        row(lab, lev, res, t, ne) = begin
            e = errors(normpts(sys, res...), R)
            @printf("  %-34s %8s %9d %9.3f %9d %9.1e %9.1e\n", lab, lev, ne, t, length(e), median(e), maximum(e))
        end
        for L in (3, 4, 5, 6)
            backend === :ode && L > 4 && continue
            res, t, ne = measure(() -> run_old(sys, g, L); reps); row("old v0.2.2 (paper: order 0 -> 1)", L, res, t, ne)
            res, t, ne = measure(() -> run_new(sys, g, L; interpolationorder = 0); reps)
            res = run_new(sys, g, L; interpolationorder = 0)
            row("new v1.2 uniform, order 0", L, res, t, ne)
            res, t, ne = measure(() -> run_new(sys, g, L); reps); row("new v1.2 uniform, order 1", L, res, t, ne)
        end
        W = (sys.xr[2] - sys.xr[1], sys.yr[2] - sys.yr[1])
        for tol in (1e-2, 3e-3, 1e-3, 3e-4)
            backend === :ode && tol < 1e-3 && continue
            res, t, ne = measure(() -> run_new(sys, g, 8; abstol = tol .* W, refinementratio = 0.5, selection = :count, evaluationlimit = 300_000); reps)
            row(@sprintf("new v1.2 adaptive, abstol %.0e", tol), "-", res, t, ne)
        end
    end
end

bench(:unwrap)
bench(:ode; systems = SYSTEMS[1:2], reps = 1)
