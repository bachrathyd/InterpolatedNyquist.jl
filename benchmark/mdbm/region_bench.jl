# Stable REGION with its interior colouring (σ of the dominant root) by MultiDimensionalBisectionMethod.jl
# v1.2 (f = nothing, constraint = stability margin, side data = σ_dom, adaptive, optional sidedatatol)
# against brute-force grids, on the unwrap-march objective of InterpolatedNyquist.
#   c(p) = (Z == 0 ? +1 : -1) |σ_dom|  (continuous, zero on the stability boundary);  side data: σ_dom
# One march per point: c and the side data share a per-point cache.
# Metrics at 4000 random test points of the box (exact values evaluated directly):
#   misclassified  = fraction of points whose stable/unstable class differs from the exact one
#   colour error   = |σ_interp - σ_exact| at the exact-stable points that the method also calls stable
#   julia -t 12 benchmark/mdbm/region_bench.jl   (after mdbm_bench.jl has set up the environment)
using Pkg
Pkg.activate(@__DIR__)
using InterpolatedNyquist, StaticArrays, Printf, Statistics, Random
import MultiDimensionalBisectionMethod as MNEW
include(joinpath(@__DIR__, "systems.jl"))          # SYSTEMS (same as mdbm_bench.jl)

march(sys, x, y) = begin
    r = calculate_unstable_roots_unwrap(sys.D, (x, y), 0.0; n_roots_to_track = 5, n_power_max = sys.n,
                                        ω_max = 1e5, sys.kw...)
    zi, es = r[1], r[4]
    σd = maximum(filter(isfinite, es); init = -Inf)
    st = max(zi, 0) == 0
    c = (st ? 1.0 : -1.0) * abs(σd)
    (isfinite(c) ? c : (st ? 1e3 : -1e3), isfinite(σd) ? σd : NaN)
end

# ---- the region by MDBM ------------------------------------------------------------------------
function region_run(sys, N0, tol, sdtol)
    cache = Dict{NTuple{2, Float64}, NTuple{2, Float64}}()
    lk = ReentrantLock()
    get(x, y) = begin
        k = (Float64(x), Float64(y))
        v = lock(() -> Base.get(cache, k, nothing), lk)
        v === nothing || return v
        v = march(sys, x, y)
        lock(() -> (cache[k] = v), lk)
        v
    end
    c(x, y) = get(x, y)[1]
    s(x, y) = get(x, y)[2]
    W = (sys.xr[2] - sys.xr[1], sys.yr[2] - sys.yr[1])
    p = MNEW.MDBMProblem(nothing, (:x => LinRange(sys.xr..., N0), :y => LinRange(sys.yr..., N0));
                         constraint = c, sidedata = s)
    kw = sdtol === nothing ? (;) : (sidedatatol = sdtol, sidedatametric = identity)
    t = @elapsed MNEW.solve!(p, 8; abstol = tol .* W, refinementratio = 0.5, selection = :count, verbosity = 0, evaluationlimit = 300_000, kw...)
    R = MNEW.reconstruct(p)
    σv = MNEW.interpolatesidedata(p, R)
    return (R = R, σ = σv, t = t, evals = length(cache), cubes = length(p.ncubes))
end

# point in the triangulation: (inside, interpolated σ)
function locate(R, σv, x, y)
    for (a, b, c) in R.simplices
        A, B, C = R.points[a], R.points[b], R.points[c]
        d = (B[2] - C[2]) * (A[1] - C[1]) + (C[1] - B[1]) * (A[2] - C[2])
        d == 0 && continue
        l1 = ((B[2] - C[2]) * (x - C[1]) + (C[1] - B[1]) * (y - C[2])) / d
        l2 = ((C[2] - A[2]) * (x - C[1]) + (A[1] - C[1]) * (y - C[2])) / d
        l3 = 1 - l1 - l2
        if min(l1, l2, l3) >= -1e-12
            return true, l1 * σv[a] + l2 * σv[b] + l3 * σv[c]
        end
    end
    return false, NaN
end

# ---- brute force: g and σ on an n × n grid, bilinear interpolation -----------------------------
function grid_run(sys, n)
    xs = LinRange(sys.xr..., n); ys = LinRange(sys.yr..., n)
    G = zeros(n, n); S = zeros(n, n)
    t = @elapsed Threads.@threads for k in 1:n*n
        i = (k - 1) % n + 1; j = (k - 1) ÷ n + 1
        G[i, j], S[i, j] = march(sys, xs[i], ys[j])
    end
    return (xs = xs, ys = ys, G = G, S = S, t = t, evals = n * n)
end
function bilinear(gr, M, x, y)
    n = length(gr.xs)
    u = (x - gr.xs[1]) / step(gr.xs); v = (y - gr.ys[1]) / step(gr.ys)
    i = clamp(floor(Int, u) + 1, 1, n - 1); j = clamp(floor(Int, v) + 1, 1, n - 1)
    a = u - (i - 1); b = v - (j - 1)
    return (1 - a) * (1 - b) * M[i, j] + a * (1 - b) * M[i+1, j] + (1 - a) * b * M[i, j+1] + a * b * M[i+1, j+1]
end

function metrics(classify, sys, T, exact)
    mis = 0; ce = Float64[]
    for (k, (x, y)) in enumerate(T)
        st, σi = classify(x, y)
        cst = exact[k][1] > 0
        st != cst && (mis += 1)
        (st && cst && isfinite(σi) && isfinite(exact[k][2])) && push!(ce, abs(σi - exact[k][2]))
    end
    return mis / length(T), median(ce), quantile(ce, 0.95)
end

println("threads: ", Threads.nthreads())
for sys in SYSTEMS
    rng = MersenneTwister(1)
    T = [(sys.xr[1] + rand(rng) * (sys.xr[2] - sys.xr[1]), sys.yr[1] + rand(rng) * (sys.yr[2] - sys.yr[1])) for _ in 1:4000]
    exact = Vector{NTuple{2, Float64}}(undef, length(T))
    Threads.@threads for k in eachindex(T); exact[k] = march(sys, T[k]...); end
    σs = [e[2] for e in exact if e[1] > 0 && isfinite(e[2])]
    @printf("\n%s: stable fraction %.3f, σ_dom over the stable domain %.3f … %.3f\n", sys.name, length(σs) / length(T), extrema(σs)...)
    @printf("  %-44s %8s %9s %10s %10s %10s\n", "method", "evals", "time [s]", "misclass.", "col. med", "col. 95%")
    grid_run(sys, 8)                                   # warm-up
    for n in (40, 80, 160, 320)
        gr = grid_run(sys, n)
        m = metrics((x, y) -> (bilinear(gr, gr.G, x, y) > 0, bilinear(gr, gr.S, x, y)), sys, T, exact)
        @printf("  %-44s %8d %9.3f %10.4f %10.1e %10.1e\n", "brute-force grid $(n)x$n", gr.evals, gr.t, m...)
    end
    region_run(sys, 10, 0.05, nothing)               # warm-up
    span = maximum(σs) - minimum(σs)
    for tol in (1e-2, 3e-3, 1e-3), sd in (nothing, 0.1span, 0.05span)
        r = region_run(sys, 20, tol, sd)
        m = metrics((x, y) -> locate(r.R, r.σ, x, y), sys, T, exact)
        lab = @sprintf("region, abstol %.0e, sidedatatol %s", tol, sd === nothing ? "-" : @sprintf("%.0e", sd))
        @printf("  %-44s %8d %9.3f %10.4f %10.1e %10.1e\n", lab, r.evals, r.t, m...)
    end
end
