# Study s06m: what the MDBM boundary trace costs and what resolution it buys
# (MultiDimensionalBisectionMethod.jl v1.2, uniform refinement: the same cells and
# evaluations as MDBM.jl v0.2.2, 3-9x less bookkeeping time; see benchmark/mdbm/).
# Produces: tables/tab_mdbm.tex, data/mdbm_stats.csv

include(joinpath(@__DIR__, "studies_common.jl"))
include(joinpath(@__DIR__, "systems.jl"))

D_simple(λ, p) = λ^2 + p[1] * λ + p[2]

const MDBM_N0 = 20                        # initial mesh per axis
const MDBM_IT = 4                         # refinement levels
const WMAX_CHART = 1e4
CASES = [
    ("2nd-order, no delay", D_simple,   (-1.0, 2.0), (-1.0, 2.0), WMAX_CHART),
    ("4th-order + delay",   D_fourth,   (-2.0, 4.0), (-2.0, 5.0), WMAX_CHART),
    ("2-DOF DAE showcase",  D_showcase_reduced, SHOWCASE_PRANGE, SHOWCASE_DRANGE, WMAX_CHART),
]

# ---------------------------------------------------------------------------
# MDBM boundary tracing: cost AND what resolution it buys
# ---------------------------------------------------------------------------
mdbm_rows = with_cache("s06_mdbm_stats_v4_mdbm1.2") do
    out = Tuple[]
    for (cname, D, xr, yr, wm) in CASES
        f = () -> mdbm_boundary(D, xr, yr; ngrid = MDBM_N0, Niter = MDBM_IT, ω_max = wm)
        b = f()                                  # warm-up + result
        t = median([(@elapsed f()) for _ in 1:3])
        n_eval = length(getevaluatedpoints(b.prob)[1])
        n_sol = length(getinterpolatedsolution(b.prob)[1])
        equiv = MDBM_N0 * 2^MDBM_IT
        push!(out, (cname, MDBM_N0, MDBM_IT, equiv, n_eval, n_sol, t,
            equiv^2 / n_eval))
        @info "mdbm stats" cname n_eval equiv t
    end
    out
end
write_csv("mdbm_stats",
    ["system", "n0", "iters", "equiv_res", "n_evaluated", "n_boundary_pts",
     "time_s", "saving_factor"], mdbm_rows)

rows_mdbm = Vector{String}[]
for (cname, n0, it, equiv, nev, nsol, t, save) in mdbm_rows
    push!(rows_mdbm, [cname, "$(n0)\$\\times\$$(n0)", string(it),
        "$(equiv)\$\\times\$$(equiv)", string(nev), string(nsol), tex_time(t),
        @sprintf("%.0f\$\\times\$", save)])
end
write_booktabs("tab_mdbm", "lccccccc",
    ["system", "initial mesh", "levels", "equiv.\\ resolution", "evaluations",
     "boundary pts", "time", "saving"], rows_mdbm)
