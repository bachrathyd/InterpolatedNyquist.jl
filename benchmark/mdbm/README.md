# MDBM.jl v0.2.2 → MultiDimensionalBisectionMethod.jl v1.2: measurements

Scripts:

- `mdbm_bench.jl`: boundary of the stable domain, old vs new, uniform vs adaptive.
  Output: `results_boundary.txt`.
- `region_bench.jl`: the stable *region* with σ of the dominant root as colour, by
  the region mode of v1.2, compared with brute-force grids. Output: `results_region.txt`.

Both use the three systems in `systems.jl`, run with 12 threads:

- fourth-order delayed oscillator;
- reduced 2-DOF DAE showcase;
- turning model.

Run them as:

```
julia -t 12 benchmark/mdbm/mdbm_bench.jl   > benchmark/mdbm/results_boundary.txt
julia -t 12 benchmark/mdbm/region_bench.jl > benchmark/mdbm/results_region.txt
```

**Objective:** `g(p) = (Z == 0 ? +1 : -1)·|σ_dom(p)|`, where `σ_dom` is the largest
real part among 5 tracked roots. `g` is evaluated with one of two back-ends:

- unwrap march (`calculate_unstable_roots_unwrap`, ω_max = 1e5): about 40 µs per point on 1 thread;
- phase ODE (`calculate_unstable_roots_direct`, ω_max = 1e4): 0.17 ms (fourth) to 1.5 ms (showcase) per point.

**Initial grid:** 20×20.

**Error measure:** distance of every traced point to a 7-level uniform reference
trace, in units of the box width.

## Results

1. **Old vs new, uniform refinement.** Both versions produce identical cells and
   evaluations. The new version spends 3–9× less wall time with the unwrap back-end:

   | | old | new |
   |---|---|---|
   | fourth, 4 levels | 0.038 s | 0.010 s |
   | turning, 6 levels | 1.01 s | 0.11 s |

   With the phase ODE the evaluations dominate, so the gain is only 1.0–1.2×.

2. **Order 0 bracketing + order 1 interpolation stays the default.**
   - The paper pipeline is `solve!(…; interpolationorder = 0)` followed by `interpolate!(…; interpolationorder = 1)`.
   - `interpolationorder = 1` already inside `solve!` costs 23–60 % more evaluations.
   - With the phase-ODE objective it also produced outliers, with a maximum error of 2–5 % of the box.

3. **Accuracy saturates.** The median point error is 1–1.5·10⁻⁴ of the box width
   from 3–4 levels on. The limit is the objective itself (the first-order σ
   estimate), not MDBM.

4. **Adaptive refinement of the boundary** (`abstol` relative to the box) needs
   1.7–3.5× fewer evaluations than uniform level 4 for the same median and maximum error:

   | | abstol | adaptive (evals) | uniform L4 (evals) |
   |---|---|---|---|
   | fourth | 3·10⁻⁴ | 990 | 3474 |
   | showcase | 3·10⁻⁴ | 1561 | 2971 |
   | turning | 10⁻³ | 2619 | 4407 |

   Two limits:
   - At abstol 10⁻² and 3·10⁻³ whole lobe branches are lost on the turning model (maximum error 0.45).
   - With the phase-ODE objective the adaptive mode was unreliable at every tolerance tested (maximum error 0.05–0.13).

   Use `abstol ≤ 1e-3` and an evaluation cap.

5. **Region mode** (`stability_region_with_MDBM`) with abstol 10⁻³:
   - **Stable/unstable classification:** as accurate as a 160×160 grid (25 600 evaluations) with 690–2270 evaluations, 11–37× fewer.
   - **Interior colour without `sidedatatol`:** coarse. The median error is about 10⁻³; the 95th percentile is 3–10 % of the σ range.
   - **Accurate colour (`sidedatatol > 0`):** costs about as many evaluations as a grid of the same accuracy, because σ_dom varies over the whole region.
   - **Wall time:** for cheap points the threaded grid is faster, because MDBM's bookkeeping is serial.

## GPU batches (`gpu/mdbm/mdbm_chart.jl`, CPU backend, 12 threads, fourth-order system)

Setup: 241×136 initial grid, 3 levels, equivalent to a 1921×1081 chart.

| | evaluations | total | of which evaluations | bookkeeping |
|---|---|---|---|---|
| MDBM.jl (vectorized-eval branch), `gpu/PLAN.md` | 40 555 | 1.31 s | – | ≈ 0.9 s |
| MultiDimensionalBisectionMethod.jl v1.2 | 40 547 | 0.41 s | 0.34 s | ≈ 0.07 s |
| brute force 1921×1081 | 2 076 601 | 1.04 s | | |

`--abstol 1e-3 --levels 6` (adaptive) runs as follows:

- Most cells stop after one halving: the 241×136 initial cells are already about 4·10⁻³ of the box.
- It uses 33 938 evaluations.
- The points lie a median of 11 px (7·10⁻⁴ of the box) from the 15361-px boundary, consistent with the tolerance.

On a fine initial grid, adaptivity therefore only adds the last bit of accuracy where it is needed.

The uniform boundary is identical to brute force: 0 px off, 100 % covered. MDBM is now 2.5× faster
than the brute force in wall time on the CPU backend. The PLAN.md numbers come from an
earlier run, possibly on another machine, so the old/new ratio of the bookkeeping is
approximate.

## WebGPU (SOSD.jl `webgpu/mdbm.js`)

The same adaptive rule (':model' error indicator) and region mode were ported to JavaScript.
Test case: damped Mathieu example, 16×8 initial grid, errors against 8 uniform iterations.

| | evaluations | median error | p99 error |
|---|---|---|---|
| adaptive, tol 10⁻³ | 1715 | 7·10⁻⁵ | 1.7·10⁻³ |
| uniform, 4 iterations | 1670 | 6·10⁻⁵ | 1.9·10⁻³ |

The two are on par: that boundary is curved everywhere (lobe tips), so uniform stays the
default there.

## Paper table (`paper/scripts/studies/s06m_mdbm_table.jl`)

The study uses the phase-ODE objective with a 20×20 initial grid and 4 levels. Evaluations
are identical under v1.2: 1924, 1958 and 2969. The boundary points differ by at most 2:
405, 418 and 688.

Wall times on an i5-10400 with 12 threads:

| | 2nd order | 4th order | showcase |
|---|---|---|---|
| this run (v1.2) | 15.2 ms | 92.2 ms | 686 ms |
| paper table (Ryzen 7 5800H, 16 threads, v0.2.2) | 32.6 ms | 113.1 ms | 677.7 ms |

The paper's timings come from the Ryzen machine, so `tab_mdbm.tex` was left unchanged.
To refresh it there, run:

```
julia --project=paper/scripts -t auto paper/scripts/generate_all.jl --only=s06m_mdbm_table
```

The cache key changed, so the study is recomputed.
