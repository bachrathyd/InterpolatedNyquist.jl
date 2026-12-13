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

