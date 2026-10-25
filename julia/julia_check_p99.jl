# julia_check_p99.jl
# PURPOSE: decide whether the mismatch in check_logposterior.py comes from my Python
# code or from ODE-solver tolerance inside Browning's Julia code.
#
# It evaluates THEIR OWN likelihood (same functions from their package) at THEIR OWN saved
# best sample (MAP) for patient 99, twice: once with the solver's default tolerances (what
# their fitting code used) and once with very tight tolerances. It only reads their saved fit.
#
# How to run:
#   cd ~/robust-adaptive-therapy
#   julia --project=. ~/Downloads/julia_check_p99.jl
#
include(joinpath(homedir(), "robust-adaptive-therapy", "RobustAdaptiveTherapy", "RobustAdaptiveTherapy.jl"))
using .RobustAdaptiveTherapy
using DifferentialEquations, Distributions, MCMCChains
const R = RobustAdaptiveTherapy

res = patient_fit(99)                    # loads the SAVED fit; does not re-run MCMC
q   = get_map(res)                       # their best sample
println("their stored max log-posterior = ", maximum(res.logevidence))
println("q (rS, r̂R, d̂T, dD, n₀, fR, p₀, σ, τ) = ", q)

day, psa, Tx = patient_data(99)

# Same likelihood as stats.jl lines 115-122, but with solver options we can change.
function loglike(q; kwargs...)
    p = get_pars(q, Tx)
    rS, rR, dT, dD, s₀, r₀, p₀, σ, τ, _ = p
    sol = solve(ODEProblem(R.f!_strobl, [s₀, r₀, 1, 0], (0.0, maximum(day)), p);
                kwargs...)
    psafun = t -> sum(sol(t)[1:2]) / (s₀ + r₀)
    logpdf(psa_noise_model(day, q) + p₀ * psafun.(day), psa)
end

lp = logpdf(prior, q)
println("\nlog prior at q                      = ", lp)
println("log-lik, DEFAULT tolerances          = ", loglike(q))
println("log-lik, tight (abstol=1e-12, reltol=1e-10) = ",
        loglike(q; abstol = 1e-12, reltol = 1e-10))