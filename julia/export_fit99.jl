# export_fit99.jl
# PURPOSE: dump the authors' SAVED patient-99 fit (strobl model) to a plain CSV so the
# Python check can read it without parsing .jld2. It only reads their saved fit.
# UNTESTED: the shape of res.logevidence is not confirmed. The script prints sizes and
# stops with an error if they do not match, rather than guessing.
#
# Run from ~/robust-adaptive-therapy:
#   julia --project=. ~/two-drug-adaptive-therapy-pilot/julia/export_fit99.jl ~/fit99_samples.csv
#
include(joinpath(homedir(), "robust-adaptive-therapy", "RobustAdaptiveTherapy", "RobustAdaptiveTherapy.jl"))
using .RobustAdaptiveTherapy
using MCMCChains

outpath = length(ARGS) >= 1 ? ARGS[1] : "fit99_samples.csv"
res = patient_fit(99)

vals = res.value.data                    # expected (iterations, parameters, chains)
println("value size (iters, params, chains) = ", size(vals))
le = res.logevidence
println("logevidence size = ", size(le), "  type = ", typeof(le))

niter, npar, nch = size(vals)
@assert npar == 9 "expected 9 parameters, got $npar"
lev = Array(le)
if size(lev) == (nch, niter)      # observed: logevidence is (chains, iterations)
    lev = permutedims(lev)        # -> (iterations, chains)
end
@assert size(lev) == (niter, nch) "logevidence shape $(size(le)) matches neither ($niter, $nch) nor ($nch, $niter)"
println("max stored log-posterior = ", maximum(lev))

open(outpath, "w") do io
    println(io, "chain,iter,rS,cR,dT_hat,dD,n0,fR,p0,sigma,tau,stored_logpost")
    for c in 1:nch, i in 1:niter
        println(io, c - 1, ",", i - 1, ",", join(vals[i, :, c], ","), ",", lev[i, c])
    end
end
println("wrote ", outpath)
