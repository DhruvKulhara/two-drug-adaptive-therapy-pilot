# export_fits.jl
# PURPOSE: dump the authors' SAVED fits (strobl model) for several patients to plain CSVs, one file per
# patient, in the same format as export_fit99.jl, so the Python comparison can read them without .jld2.
# It only READS their saved fits; it changes no fit and no setting.
# UNTESTED for patients other than 99: the loop and the per-patient try/catch are new. The body for one
# patient is the same code as export_fit99.jl (which ran correctly). A patient that fails is reported and
# skipped; it never stops the others and nothing is guessed.
#
# Run from ~/robust-adaptive-therapy (patient numbers after the output folder):
#   julia --project=. ~/two-drug-adaptive-therapy-pilot/julia/export_fits.jl ~/fit_samples 1 2 3 99
# Writes ~/fit_samples/fit<N>_samples.csv for each patient N.
#
include(joinpath(homedir(), "robust-adaptive-therapy", "RobustAdaptiveTherapy", "RobustAdaptiveTherapy.jl"))
using .RobustAdaptiveTherapy
using MCMCChains

length(ARGS) >= 2 || error("usage: export_fits.jl <output folder> <patient number> [<patient number> ...]")
outdir = ARGS[1]
mkpath(outdir)
patients = [parse(Int, a) for a in ARGS[2:end]]

function export_one(pid, outpath)
    res = patient_fit(pid)
    vals = res.value.data                    # (iterations, parameters, chains)
    niter, npar, nch = size(vals)
    @assert npar == 9 "expected 9 parameters, got $npar"
    lev = Array(res.logevidence)
    if size(lev) == (nch, niter)             # observed for patient 99: logevidence is (chains, iterations)
        lev = permutedims(lev)               # -> (iterations, chains)
    end
    @assert size(lev) == (niter, nch) "logevidence shape $(size(lev)) matches neither ($niter, $nch) nor ($nch, $niter)"
    open(outpath, "w") do io
        println(io, "chain,iter,rS,cR,dT_hat,dD,n0,fR,p0,sigma,tau,stored_logpost")
        for c in 1:nch, i in 1:niter
            println(io, c - 1, ",", i - 1, ",", join(vals[i, :, c], ","), ",", lev[i, c])
        end
    end
    return (niter, nch, maximum(lev))
end

ok = Int[]
failed = Int[]
for pid in patients
    outpath = joinpath(outdir, "fit$(pid)_samples.csv")
    try
        niter, nch, mx = export_one(pid, outpath)
        println("patient $pid: $nch chains x $niter iterations, max stored log-posterior = $mx -> $outpath")
        push!(ok, pid)
    catch e
        println("patient $pid: FAILED: ", sprint(showerror, e))
        push!(failed, pid)
    end
end
println("done: ", length(ok), " exported, ", length(failed), " failed", isempty(failed) ? "" : " (patients $failed)")
