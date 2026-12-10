# Life-history traits from COMADRE matrix population models
#
# Per matrix: life expectancy, longevity (l_x < 0.01), generation time and
# mean age at first reproduction, following Rage; a species' value is the
# median over its matrices on the log scale. A matrix for which a trait is
# undefined drops out of that trait only.
# Input: data/inputs/comadre/comadre_filtered.json (export_comadre.R).
# Output: results/comadre_traits.csv

using JSON, CSV, DataFrames, Statistics, LinearAlgebra, Printf

include(joinpath(@__DIR__, "..", "..", "config.jl"))
const IN = joinpath(INPUT_DIR, "comadre", "comadre_filtered.json")
const OUT = joinpath(RESULTS_DIR, "comadre_traits.csv")
const LX_CRIT = 0.01
const MAX_STEPS = 10_000

# jsonlite writes missing entries as "NA" (or null); such a matrix is unusable
tonum(x) = x isa Real ? Float64(x) : NaN
tomat(rows) = (rows = [r isa AbstractVector ? r : [r] for r in rows]; n = length(rows);
               [tonum(rows[i][j]) for i in 1:n, j in 1:n])

function traits(U, F, start, Δ)
    n = size(U, 1); e = zeros(n); e[start] = 1.0
    nan = (life_expectancy=NaN, longevity=NaN, generation_time=NaN, maturity_age=NaN)
    any(sum(U, dims=1) .> 1 + 1e-6) && return nan
    N = try inv(I - U) catch; return nan end
    any(!isfinite, N) && return nan
    le = sum(N[:, start]) * Δ
    # survivorship and the age-specific reproduction of a cohort
    x = copy(e); lon = NaN; num = 0.0; den = 0.0
    for t in 0:MAX_STEPS
        lx = sum(x); φ = sum(F * x)
        num += t * φ; den += φ
        if isnan(lon) && lx < LX_CRIT
            lon = t * Δ
        end
        (lx < 1e-10 && !isnan(lon)) && break
        x = U * x
    end
    gt = den > 0 ? num / den * Δ : NaN
    # mean age at first reproduction, conditional on maturing
    repro = [j for j in 1:n if sum(F[:, j]) > 0]
    ma = NaN
    if !isempty(repro)
        if start in repro
            ma = 0.0
        else
            T = setdiff(1:n, repro); s = findfirst(==(start), T)
            Q = U[T, T]; NQ = try inv(I - Q) catch; nothing end
            if NQ !== nothing
                b = vec(sum(U[repro, T], dims=1) * NQ)        # P(reach maturity | in stage j)
                if b[s] > 1e-12
                    keep = findall(>(1e-12), b)
                    Qc = [b[i] * Q[i, j] / b[j] for i in keep, j in keep]
                    sc = findfirst(==(s), keep)
                    Nc = try inv(I - Qc) catch; nothing end
                    Nc === nothing || (ma = sum(Nc[:, sc]) * Δ)
                end
            end
        end
    end
    return (life_expectancy=le, longevity=lon, generation_time=gt, maturity_age=ma)
end

mats = JSON.parsefile(IN)
rows = NamedTuple[]
for m in mats
    U = tomat(m["U"]); F = tomat(m["F"])
    (all(isfinite, U) && all(isfinite, F)) || continue
    sc = m["stage_class"] isa AbstractVector ? String.(m["stage_class"]) : [String(m["stage_class"])]
    start = something(findfirst(!=("prop"), sc), 1)
    t = traits(U, F, start, Float64(m["interval"]))
    push!(rows, merge((MatrixID=m["MatrixID"], species=replace(String(m["species"]), " " => "_"),
                       class=string(m["class"]), order=string(m["order"]), family=string(m["family"]),
                       dim=size(U, 1)), t))
end
per_matrix = DataFrame(rows)

const TRAITS = [:life_expectancy, :longevity, :generation_time, :maturity_age]
med_log(v) = (w = filter(x -> isfinite(x) && x > 0, v); isempty(w) ? NaN : exp(median(log.(w))))
sp = combine(groupby(per_matrix, [:species, :class, :order, :family]), nrow => :n_matrices,
             [c => med_log => c for c in TRAITS]...)
CSV.write(OUT, sp)

@printf("%d matrices, %d species\n", nrow(per_matrix), nrow(sp))
for c in TRAITS
    v = filter(isfinite, sp[!, c])
    @printf("  %-16s %3d species  median %8.3f  range %.3g – %.3g\n", c, length(v), median(v),
            minimum(v), maximum(v))
end
