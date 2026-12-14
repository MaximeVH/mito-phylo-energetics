# PGLS-lambda against the COI k-mer GBM on all species with COI and an OTL tip
#
# Tuned COI configuration from results/gbm_tuned_configs.csv. Random seeds 301-305;
# family-blocked seeds 302-305 (301 is the GBM tuning partition).
# Output: results/coi_phylogenetic_baseline.csv. Resumes per (target, scheme, seed).

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

const OUT_CSV   = joinpath(OUT_DIR, "coi_phylogenetic_baseline.csv")
const BOLD_COI  = joinpath(DATA_DIR, "Bold_AMP_COI_Final2025.csv")
const COINR_COI = joinpath(DATA_DIR, "COInr_AMP_COI_Final2025.csv")
const CELLS     = vcat([("RandomCV", s) for s in 301:305], [("FamilyCV", s) for s in 302:305])
const ARMS      = ["PGLS-lambda", "COI k-mer GBM"]

gc_ = CSV.read(joinpath(OUT_DIR, "gbm_tuned_configs.csv"), DataFrame)
const CC = only(eachrow(gc_[gc_.arm .== "COI k-mer GBM", :]))

function lgbm_predict_tuned(Xtr, ytr, Xte)
    m = LightGBM.MLJInterface.LGBMRegressor(; num_iterations=Int(CC.num_iterations),
        learning_rate=Float64(CC.learning_rate), num_leaves=Int(CC.num_leaves),
        min_data_in_leaf=Int(CC.min_data_in_leaf), feature_fraction=Float64(CC.feature_fraction),
        bagging_fraction=Float64(CC.bagging_fraction), bagging_freq=Int(CC.bagging_freq),
        lambda_l1=0.0, lambda_l2=Float64(CC.lambda_l2), num_threads=1)
    mach = machine(m, DataFrame(Xtr, :auto), ytr)
    MLJBase.fit!(mach, verbosity=0)
    Float64[Float64(v) for v in MLJBase.predict(mach, DataFrame(Xte, :auto))]
end

# Sequences: BOLD and COInr pooled, longest per species
function add_longest!(best, path, namecol, seqcol)
    isfile(path) || return best
    df = CSV.read(path, DataFrame)
    for r in eachrow(df)
        (ismissing(r[namecol]) || ismissing(r[seqcol])) && continue
        sp = replace(String(r[namecol]), "_" => " ")
        s = uppercase(String(r[seqcol]))
        length(s) >= 200 || continue          # discard stubs that carry no signal
        (!haskey(best, sp) || length(s) > length(best[sp])) && (best[sp] = s)
    end
    return best
end

println("Reading COI sequences …")
coi_seq = Dict{String,String}()
add_longest!(coi_seq, BOLD_COI, :identification, :nuc)
n_bold = length(coi_seq)
add_longest!(coi_seq, COINR_COI, :identification, :sequence)
@printf("  BOLD %d species; +COInr -> %d species\n", n_bold, length(coi_seq))

data, DD, C = load_universe(extra_filter = r ->
    haskey(coi_seq, replace(String(r.ID), "_" => " ")))
const FAMS = String.(data.Family)
COI = kmer_features([coi_seq[replace(String(r.ID), "_" => " ")] for r in eachrow(data)], 4)
@printf("COI set: %d species | %d families | median length %d bp\n",
        nrow(data), length(unique(FAMS)),
        round(Int, median([length(coi_seq[replace(String(r.ID), "_" => " ")])
                           for r in eachrow(data)])))

target_rows = target_loader(data)

# Run
DONE = done_set(OUT_CSV)
isempty(DONE) || println("resuming: $(length(DONE)) combinations already done")

for (label, kind) in all_targets()
    rows, y = target_rows(label, kind)
    n = length(y); n < 100 && continue
    for (scheme, sd) in CELLS
        (label, scheme, sd) in DONE && continue
        folds = scheme == "RandomCV" ? random_folds(n, N_FOLDS, MersenneTwister(sd)) :
                                       family_folds(FAMS[rows], N_FOLDS, MersenneTwister(sd))
        pooled = Dict(a => Float64[] for a in ARMS); actual = Float64[]
        t = @elapsed for (tr, te) in folds
            (isempty(te) || length(tr) < 30) && continue
            ŷ, _ = pgls_predict(C, rows, tr, te, y)
            append!(pooled["PGLS-lambda"], ŷ)
            append!(pooled["COI k-mer GBM"], lgbm_predict_tuned(COI[rows[tr], :], y[tr], COI[rows[te], :]))
            append!(actual, y[te])
        end
        isempty(actual) && continue
        for a in ARMS
            append_row!(OUT_CSV, (target=label, arm=a, scheme=scheme, seed=sd, n=n, r2=r2(pooled[a], actual)))
        end
        @printf("  %-5s %-8s %d n=%4d  PGLS %.3f  GBM %.3f [%.0fs]\n", label, scheme, sd, n,
                r2(pooled["PGLS-lambda"], actual), r2(pooled["COI k-mer GBM"], actual), t)
        flush(stdout)
    end
end
println(OUT_CSV, ": ", nrow(CSV.read(OUT_CSV, DataFrame)), " rows")
