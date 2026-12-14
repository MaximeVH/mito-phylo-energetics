# Sensitivity to AmP's guessed observations (Table S8)
#
# PGLS-lambda and the tuned mitogenome k-mer GBM, with all values and with
# guesses removed, on four family-blocked partitions (seeds 302-305;
# 301 is the GBM tuning partition). Per-target values are means over them.
# Output: results/guessed_parameter_sensitivity{,_summary}.csv. Resumes per (target, seed).

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))
using HypothesisTests

const OUT_CSV   = joinpath(OUT_DIR, "guessed_parameter_sensitivity.csv")
const SUM_CSV   = joinpath(OUT_DIR, "guessed_parameter_sensitivity_summary.csv")
const COI_FILE  = joinpath(DATA_DIR, "Bold_AMP_COI_Final2025.csv")
const MITO_FILE = joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv")
const GUESS_SEEDS = 302:305

gc_ = CSV.read(joinpath(OUT_DIR, "gbm_tuned_configs.csv"), DataFrame)
const CK = only(eachrow(gc_[gc_.arm .== "Mit k-mer GBM", :]))
function lgbm_predict_tuned(Xtr, ytr, Xte)
    m = LightGBM.MLJInterface.LGBMRegressor(; num_iterations=Int(CK.num_iterations),
        learning_rate=Float64(CK.learning_rate), num_leaves=Int(CK.num_leaves),
        min_data_in_leaf=Int(CK.min_data_in_leaf), feature_fraction=Float64(CK.feature_fraction),
        bagging_fraction=Float64(CK.bagging_fraction), bagging_freq=Int(CK.bagging_freq),
        lambda_l1=0.0, lambda_l2=Float64(CK.lambda_l2), num_threads=1)
    mach = machine(m, DataFrame(Xtr, :auto), ytr)
    MLJBase.fit!(mach, verbosity=0)
    Float64[Float64(v) for v in MLJBase.predict(mach, DataFrame(Xte, :auto))]
end

function guess_flags()
    amp = CSV.read(joinpath(SCRAPE_DIR, "AMP_collection.csv"), DataFrame)
    g = Dict{Tuple{String,String},Bool}()
    for r in eachrow(amp)
        (ismissing(r.Data) || ismissing(r.Observed)) && continue
        v = r.Observed isa Number ? Float64(r.Observed) : NaN
        (isfinite(v) && v > 0) || continue
        ref = ismissing(r.Reference) ? "" : lowercase(String(r.Reference))
        g[(String(r.ID), String(r.Data))] = occursin("guess", ref)
    end
    return g
end
GUESS = guess_flags()

function longest_per_species(path, namecol, seqcol)
    df = CSV.read(path, DataFrame)
    best = Dict{String,String}()
    for r in eachrow(df)
        (ismissing(r[namecol]) || ismissing(r[seqcol])) && continue
        sp = replace(String(r[namecol]), "_" => " ")
        s = uppercase(String(r[seqcol]))
        (!haskey(best, sp) || length(s) > length(best[sp])) && (best[sp] = s)
    end
    return best
end
coi_seq = longest_per_species(COI_FILE, :identification, :nuc)
mito = CSV.read(MITO_FILE, DataFrame)
emb_acc = CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession
embindex = Dict(String(emb_acc[i]) => i for i in eachindex(emb_acc))
mito_seq = Dict{String,String}()
for r in eachrow(mito)
    (ismissing(r.ID) || ismissing(r.sequence)) && continue
    haskey(embindex, String(r.accession)) || continue
    mito_seq[String(r.ID)] = String(r.sequence)
end
data, _, C = load_universe(extra_filter = r ->
    haskey(mito_seq, String(r.ID)) &&
    haskey(coi_seq, replace(String(r.ID), "_" => " ")))
const FAMS = String.(data.Family)
const IDS  = String.(data.ID)
KMER = kmer_features([mito_seq[String(r.ID)] for r in eachrow(data)], 4)
target_rows = target_loader(data)
@printf("universe: %d species | tuned k-mer config %d\n", nrow(data), CK.config)

done = isfile(OUT_CSV) ? let t = CSV.read(OUT_CSV, DataFrame); Set(zip(String.(t.target), t.seed)) end : Set{Tuple{String,Int}}()
for SEED in GUESS_SEEDS, (label, kind) in [t for t in all_targets() if t[2] === :lhi]
    (label, SEED) in done && continue
    rows, y = target_rows(label, kind)
    length(y) < 200 && continue
    isg = [get(GUESS, (IDS[i], label), false) for i in rows]
    ng = count(isg)
    (ng < 30 || ng > length(y) - 30) && continue
    folds = family_folds(FAMS[rows], N_FOLDS, MersenneTwister(SEED))
    t0 = time()
    pp, pb, act = Float64[], Float64[], Float64[]
    for (tr, te) in folds
        (isempty(te) || length(tr) < 60) && continue
        pr, _ = pgls_predict(C, rows, tr, te, y)
        append!(pp, pr)
        append!(pb, lgbm_predict_tuned(KMER[rows[tr], :], y[tr], KMER[rows[te], :]))
        append!(act, y[te])
    end
    pp2, pb2, act2 = Float64[], Float64[], Float64[]
    for (tr, te) in folds
        trm = [i for i in tr if !isg[i]]; tem = [i for i in te if !isg[i]]
        (isempty(tem) || length(trm) < 60) && continue
        pr, _ = pgls_predict(C, rows, trm, tem, y)
        append!(pp2, pr)
        append!(pb2, lgbm_predict_tuned(KMER[rows[trm], :], y[trm], KMER[rows[tem], :]))
        append!(act2, y[tem])
    end
    row = (target=label, seed=SEED, n=length(y), pct_guess=100ng/length(y),
           pgls_all=r2(pp, act), gbm_all=r2(pb, act), pgls_clean=r2(pp2, act2), gbm_clean=r2(pb2, act2))
    append_row!(OUT_CSV, row)
    @printf("  %-5s %d n=%4d  all: PGLS %.3f GBM %.3f | measured only: PGLS %.3f GBM %.3f [%.0fs]\n",
            label, SEED, row.n, row.pgls_all, row.gbm_all, row.pgls_clean, row.gbm_clean, time() - t0)
    flush(stdout)
end

# summary
df = CSV.read(OUT_CSV, DataFrame)
println(OUT_CSV, ": ", nrow(df), " rows")
df = combine(groupby(df, :target),   # mean over partitions
             [c => mean => c for c in (:n, :pct_guess, :pgls_all, :gbm_all, :pgls_clean, :gbm_clean)]...)

wp(d) = (d = filter(!iszero, filter(isfinite, d)); pvalue(ExactSignedRankTest(d)))
rows = NamedTuple[]
for (nm, s) in [("all observations", "all"), ("measured only (train and test)", "clean")]
    p = df[!, "pgls_$s"]; g = df[!, "gbm_$s"]; d = p .- g
    push!(rows, (evaluated_on=nm, pgls_median=median(p), gbm_median=median(g),
                 gap_median=median(d), pgls_ahead=count(>(0), d), n_targets=length(d), p_wilcoxon=wp(d)))
    @printf("  %-31s PGLS %.3f  GBM %.3f  gap %+.3f  %2d/%d  p %.2g\n",
            nm, median(p), median(g), median(d), count(>(0), d), length(d), wp(d))
end
CSV.write(SUM_CSV, DataFrame(rows)); println("wrote ", SUM_CSV)
