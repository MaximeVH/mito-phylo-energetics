# Tuned GBMs on the main AmP species set
#
# Picks one configuration per model from the gbm_tuning_*.csv files (best
# mean within-target rank) and refits it on seeds 301-305, both schemes.
# Run with OPENBLAS_NUM_THREADS=2: the PVR eigenvectors depend on the BLAS
# thread count, and 2 reproduces the published tables.
# Output: results/gbm_tuned_configs.csv, results/regression_tuned_gbms.csv.
# Resumes per (target, scheme, seed).

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

const OUT_CSV  = joinpath(OUT_DIR, "regression_tuned_gbms.csv")
const CFG_CSV  = joinpath(OUT_DIR, "gbm_tuned_configs.csv")
const SEEDS    = collect(301:305)
const ARMS     = ["Mit k-mer GBM" => "gbm_tuning_mitokmer", "Mit Evo2 GBM" => "gbm_tuning_mitoevo2",
                  "COI k-mer GBM" => "gbm_tuning_coikmer", "PVR-GBM" => "gbm_tuning_pvr"]

# one configuration per arm: best mean within-target rank
function tuned_config(stem)
    f = joinpath(OUT_DIR, stem * ".csv")
    isfile(f) || error("no tuning results: $f")
    df = unique(CSV.read(f, DataFrame), [:target, :config, :partition])
    s = df[df.partition .== "select", :]
    ntarg = length(unique(s.target))
    ntarg == 21 || error("$stem: select results for $ntarg targets, need 21")
    s.rank = zeros(nrow(s))
    for g in groupby(s, :target)
        g.rank .= ordinalrank_desc(g.r2)
    end
    mr = combine(groupby(s, :config), :rank => mean => :mean_rank, nrow => :k)
    mr = mr[mr.k .== 21, :]
    best = mr.config[argmin(mr.mean_rank)]
    row = first(eachrow(s[s.config .== best, :]))
    return row, minimum(mr.mean_rank), only(mr.mean_rank[mr.config .== 0])
end
ordinalrank_desc(v) = (o = sortperm(v, rev=true); r = similar(o, Float64); r[o] .= 1:length(v); r)

featcount(row) = hasproperty(row, :n_pcs) ? Int(row.n_pcs) :
                 hasproperty(row, :n_feat) ? Int(row.n_feat) : 0

const TUNED_CFG = Dict{String,Any}()
let rows = NamedTuple[]
    for (arm, stem) in ARMS
        row, mrank, mrank0 = tuned_config(stem)
        TUNED_CFG[arm] = row
        push!(rows, (arm=arm, source=stem, config=Int(row.config), mean_rank=mrank,
                     default_mean_rank=mrank0, n_features=featcount(row),
                     num_iterations=Int(row.num_iterations), learning_rate=Float64(row.learning_rate),
                     num_leaves=Int(row.num_leaves), min_data_in_leaf=Int(row.min_data_in_leaf),
                     feature_fraction=Float64(row.feature_fraction),
                     bagging_fraction=Float64(row.bagging_fraction), bagging_freq=Int(row.bagging_freq),
                     lambda_l2=Float64(row.lambda_l2)))
        @printf("%-14s config %2d (mean rank %.1f; default %.1f), features %d\n",
                arm, row.config, mrank, mrank0, featcount(row))
    end
    if !isfile(CFG_CSV)
        CSV.write(CFG_CSV, DataFrame(rows)); println("wrote ", CFG_CSV)
    end
end

function lgbm_cfg_predict(cfg, Xtr, ytr, Xte)
    m = LightGBM.MLJInterface.LGBMRegressor(; num_iterations=Int(cfg.num_iterations),
        learning_rate=Float64(cfg.learning_rate), num_leaves=Int(cfg.num_leaves),
        min_data_in_leaf=Int(cfg.min_data_in_leaf), feature_fraction=Float64(cfg.feature_fraction),
        bagging_fraction=Float64(cfg.bagging_fraction), bagging_freq=Int(cfg.bagging_freq),
        lambda_l1=0.0, lambda_l2=Float64(cfg.lambda_l2), num_threads=1)
    mach = machine(m, DataFrame(Xtr, :auto), ytr)
    MLJBase.fit!(mach, verbosity=0)
    Float64[Float64(v) for v in MLJBase.predict(mach, DataFrame(Xte, :auto))]
end

"""PCoA of the training species' distances; test species projected in with
Gower's formula, so the axes never depend on held-out species."""
function phylo_features(D, rows_train, rows_test, k)
    D2 = D[rows_train, rows_train] .^ 2
    n = size(D2, 1)
    r = vec(mean(D2, dims=2)); m = mean(D2)
    G = -0.5 .* (D2 .- r .- r' .+ m)
    E = eigen(Symmetric((G .+ G') ./ 2))
    idx = sortperm(E.values, rev=true)
    vals = E.values[idx]
    kk = min(k, count(>(1e-8), vals), n - 1)
    kk == 0 && return zeros(n, 0), zeros(length(rows_test), 0)
    λ = vals[1:kk]; U = E.vectors[:, idx[1:kk]]
    U .-= mean(U, dims=1)
    B = -0.5 .* ((D[rows_test, rows_train] .^ 2) .- r')
    return U .* sqrt.(λ)', (B * U) ./ sqrt.(λ)'
end

# species set: identical filter in regression_phylogenetic.jl
function longest_per_species(path, namecol, seqcol)
    df = CSV.read(path, DataFrame); best = Dict{String,String}()
    for r in eachrow(df)
        (ismissing(r[namecol]) || ismissing(r[seqcol])) && continue
        sp = replace(String(r[namecol]), "_" => " "); s = uppercase(String(r[seqcol]))
        (!haskey(best, sp) || length(s) > length(best[sp])) && (best[sp] = s)
    end
    best
end
coi_seq = longest_per_species(joinpath(DATA_DIR, "Bold_AMP_COI_Final2025.csv"), :identification, :nuc)
mito = CSV.read(joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), DataFrame)
emb_acc = CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession
embindex = Dict(String(emb_acc[i]) => i for i in eachindex(emb_acc))
mito_seq = Dict{String,String}(); embrow = Dict{String,Int}(); accmap = Dict{String,String}()
for r in eachrow(mito)
    (ismissing(r.ID) || ismissing(r.sequence)) && continue
    acc = String(r.accession); haskey(embindex, acc) || continue
    mito_seq[String(r.ID)] = String(r.sequence); embrow[String(r.ID)] = embindex[acc]; accmap[String(r.ID)] = acc
end
rax_labels = Set(parse_newick(read(RAX_TREE, String)).label)
data, DD, _ = load_universe(extra_filter = r ->
    haskey(mito_seq, String(r.ID)) &&
    haskey(coi_seq, replace(String(r.ID), "_" => " ")) &&
    get(accmap, String(r.ID), "") in rax_labels)
GC.gc()
const FAMS = String.(data.Family)
const KMER = kmer_features([mito_seq[String(r.ID)] for r in eachrow(data)], 4)
const COI  = kmer_features([coi_seq[replace(String(r.ID), "_" => " ")] for r in eachrow(data)], 4)
const EMB = let full = CSV.read(EMB_PATH, DataFrame)
    M = Matrix{Float64}(DataFrames.select(full, Not(:accession)))
    M[[embrow[String(r.ID)] for r in eachrow(data)], :]
end
GC.gc()
@printf("species set: %d\n", nrow(data))

target_rows = target_loader(data)
TARGETS = all_targets()

function evaluate(label, rows, y, scheme, seed)
    n = length(y)
    folds = scheme == "RandomCV" ? random_folds(n, N_FOLDS, MersenneTwister(seed)) :
                                   family_folds(FAMS[rows], N_FOLDS, MersenneTwister(seed))
    names_ = first.(ARMS)
    pooled = Dict(a => Float64[] for a in names_)
    actual = Float64[]
    for (tr, te) in folds
        (isempty(te) || length(tr) < 30) && continue
        p = Dict{String,Vector{Float64}}()
        c = TUNED_CFG["Mit k-mer GBM"]; p["Mit k-mer GBM"] = lgbm_cfg_predict(c, KMER[rows[tr], :], y[tr], KMER[rows[te], :])
        c = TUNED_CFG["COI k-mer GBM"]; p["COI k-mer GBM"] = lgbm_cfg_predict(c, COI[rows[tr], :], y[tr], COI[rows[te], :])
        c = TUNED_CFG["Mit Evo2 GBM"];  G1, G2 = pc_features(EMB[rows, :], tr, te, featcount(c))
        p["Mit Evo2 GBM"] = lgbm_cfg_predict(c, G1, y[tr], G2)
        c = TUNED_CFG["PVR-GBM"];       P1, P2 = phylo_features(DD, rows[tr], rows[te], featcount(c))
        p["PVR-GBM"] = lgbm_cfg_predict(c, P1, y[tr], P2)
        for a in names_
            append!(pooled[a], p[a])
        end
        append!(actual, y[te])
    end
    [(target=label, arm=a, scheme=scheme, seed=seed, n=n, r2=r2(pooled[a], actual),
      config=Int(TUNED_CFG[a].config))
     for a in names_]
end

DONE = done_set(OUT_CSV)
isempty(DONE) || println("resuming: $(length(DONE)) combinations already done")
for (label, kind) in TARGETS
    rows, y = target_rows(label, kind)
    length(y) < 100 && continue
    for scheme in ("FamilyCV", "RandomCV"), sd in SEEDS
        (label, scheme, sd) in DONE && continue
        t = @elapsed res = evaluate(label, rows, y, scheme, sd)
        for row in res; append_row!(OUT_CSV, row); end
        @printf("  %-5s %-9s seed %d  n=%4d  %s  [%.0fs]\n", label, scheme, sd, length(y),
                join([@sprintf("%s %.3f", split(r.arm)[1] * (occursin("Evo2", r.arm) ? "-evo2" : ""), r.r2) for r in res], "  "), t)
        flush(stdout)
    end
end
println(OUT_CSV, ": ", nrow(CSV.read(OUT_CSV, DataFrame)), " rows")
