# Random search for the COI k-mer GBM and PVR
#
# Same species, folds and LightGBM draws as gbm_tuning_mitokmer.jl; PVR also
# draws the number of eigenvectors from K_GRID. Config 0 is the default.
# Scored on the tuning partition (family-blocked, seed 301).
# Output: results/gbm_tuning_coikmer.csv, results/gbm_tuning_pvr.csv. Resumes.

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

const N_COI        = 30
const N_PVR        = 40
const SCHEME       = "FamilyCV"
const SEED_SELECT  = 301
const PHYLO_K      = 60
const K_GRID       = [10, 20, 40, 60, 100, 150]
const K_MAX        = maximum(K_GRID)
const STEMS        = Dict("coi" => "gbm_tuning_coikmer", "pvr" => "gbm_tuning_pvr")

const BASE_CFG = (num_iterations=500, learning_rate=0.03, num_leaves=64,
                  min_data_in_leaf=10, feature_fraction=1.0, bagging_fraction=0.8,
                  bagging_freq=0, lambda_l2=0.1)

function draw_configs(n; with_k)
    rng = MersenneTwister(20261130); rngk = MersenneTwister(20261202)
    grid = (num_iterations=[250, 500, 1000, 2000], learning_rate=[0.01, 0.03, 0.05, 0.1],
            num_leaves=[8, 16, 32, 64, 128], min_data_in_leaf=[5, 10, 20, 50],
            feature_fraction=[0.3, 0.5, 0.8, 1.0], bagging_fraction=[0.5, 0.8, 1.0],
            lambda_l2=[0.0, 0.1, 1.0, 10.0])
    cfgs = [merge((n_feat=with_k ? PHYLO_K : 0,), BASE_CFG)]
    for _ in 1:n
        bf = rand(rng, grid.bagging_fraction)       # same draw order as the k-mer run
        g = (num_iterations=rand(rng, grid.num_iterations),
             learning_rate=rand(rng, grid.learning_rate),
             num_leaves=rand(rng, grid.num_leaves),
             min_data_in_leaf=rand(rng, grid.min_data_in_leaf),
             feature_fraction=rand(rng, grid.feature_fraction),
             bagging_fraction=bf, bagging_freq=bf < 1 ? 1 : 0,
             lambda_l2=rand(rng, grid.lambda_l2))
        push!(cfgs, merge((n_feat=with_k ? rand(rngk, K_GRID) : 0,), g))
    end
    cfgs
end
const CONFIGS = Dict("coi" => draw_configs(N_COI; with_k=false),
                     "pvr" => draw_configs(N_PVR; with_k=true))

function lgbm_cfg_predict(cfg, Xtr, ytr, Xte)
    m = LightGBM.MLJInterface.LGBMRegressor(; num_iterations=cfg.num_iterations,
        learning_rate=cfg.learning_rate, num_leaves=cfg.num_leaves,
        min_data_in_leaf=cfg.min_data_in_leaf, feature_fraction=cfg.feature_fraction,
        bagging_fraction=cfg.bagging_fraction, bagging_freq=cfg.bagging_freq,
        lambda_l1=0.0, lambda_l2=cfg.lambda_l2, num_threads=1)
    mach = machine(m, DataFrame(Xtr, :auto), ytr)
    MLJBase.fit!(mach, verbosity=0)
    Float64[Float64(v) for v in MLJBase.predict(mach, DataFrame(Xte, :auto))]
end

"""PCoA of the training species' distances; test species projected in with
Gower's formula."""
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

# Per-fold features for one arm/target/partition: [(tr, te, X1, X2)]
function fold_features(arm, rows, seed)
    out = []
    for (tr, te) in family_folds(FAMS[rows], N_FOLDS, MersenneTwister(seed))
        (isempty(te) || length(tr) < 30) && continue
        if arm == "coi"
            push!(out, (tr, te, COI[rows[tr], :], COI[rows[te], :]))
        else
            P1, P2 = phylo_features(DD, rows[tr], rows[te], K_MAX)
            push!(out, (tr, te, P1, P2))
        end
    end
    out
end

function score_cfg(cfg, cache, y)
    pooled = Float64[]; actual = Float64[]
    for (tr, te, X1, X2) in cache
        k = cfg.n_feat == 0 ? size(X1, 2) : min(cfg.n_feat, size(X1, 2))
        append!(pooled, lgbm_cfg_predict(cfg, X1[:, 1:k], y[tr], X2[:, 1:k]))
        append!(actual, y[te])
    end
    r2(pooled, actual)
end

begin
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
    emb_acc = Set(String.(CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession))
    mito_ok = Set{String}(); accmap = Dict{String,String}()
    for r in eachrow(mito)
        (ismissing(r.ID) || ismissing(r.sequence)) && continue
        acc = String(r.accession); acc in emb_acc || continue
        push!(mito_ok, String(r.ID)); accmap[String(r.ID)] = acc
    end
    rax_labels = Set(parse_newick(read(RAX_TREE, String)).label)
    data, DD, _ = load_universe(extra_filter = r ->
        String(r.ID) in mito_ok &&
        haskey(coi_seq, replace(String(r.ID), "_" => " ")) &&
        get(accmap, String(r.ID), "") in rax_labels)
    GC.gc()
    const FAMS = String.(data.Family)
    const COI = kmer_features([coi_seq[replace(String(r.ID), "_" => " ")] for r in eachrow(data)], 4)
    @printf("species set: %d | COI configs %d + default | PVR configs %d + default\n",
            nrow(data), N_COI, N_PVR)
    nrow(data) == 2595 || @warn "species set differs from the paper's 2595"

    target_rows = target_loader(data)
    TARGETS = all_targets()

    for (label, kind) in TARGETS
        rows, y = target_rows(label, kind)
        length(y) < 100 && continue
        for arm in ("pvr", "coi")
            stem = STEMS[arm]; cfgs = CONFIGS[arm]
            outpath = joinpath(OUT_DIR, stem * ".csv")
            done = Set{Tuple{String,Int,String}}()
            if isfile(outpath)
                for r in eachrow(CSV.read(outpath, DataFrame))
                    push!(done, (String(r.target), Int(r.config), String(r.partition)))
                end
            end
            if any((label, c, "select") ∉ done for c in 0:length(cfgs)-1)
                cache = fold_features(arm, rows, SEED_SELECT)
                for (ci, cfg) in enumerate(cfgs)
                    c = ci - 1
                    (label, c, "select") in done && continue
                    t = @elapsed v = score_cfg(cfg, cache, y)
                    append_row!(outpath, merge((target=label, n=length(y), scheme=SCHEME, partition="select",
                                                seed=SEED_SELECT, config=c, r2=v, seconds=t), cfg))
                    @printf("  %-3s %-5s cfg %2d k=%3d  R2 %.3f  [%.0fs]\n", arm, label, c, cfg.n_feat, v, t)
                    flush(stdout)
                end
                cache = nothing; GC.gc()
            end
        end
    end
end
