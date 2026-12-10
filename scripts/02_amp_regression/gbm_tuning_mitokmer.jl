# Random search for the mitogenome k-mer GBM
#
# Config 0 is the LightGBM default; configs 1..N_CONFIGS are drawn from the
# grid of Table S2 with a fixed seed. Scored on the tuning partition
# (family-blocked, seed 301); regression_tuned_gbms.jl picks the configuration.
# Output: results/gbm_tuning_mitokmer.csv. Resumes.

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

const TUNE_CSV    = joinpath(OUT_DIR, "gbm_tuning_mitokmer.csv")
const N_CONFIGS   = 30
const SCHEME      = "FamilyCV"
const SEED_SELECT = 301

# Configurations
const DEFAULT_CFG = (num_iterations=500, learning_rate=0.03, num_leaves=64,
                     min_data_in_leaf=10, feature_fraction=1.0, bagging_fraction=0.8,
                     bagging_freq=0, lambda_l2=0.1)

const CONFIGS = let rng = MersenneTwister(20261130)
    grid = (num_iterations=[250, 500, 1000, 2000], learning_rate=[0.01, 0.03, 0.05, 0.1],
            num_leaves=[8, 16, 32, 64, 128], min_data_in_leaf=[5, 10, 20, 50],
            feature_fraction=[0.3, 0.5, 0.8, 1.0], bagging_fraction=[0.5, 0.8, 1.0],
            lambda_l2=[0.0, 0.1, 1.0, 10.0])
    cfgs = [DEFAULT_CFG]
    for _ in 1:N_CONFIGS
        bf = rand(rng, grid.bagging_fraction)
        push!(cfgs, (num_iterations=rand(rng, grid.num_iterations),
                     learning_rate=rand(rng, grid.learning_rate),
                     num_leaves=rand(rng, grid.num_leaves),
                     min_data_in_leaf=rand(rng, grid.min_data_in_leaf),
                     feature_fraction=rand(rng, grid.feature_fraction),
                     bagging_fraction=bf, bagging_freq=bf < 1 ? 1 : 0,
                     lambda_l2=rand(rng, grid.lambda_l2)))
    end
    cfgs
end

function lgbm_cfg_predict(cfg, Xtr, ytr, Xte)
    m = LightGBM.MLJInterface.LGBMRegressor(; num_iterations=cfg.num_iterations,
        learning_rate=cfg.learning_rate, num_leaves=cfg.num_leaves,
        min_data_in_leaf=cfg.min_data_in_leaf, feature_fraction=cfg.feature_fraction,
        bagging_fraction=cfg.bagging_fraction, bagging_freq=cfg.bagging_freq,
        lambda_l1=0.0, lambda_l2=cfg.lambda_l2, num_threads=1)
    mach = machine(m, DataFrame(Xtr, :auto), ytr)
    MLJBase.fit!(mach, verbosity=0)
    return Float64[Float64(v) for v in MLJBase.predict(mach, DataFrame(Xte, :auto))]
end

function folds_for(rows, seed)
    n = length(rows)
    SCHEME == "RandomCV" ? random_folds(n, N_FOLDS, MersenneTwister(seed)) :
                           family_folds(FAMS[rows], N_FOLDS, MersenneTwister(seed))
end

function score_cfg(cfg, rows, y, seed)
    pooled = Float64[]; actual = Float64[]
    for (tr, te) in folds_for(rows, seed)
        (isempty(te) || length(tr) < 30) && continue
        append!(pooled, lgbm_cfg_predict(cfg, KMER[rows[tr], :], y[tr], KMER[rows[te], :]))
        append!(actual, y[te])
    end
    return r2(pooled, actual)
end

# Species set: identical filter in regression_phylogenetic.jl
begin
    function longest_per_species(path, namecol, seqcol)
        df = CSV.read(path, DataFrame); best = Dict{String,String}()
        for r in eachrow(df)
            (ismissing(r[namecol]) || ismissing(r[seqcol])) && continue
            sp = replace(String(r[namecol]), "_" => " "); s = uppercase(String(r[seqcol]))
            (!haskey(best, sp) || length(s) > length(best[sp])) && (best[sp] = s)
        end
        return best
    end
    coi_seq = longest_per_species(joinpath(DATA_DIR, "Bold_AMP_COI_Final2025.csv"), :identification, :nuc)
    mito = CSV.read(joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), DataFrame)
    emb_acc = CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession
    embindex = Set(String.(emb_acc))
    mito_seq = Dict{String,String}(); accmap = Dict{String,String}()
    for r in eachrow(mito)
        (ismissing(r.ID) || ismissing(r.sequence)) && continue
        acc = String(r.accession); acc in embindex || continue
        mito_seq[String(r.ID)] = String(r.sequence); accmap[String(r.ID)] = acc
    end
    rax = parse_newick(read(RAX_TREE, String))
    rax_labels = Set(rax.label)
    data, _, _ = load_universe(extra_filter = r ->
        haskey(mito_seq, String(r.ID)) &&
        haskey(coi_seq, replace(String(r.ID), "_" => " ")) &&
        get(accmap, String(r.ID), "") in rax_labels)
    const FAMS = String.(data.Family)
    const KMER = kmer_features([mito_seq[String(r.ID)] for r in eachrow(data)], 4)
    @printf("species set: %d species | %d families | %d configs + default\n",
            nrow(data), length(unique(FAMS)), N_CONFIGS)
    nrow(data) == 2595 || @warn "species set differs from the paper's 2595"

    target_rows = target_loader(data)
    TARGETS = all_targets()

    outpath = TUNE_CSV
    done = Set{Tuple{String,Int,String}}()
    if isfile(outpath)
        for r in eachrow(CSV.read(outpath, DataFrame))
            push!(done, (String(r.target), Int(r.config), String(r.partition)))
        end
    end
    isempty(done) || println("resuming: $(length(done)) rows already on disk")

    for (label, kind) in TARGETS
        rows, y = target_rows(label, kind)
        length(y) < 100 && continue
        for (ci, cfg) in enumerate(CONFIGS)
            c = ci - 1
            if (label, c, "select") in done
                continue
            end
            t = @elapsed v = score_cfg(cfg, rows, y, SEED_SELECT)
            append_row!(outpath, merge((target=label, n=length(y), scheme=SCHEME, partition="select",
                                        seed=SEED_SELECT, config=c, r2=v, seconds=t), cfg))
            @printf("  %-5s cfg %2d  R2 %.3f  [%.0fs]\n", label, c, v, t); flush(stdout)
        end
    end
end
