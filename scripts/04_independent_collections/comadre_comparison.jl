# Phylogenetic and mitogenomic prediction of COMADRE life-history traits
#
# Run after comadre_life_history.jl, fetch_comadre_data.py and
# regression_tuned_gbms.jl (for the GBM configuration).
# Output: results/comadre_comparison.csv (Table S9, Fig 5)

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

const TRAITS = joinpath(RESULTS_DIR, "comadre_traits.csv")
const TNRS = joinpath(TREE_DIR, "comadre_otl_name_matches.csv")
const TREE = joinpath(TREE_DIR, "comadre_otl_induced_subtree.tre")
const MITO = joinpath(INPUT_DIR, "comadre", "comadre_mitogenomes.csv")
const OUT = joinpath(RESULTS_DIR, "comadre_comparison.csv")
const TARGETS = ["life_expectancy", "longevity", "generation_time", "maturity_age"]
const SEEDS = [301, 302, 303, 304, 305]
const N_PC = 10
const GBM = "Mito k-mer GBM"
const ARMS = ("TaxonMean", "PhyloNN1", "PGLS-lambda", GBM, "PGLS+PC")

# Tuned GBM configuration (chosen on AmP; no COMADRE data entered the choice)
gc_ = CSV.read(joinpath(RESULTS_DIR, "gbm_tuned_configs.csv"), DataFrame)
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

# Species: traits, OTL tip and mitogenome
tr_df = CSV.read(TRAITS, DataFrame)
ott = Dict(lowercase(String(r.binomial)) => Int(r.ott_id) for r in eachrow(CSV.read(TNRS, DataFrame)))
mito = CSV.read(MITO, DataFrame)
seq = Dict(replace(String(r.species), " " => "_") => String(r.sequence)
           for r in eachrow(mito) if !ismissing(r.sequence) && length(r.sequence) > 10_000)

tree = cladistic!(parse_newick(read(TREE, String)))
D, labels, depth = path_distances(tree, tree.brlen)
tip = Dict{Int,Int}()
for (i, l) in enumerate(labels)
    m = match(r"ott(\d+)", l); m === nothing || (tip[parse(Int, m.captures[1])] = i)
end
tr_df[!, :ott] = [get(ott, lowercase(replace(String(s), "_" => " ")), 0) for s in tr_df.species]
data = filter(r -> haskey(tip, r.ott) && haskey(seq, String(r.species)), tr_df)
data[!, :genus] = [split(String(s), "_")[1] for s in data.species]
for c in (:family, :order, :class)
    data[!, c] = [ismissing(x) ? "NA" : String(x) for x in data[!, c]]
end
data[!, :Family] = data.family; data[!, :Order] = data.order; data[!, :Class] = data.class
data[!, :Phylum] = fill("Animalia", nrow(data))
const N = nrow(data)
t_idx = [tip[o] for o in data.ott]
const C = [(depth[t_idx[i]] + depth[t_idx[j]] - D[t_idx[i], t_idx[j]]) / 2 for i in 1:N, j in 1:N]
const DD = D[t_idx, t_idx]
const KMER = kmer_features([seq[String(s)] for s in data.species], 4)
const FAMS = String.(data.family)
@printf("COMADRE species with traits: %d; with OTL tip and mitogenome: %d (%d families, %d classes)\n",
        nrow(tr_df), N, length(unique(FAMS)), length(unique(data.class)))
println("classes: ", sort(collect(Dict(c => count(==(c), data.class) for c in unique(data.class))), by=last, rev=true))
@printf("tuned k-mer GBM: configuration %d\n", CK.config)

# Estimators not in the shared file
phylonn1(y, tr, te) = [y[tr[argmin([DD[i, j] for j in tr])]] for i in te]

"""PGLS-lambda with covariates X in the mean: ML over the lambda grid, BLUP at te."""
function pgls_cov_predict(y, X, tr, te)
    best = nothing
    Ctr0 = C[tr, tr]
    for λ in LAMBDAS
        Ctr = scale_lambda(Ctr0, λ)
        F = cholesky!(Symmetric(Ctr); check=false); issuccess(F) || continue
        Wx = F.L \ X[tr, :]; Wy = F.L \ y[tr]
        β = Wx \ Wy; r = Wy .- Wx * β; n = length(tr); σ² = dot(r, r) / n
        ℓ = -0.5 * (n * log(2π * σ²) + 2 * sum(log, diag(F.U)) + n)
        (best === nothing || ℓ > best.ℓ) && (best = (ℓ=ℓ, β=β, F=F, λ=λ))
    end
    Cte = C[te, tr] .* (best.λ == 1.0 ? 1.0 : best.λ)
    res = y[tr] .- X[tr, :] * best.β
    return X[te, :] * best.β .+ Cte * (best.F \ res)
end

"""Log-transformed target on all rows of `data` (NaN where missing)."""
y_full(v) = [isfinite(x) && x > 0 ? log(x) : NaN for x in v]

# Cross-validation
rows_out = NamedTuple[]
all_rows = collect(1:N)
for target in TARGETS
    v = Float64.(data[!, target])
    ok = findall(x -> isfinite(x) && x > 0, v)
    y = log.(v[ok]); yf = y_full(v)
    length(y) < 60 && continue
    fams = FAMS[ok]
    for scheme in ("RandomCV", "FamilyCV"), seed in SEEDS
        rng = MersenneTwister(seed)
        folds = scheme == "RandomCV" ? random_folds(length(y), N_FOLDS, rng) : family_folds(fams, N_FOLDS, rng)
        preds = Dict(a => fill(NaN, length(y)) for a in ARMS)
        for (trf, tef) in folds
            (isempty(tef) || length(trf) < 30) && continue
            tr, te = ok[trf], ok[tef]                    # rows of `data`
            preds["TaxonMean"][tef] = taxon_mean_predict(data, yf, tr, te)
            preds["PhyloNN1"][tef] = phylonn1(yf, tr, te)
            p, _ = pgls_predict(C, all_rows, tr, te, yf)
            preds["PGLS-lambda"][tef] = p
            preds[GBM][tef] = lgbm_predict_tuned(KMER[tr, :], y[trf], KMER[te, :])
            Ptr, Pte = pc_features(KMER, tr, te, N_PC)
            X = zeros(N, N_PC + 1); X[:, 1] .= 1; X[tr, 2:end] = Ptr; X[te, 2:end] = Pte
            preds["PGLS+PC"][tef] = pgls_cov_predict(yf, X, tr, te)
        end
        for a in ARMS
            push!(rows_out, (target=target, arm=a, scheme=scheme, seed=seed, n=length(y), r2=r2(preds[a], y)))
        end
    end
    @printf("%-16s n=%3d done\n", target, length(y)); flush(stdout)
end

df = DataFrame(rows_out)
CSV.write(OUT, df)
println("wrote ", OUT)

# Summary
m = combine(groupby(df, [:target, :arm, :scheme]), :r2 => mean => :r2)
for scheme in ("RandomCV", "FamilyCV")
    println("\n== ", scheme, " (mean R² over ", length(SEEDS), " partitions)")
    u = unstack(filter(r -> r.scheme == scheme, m), :target, :arm, :r2)
    show(stdout, MIME("text/plain"), u; allcols=true); println()
    d = u[!, "PGLS-lambda"] .- u[!, GBM]
    dpc = u[!, "PGLS+PC"] .- u[!, "PGLS-lambda"]
    @printf("  PGLS − GBM median %+.3f (ahead %d/%d); PGLS+PC − PGLS median %+.4f (better %d/%d)\n",
            median(d), count(>(0), d), length(d), median(dpc), count(>(0), dpc), length(dpc))
end
