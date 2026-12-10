# Phylogenetic and mitogenomic prediction of basal metabolic rate
#
# BMR_TAG = bmr (AnAge) or bmr_genoud (Genoud et al. 2018). Run after
# bmr_dataset.jl, fetch_comadre_data.py with FETCH_TAG=$BMR_TAG, and
# regression_tuned_gbms.jl (for the GBM configuration).
# Output: results/<tag>_comparison.csv (Table S10, Fig 5)

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

const TAG = get(ENV, "BMR_TAG", "bmr")
const TRAITS = joinpath(RESULTS_DIR, "$(TAG)_traits.csv")
const TNRS = joinpath(TREE_DIR, "$(TAG)_otl_name_matches.csv")
const TREE = joinpath(TREE_DIR, "$(TAG)_otl_induced_subtree.tre")
const MITO = joinpath(INPUT_DIR, TAG, "$(TAG)_mitogenomes.csv")
const OUT = joinpath(RESULTS_DIR, "$(TAG)_comparison.csv")
const SEEDS = [301, 302, 303, 304, 305]
const N_PC = 10
const GBM = "Mito k-mer GBM"
const ARMS = ["TaxonMean", "PhyloNN1", "PGLS-lambda", GBM, "PGLS+PC"]

# Tuned GBM configuration (chosen on AmP; no BMR data entered the choice)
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

# Species: BMR, OTL tip and mitogenome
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
# a species without a known family is blocked with its genus
data[!, :Family] = [ismissing(f) || f == "NA" ? "genus_" * g : String(f) for (f, g) in zip(data.family, data.genus)]
data[!, :Order] = String.(data.order)
data[!, :Class] = String.(data.class); data[!, :Phylum] = fill("Chordata", nrow(data))
const N = nrow(data)
t_idx = [tip[o] for o in data.ott]
const C = [(depth[t_idx[i]] + depth[t_idx[j]] - D[t_idx[i], t_idx[j]]) / 2 for i in 1:N, j in 1:N]
const DD = D[t_idx, t_idx]
const KMER = kmer_features([seq[String(s)] for s in data.species], 4)
const FAMS = String.(data.Family)
const LB = log.(data.bmr_W)
const LM = log.(data.mass_g)
@printf("BMR species: %d; with OTL tip and mitogenome: %d (%d mammals, %d birds; %d families)\n",
        nrow(tr_df), N, count(==("Mammalia"), data.Class), count(==("Aves"), data.Class), length(unique(FAMS)))
@printf("tuned k-mer GBM: configuration %d\n", CK.config)

# Estimators not in the shared file (as in comadre_comparison.jl)
phylonn1(y, tr, te) = [y[tr[argmin([DD[i, j] for j in tr])]] for i in te]

"""ML fit of y[rows] = X beta + e, e ~ N(0, sigma^2 C(lambda)) over the lambda grid."""
function pgls_cov_fit(y, X, rows)
    best = nothing
    C0 = C[rows, rows]
    for λ in LAMBDAS
        F = cholesky!(Symmetric(scale_lambda(C0, λ)); check=false); issuccess(F) || continue
        Wx = F.L \ X[rows, :]; Wy = F.L \ y[rows]
        β = Wx \ Wy; r = Wy .- Wx * β; n = length(rows); σ² = dot(r, r) / n
        ℓ = -0.5 * (n * log(2π * σ²) + 2 * sum(log, diag(F.U)) + n)
        (best === nothing || ℓ > best.ℓ) && (best = (ℓ=ℓ, β=β, F=F, λ=λ, σ²=σ²))
    end
    return best
end

function pgls_cov_predict(y, X, tr, te)
    f = pgls_cov_fit(y, X, tr)
    Cte = C[te, tr] .* (f.λ == 1.0 ? 1.0 : f.λ)
    return X[te, :] * f.β .+ Cte * (f.F \ (y[tr] .- X[tr, :] * f.β))
end

ols_slope(x, y) = (xm = mean(x); sum((x .- xm) .* (y .- mean(y))) / sum((x .- xm) .^ 2))

# Cross-validation
rows_out = NamedTuple[]
all_rows = collect(1:N)
slopes = Float64[]
for target in ("log_bmr", "mass_corrected"), scheme in ("RandomCV", "FamilyCV"), seed in SEEDS
    rng = MersenneTwister(seed)
    folds = scheme == "RandomCV" ? random_folds(N, N_FOLDS, rng) : family_folds(FAMS, N_FOLDS, rng)
    preds = Dict(a => fill(NaN, N) for a in ARMS); truth = fill(NaN, N)
    for (tr, te) in folds
        (isempty(te) || length(tr) < 30) && continue
        b = ols_slope(LM[tr], LB[tr])
        target == "mass_corrected" && push!(slopes, b)
        y = target == "log_bmr" ? copy(LB) : LB .- b .* LM
        truth[te] = y[te]
        preds["TaxonMean"][te] = taxon_mean_predict(data, y, tr, te)
        preds["PhyloNN1"][te] = phylonn1(y, tr, te)
        preds["PGLS-lambda"][te], _ = pgls_predict(C, all_rows, tr, te, y)
        preds[GBM][te] = lgbm_predict_tuned(KMER[tr, :], y[tr], KMER[te, :])
        Ptr, Pte = pc_features(KMER, tr, te, N_PC)
        X = zeros(N, N_PC + 1); X[:, 1] .= 1; X[tr, 2:end] = Ptr; X[te, 2:end] = Pte
        preds["PGLS+PC"][te] = pgls_cov_predict(y, X, tr, te)
    end
    for arm in ARMS
        push!(rows_out, (target=target, arm=arm, scheme=scheme, seed=seed, n=N, r2=r2(preds[arm], truth)))
    end
    @printf("%-15s %-9s seed %d done\n", target, scheme, seed); flush(stdout)
end
df = DataFrame(rows_out)
CSV.write(OUT, df)
println("wrote ", OUT)

# Summary
@printf("\nallometric slope b over the %d training folds: median %.3f, range %.3f-%.3f\n",
        length(slopes), median(slopes), extrema(slopes)...)
m = combine(groupby(df, [:target, :arm, :scheme]), :r2 => mean => :r2, :r2 => std => :sd)
for target in ("log_bmr", "mass_corrected")
    println("\n== ", target, " (mean R² ± sd over ", length(SEEDS), " partitions)")
    for scheme in ("RandomCV", "FamilyCV")
        s = filter(r -> r.target == target && r.scheme == scheme, m)
        print("  ", rpad(scheme, 9))
        for a in ARMS
            r = only(filter(x -> x.arm == a, s)); @printf(" %s %.3f±%.3f |", a, r.r2, r.sd)
        end
        println()
        d = filter(r -> r.target == target && r.scheme == scheme, df)
        g(a) = sort(filter(r -> r.arm == a, d), :seed).r2
        @printf("    PGLS − GBM %+.3f (ahead in %d/%d partitions); PGLS+PC − PGLS %+.4f (better in %d/%d)\n",
                mean(g("PGLS-lambda") .- g(GBM)), count(g("PGLS-lambda") .> g(GBM)),
                length(SEEDS), mean(g("PGLS+PC") .- g("PGLS-lambda")), count(g("PGLS+PC") .> g("PGLS-lambda")),
                length(SEEDS))
    end
end
