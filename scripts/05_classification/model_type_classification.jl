# Classification of typified DEB models (Tables S11, S12)
#
# Problems: ModelCategory3, ModelType11, Chordata5. Random seed 123;
# family-blocked seeds 123 and 224.
# Run with OPENBLAS_NUM_THREADS unset: the PVR eigenvectors and Evo 2 PCA
# depend on the BLAS thread count, and the default reproduces the tables.
# Output: results/model_type_classification.csv. Resumes per (problem, scheme, seed).

include(joinpath(@__DIR__, "..", "..", "src", "tree_and_sequence_data.jl"))

const OUT_CSV   = joinpath(RESULTS_DIR, "model_type_classification.csv")
const TNRS_CACHE = joinpath(TREE_DIR, "amp_otl_name_matches.csv")
const OTL_TREE   = joinpath(TREE_DIR, "amp_otl_induced_subtree.tre")
const LAMBDAS    = [0.0, 0.25, 0.5, 0.7, 0.85, 0.95, 1.0]
const OVERSAMPLE_RATIO = 0.4
const FAM_SEEDS  = [123, 224]
const ARMS = ["TaxonMode", "PhyloNN1", "PhyloNN5", "PVR-GBM", "PGLS-lambda",
              "Mit 4-mer GBM", "Mit emb GBM"]

# Data
mito = CSV.read(joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), DataFrame)
tref = CSV.read(joinpath(SCRAPE_DIR, "AMP_tref_parameters.csv"), DataFrame)
filter!(r -> !ismissing(r.Family) && !ismissing(r.Order) && !ismissing(r.Class) &&
             !ismissing(r.Phylum), tref)
tref[!, :binomial] = [replace(String(r.ID), "_" => " ") for r in eachrow(tref)]
unique!(tref, :ID)

emb_acc = CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession
embindex = Dict(String(emb_acc[i]) => i for i in eachindex(emb_acc))
seqmap = Dict{String,String}(); embrow = Dict{String,Int}()
modmap = Dict{String,String}(); catmap = Dict{String,String}()
for r in eachrow(mito)
    (ismissing(r.ID) || ismissing(r.sequence) || ismissing(r.Mod)) && continue
    acc = String(r.accession)
    haskey(embindex, acc) || continue
    seqmap[String(r.ID)] = String(r.sequence)
    embrow[String(r.ID)] = embindex[acc]
    modmap[String(r.ID)] = String(r.Mod)
    ismissing(r.Category) || (catmap[String(r.ID)] = String(r.Category))
end
filter!(r -> haskey(seqmap, String(r.ID)), tref)

mt = CSV.read(TNRS_CACHE, DataFrame)
matches = Dict(lowercase(String(r.binomial)) => Int(r.ott_id) for r in eachrow(mt))
tref[!, :ott] = [get(matches, lowercase(b), 0) for b in tref.binomial]
filter!(r -> r.ott > 0, tref)

function cladistic!(t::Tree)
    for v in eachindex(t.parent)
        p = t.parent[v]
        t.brlen[v] = (p > 0 && length(t.children[p]) >= 2) ? 1.0 : 0.0
    end
    return t
end
function tip_depths(t::Tree, bl)
    nn = length(t.parent); depth = zeros(nn); tips = Int[]
    stack = [t.root]
    while !isempty(stack)
        v = pop!(stack)
        isempty(t.children[v]) && push!(tips, v)
        for c in Iterators.reverse(t.children[v])
            depth[c] = depth[v] + bl[c]; push!(stack, c)
        end
    end
    return [depth[v] for v in tips]
end

otl = cladistic!(parse_newick(read(OTL_TREE, String)))
D_otl, lab_otl = path_distances(otl; unit_branches=false)
H_otl = tip_depths(otl, otl.brlen)
ott_index = Dict{Int,Int}()
for (i, lab) in enumerate(lab_otl)
    m = match(r"ott(\d+)", lab)
    m === nothing || (ott_index[parse(Int, m.captures[1])] = i)
end
filter!(r -> haskey(ott_index, r.ott), tref)
data = tref
data[!, :Tip]   = [ott_index[r.ott] for r in eachrow(data)]
data[!, :genus] = [String(split(b, ' ')[1]) for b in data.binomial]
const N    = nrow(data)
const FAMS = String.(data.Family)

# Cladistic distances and the implied covariance, both restricted to the
# analysis species so the matrices stay at ~2700 rather than 6350.
const DD = [Float64(D_otl[data.Tip[i], data.Tip[j]]) for i in 1:N, j in 1:N]
const C  = let t = data.Tip
    M = [Float64((H_otl[t[i]] + H_otl[t[j]] - D_otl[t[i], t[j]]) / 2) for i in 1:N, j in 1:N]
    M ./ mean(diag(M))
end
D_otl = nothing; GC.gc()

KMER = kmer_features([seqmap[String(r.ID)] for r in eachrow(data)], 4)
EMB  = let full = load_embeddings()
    full[[embrow[String(r.ID)] for r in eachrow(data)], :]
end
@printf("species: %d | families: %d\n", N, length(unique(FAMS)))

# The three problems
"""The model-category collapse: the first letter of the typified model
name groups the standard, accelerated and metamorphosing families."""
category3(mod) = startswith(mod, "s") ? "s" : startswith(mod, "a") ? "a" : "h"

const PROBLEMS = let out = Vector{Any}()
    mods = [modmap[String(r.ID)] for r in eachrow(data)]
    push!(out, ("ModelCategory3", collect(1:N), [category3(m) for m in mods]))
    push!(out, ("ModelType11", collect(1:N), mods))
    ch = [i for i in 1:N if String(data.Phylum[i]) == "Chordata"]
    push!(out, ("Chordata5", ch, mods[ch]))
    out
end
for (name, rows, labs) in PROBLEMS
    @printf("  %-14s n=%4d  classes=%2d\n", name, length(rows), length(unique(labs)))
end

# Estimators
mode_of(v) = (c = Dict{String,Int}(); for x in v; c[x] = get(c, x, 0) + 1; end;
              argmax(c))

"""Most common class in the smallest containing taxon with any training
support, descending genus -> family -> order -> class -> phylum."""
function taxon_mode(sub, labs, tr, te)
    tally = [Dict{String,Dict{String,Int}}() for _ in 1:5]
    ranks = (:genus, :Family, :Order, :Class, :Phylum)
    for t in tr, (ri, rk) in enumerate(ranks)
        k = String(sub[t, rk])
        d = get!(tally[ri], k, Dict{String,Int}())
        d[labs[t]] = get(d, labs[t], 0) + 1
    end
    grand = mode_of(labs[tr])
    return [begin
        pick = grand
        for (ri, rk) in enumerate(ranks)
            d = get(tally[ri], String(sub[i, rk]), nothing)
            if d !== nothing && !isempty(d)
                pick = argmax(d); break
            end
        end
        pick
    end for i in te]
end

scale_lambda(Csub, λ) = begin
    A = copy(Csub)
    if λ != 1.0
        d = diag(A); A .*= λ
        @inbounds for i in axes(A, 1); A[i, i] = d[i]; end
    end
    @inbounds for i in axes(A, 1); A[i, i] += 1e-8; end
    A
end

"""One-vs-rest phylogenetic BLUP. Each class indicator is a continuous trait;
the predicted class is the arg max of the per-class conditional means. The
Cholesky factor is shared across classes at a given lambda -- the covariance
does not depend on the response -- so the whole discriminant costs one grid of
factorisations, not one per class."""
function pgls_classify(rows, labs, tr, te)
    classes = sort(unique(labs[tr]))
    Ctr = C[rows[tr], rows[tr]]; Cte = C[rows[te], rows[tr]]
    Y = [labs[t] == c ? 1.0 : 0.0 for t in tr, c in classes]
    bestℓ = fill(-Inf, length(classes))
    score = zeros(length(te), length(classes))
    for λ in LAMBDAS
        A = scale_lambda(Ctr, λ)
        F = cholesky!(Symmetric(A); check=false)
        issuccess(F) || continue
        Cs = λ == 1.0 ? Cte : scale_lambda_cross(Cte, λ)
        logdet_ = 2 * sum(log, diag(F.U))
        one_ = ones(length(tr)); Ci1 = F \ one_
        for (ci, _) in enumerate(classes)
            y = Y[:, ci]
            μ = dot(one_, F \ y) / dot(one_, Ci1)
            r = y .- μ; σ² = dot(r, F \ r) / length(y)
            σ² > 0 || continue
            ℓ = -0.5 * (length(y) * log(2π * σ²) + logdet_ + length(y))
            if ℓ > bestℓ[ci]
                bestℓ[ci] = ℓ
                score[:, ci] = μ .+ Cs * (F \ r)
            end
        end
    end
    return [classes[argmax(view(score, i, :))] for i in 1:length(te)]
end

"""Pagel's lambda scales only the off-diagonals; for a cross-covariance block
every entry is off-diagonal, so the whole block scales."""
scale_lambda_cross(Cte, λ) = Cte .* λ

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
    U = U .- mean(U, dims=1)
    B = -0.5 .* ((D[rows_test, rows_train] .^ 2) .- r')
    return U .* sqrt.(λ)', (B * U) ./ sqrt.(λ)'
end

function family_folds_random(families::Vector{String}, k, rng)
    fams = shuffle(rng, unique(families))
    sizes = Dict(f => count(==(f), families) for f in fams)
    assign = Dict{String,Int}(); load = zeros(Int, k)
    for f in fams
        b = argmin(load); assign[f] = b; load[b] += sizes[f]
    end
    bucket = [findall(i -> assign[families[i]] == b, 1:length(families)) for b in 1:k]
    return [(setdiff(1:length(families), bucket[b]), bucket[b]) for b in 1:k]
end

# Evaluation
function evaluate(problem, rows, labs, scheme, seed)
    n = length(rows)
    sub = data[rows, :]; fams = FAMS[rows]
    folds = scheme == "RandomCV" ? random_folds(n, N_FOLDS, MersenneTwister(seed)) :
                                   family_folds_random(fams, N_FOLDS, MersenneTwister(seed))
    pooled = Dict(a => String[] for a in ARMS); actual = String[]
    for (fi, (tr, te)) in enumerate(folds)
        (isempty(te) || length(tr) < 50) && continue
        rng = MersenneTwister(seed + 13fi)
        append!(pooled["TaxonMode"], taxon_mode(sub, labs, tr, te))
        append!(pooled["PhyloNN1"], phylo_knn_classify(DD, rows, labs, tr, te, 1))
        append!(pooled["PhyloNN5"], phylo_knn_classify(DD, rows, labs, tr, te, KNN_K))
        append!(pooled["PGLS-lambda"], pgls_classify(rows, labs, tr, te))

        # Fitted arms follow the classification protocol: oversampled training rows.
        os = oversample_indices(labs, tr, rng; ratio=OVERSAMPLE_RATIO)
        Ptr, Pte = phylo_features(DD, rows[os], rows[te], PHYLO_K)
        append!(pooled["PVR-GBM"], lgbm_classify(Ptr, labs[os], Pte))
        append!(pooled["Mit 4-mer GBM"], lgbm_classify(KMER[rows[os], :], labs[os],
                                                       KMER[rows[te], :]))
        G1, G2 = embedding_features(EMB, rows[os], rows[te], EMB_K, rng)
        append!(pooled["Mit emb GBM"], lgbm_classify(G1, labs[os], G2))
        append!(actual, labs[te])
    end
    isempty(actual) && return NamedTuple[]
    return [(problem=problem, arm=a, scheme=scheme, seed=seed, n=n,
             n_classes=length(unique(labs)),
             accuracy=accuracy(actual, pooled[a]), kappa=cohens_kappa(actual, pooled[a]))
            for a in ARMS]
end

# Run
done = Set{Tuple{String,String,Int}}()
if isfile(OUT_CSV)
    for r in eachrow(CSV.read(OUT_CSV, DataFrame))
        push!(done, (String(r.problem), String(r.scheme), Int(r.seed)))
    end
end
isempty(done) || println("resuming: $(length(done)) combinations already done")

for (name, rows, labs) in PROBLEMS
    for (scheme, seeds) in (("RandomCV", [FAM_SEEDS[1]]), ("FamilyCV", FAM_SEEDS))
        for sd in seeds
            (name, scheme, sd) in done && continue
            t = @elapsed res = evaluate(name, rows, labs, scheme, sd)
            isempty(res) && continue
            for row in res; append_row!(OUT_CSV, row); end
            g(a) = res[findfirst(r -> r.arm == a, res)]
            @printf("  %-14s %-9s n=%4d  NN5 κ=%.3f Tax κ=%.3f PGLS κ=%.3f kmer κ=%.3f [%.0fs]\n",
                    name, scheme, length(rows), g("PhyloNN5").kappa, g("TaxonMode").kappa,
                    g("PGLS-lambda").kappa, g("Mit 4-mer GBM").kappa, t)
            flush(stdout)
        end
    end
end

# Summary
df = CSV.read(OUT_CSV, DataFrame)
println("\n", OUT_CSV, ": ", nrow(df), " rows")

for scheme in ("RandomCV", "FamilyCV")
    sub = filter(r -> r.scheme == scheme, df)
    nrow(sub) == 0 && continue
    println("\n", "="^96)
    println(scheme, scheme == "FamilyCV" ? "  (mean over $(length(FAM_SEEDS)) shuffled family partitions)" : "")
    println("="^96)
    @printf("%-16s", "problem")
    for a in ARMS; @printf(" %15s", a); end
    println()
    @printf("%-16s", "")
    for _ in ARMS; @printf(" %7s %7s", "acc", "κ"); end
    println()
    for (name, _, _) in PROBLEMS
        rows = filter(r -> r.problem == name, sub)
        nrow(rows) == 0 && continue
        ks = Dict(a => mean(filter(r -> r.arm == a, rows).kappa) for a in ARMS)
        best = maximum(values(ks))
        @printf("%-16s", name)
        for a in ARMS
            r = filter(x -> x.arm == a, rows)
            @printf(" %7.3f %s%.3f", mean(r.accuracy), ks[a] == best ? "*" : " ", ks[a])
        end
        println()
    end
end
