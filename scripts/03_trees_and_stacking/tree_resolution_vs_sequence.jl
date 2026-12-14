# Stacking the mitogenome tree and k-mer GBM on OTL PGLS-lambda (Table 4)
#
# Ridge meta-learner on inner five-fold predictions. Random seeds 301-305;
# family-blocked seeds 302-305 (301 is the GBM tuning partition).
# Output: results/tree_resolution_vs_sequence{,_summary}.csv.
# Resumes per (target, scheme, seed).

include(joinpath(@__DIR__, "..", "..", "src", "tree_and_sequence_data.jl"))
using HypothesisTests

const OUT_CSV    = joinpath(RESULTS_DIR, "tree_resolution_vs_sequence.csv")
const SUM_CSV    = joinpath(RESULTS_DIR, "tree_resolution_vs_sequence_summary.csv")
const TNRS_CACHE = joinpath(TREE_DIR, "amp_otl_name_matches.csv")
const OTL_TREE   = joinpath(TREE_DIR, "amp_otl_induced_subtree.tre")
const LAMBDAS    = [0.0, 0.25, 0.5, 0.7, 0.85, 0.95, 1.0]
const RAND_SEEDS = 301:305
const FAM_SEEDS  = 302:305
const N_INNER    = 5
const KM  = "GBM-kmer"
const SK  = "Stack+kmer"
const SB  = "Stack+both"
const ARMS = ["OTL-PGLS", "RAxML-PGLS", KM, "Stack+RAxML", SK, SB]

gc_ = CSV.read(joinpath(RESULTS_DIR, "gbm_tuned_configs.csv"), DataFrame)
const CK = only(eachrow(gc_[gc_.arm .== "Mit k-mer GBM", :]))

"""LightGBM with the tuned mitogenome k-mer configuration."""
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

# Data
tref = CSV.read(joinpath(SCRAPE_DIR, "AMP_tref_parameters.csv"), DataFrame)
amp  = CSV.read(joinpath(SCRAPE_DIR, "AMP_collection.csv"), DataFrame)
mito = CSV.read(joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), DataFrame)
filter!(r -> !ismissing(r.Family) && !ismissing(r.Order) && !ismissing(r.Class), tref)
tref[!, :binomial] = [replace(String(r.ID), "_" => " ") for r in eachrow(tref)]
unique!(tref, :ID)

seqmap = Dict{String,String}(); accmap = Dict{String,String}()
for r in eachrow(mito)
    (ismissing(r.ID) || ismissing(r.sequence)) && continue
    seqmap[String(r.ID)] = String(r.sequence)
    accmap[String(r.ID)] = String(r.accession)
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

rax = parse_newick(read(TREE_PATH, String))
D_rax_raw, lab_rax = path_distances(rax)
H_rax = tip_depths(rax, fill(1.0, length(rax.brlen)))
rax_index = Dict(lab_rax[i] => i for i in eachindex(lab_rax))

filter!(r -> haskey(ott_index, r.ott) &&
             haskey(rax_index, get(accmap, String(r.ID), "")), tref)
data = tref
data[!, :TipO] = [ott_index[r.ott] for r in eachrow(data)]
data[!, :TipR] = [rax_index[accmap[String(r.ID)]] for r in eachrow(data)]
const N    = nrow(data)
const FAMS = String.(data.Family)

covariance(D, H, tips) =
    [Float64((H[tips[i]] + H[tips[j]] - D[tips[i], tips[j]]) / 2) for i in 1:N, j in 1:N]

const C_OTL = covariance(D_otl, H_otl, data.TipO)
const C_RAX = covariance(D_rax_raw, H_rax, data.TipR)
D_otl = nothing; D_rax_raw = nothing; GC.gc()

KMER = kmer_features([seqmap[String(r.ID)] for r in eachrow(data)], 4)
@printf("species: %d | families: %d | tuned k-mer GBM config %d (%d it, lr %.3g, %d leaves, ff %.2g, bag %.2g)\n",
        N, length(unique(FAMS)), CK.config, CK.num_iterations, CK.learning_rate, CK.num_leaves,
        CK.feature_fraction, CK.bagging_fraction)

obs = Dict{Tuple{String,String},Float64}()
for r in eachrow(amp)
    (ismissing(r.Data) || ismissing(r.Observed)) && continue
    v = r.Observed isa Number ? Float64(r.Observed) : NaN
    (isfinite(v) && v > 0) && (obs[(String(r.ID), String(r.Data))] = v)
end

function target_rows(label, kind)
    rows, y = Int[], Float64[]
    for (i, r) in enumerate(eachrow(data))
        v = kind === :lhi ? get(obs, (String(r.ID), label), NaN) :
                            (ismissing(r[Symbol(label)]) ? NaN : Float64(r[Symbol(label)]))
        (isfinite(v) && v > 0) || continue
        push!(rows, i); push!(y, log(v))
    end
    return rows, y
end
TARGETS = vcat([(t, :lhi) for t in LHI_TARGETS], [(t, :tref) for t in TREF_TARGETS])

# Estimators
function ridge_fit(X, y)
    μ = mean(X, dims=1); σ = std(X, dims=1)
    σ[vec(σ .< 1e-8 .* max.(abs.(μ), 1.0))] .= 1.0
    Z = (X .- μ) ./ σ
    ȳ = mean(y); yc = y .- ȳ
    F = svd(Z)
    best, bestβ = Inf, zeros(size(Z, 2))
    for λ in exp10.(range(-4, 4, length=25))
        d = F.S ./ (F.S .^ 2 .+ λ)
        β = F.V * (d .* (F.U' * yc))
        h = vec(sum((F.U .* (F.S .* d)') .* F.U, dims=2))
        e = (yc .- Z * β) ./ max.(1 .- h, 1e-6)
        s = sum(abs2, e)
        s < best && ((best, bestβ) = (s, β))
    end
    return W -> ȳ .+ ((W .- μ) ./ σ) * bestβ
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

function gls_fit(Ctr, y)
    F = cholesky!(Symmetric(Ctr); check=false)
    issuccess(F) || return nothing
    n = length(y); one_ = ones(n)
    μ = dot(one_, F \ y) / dot(one_, F \ one_)
    r = y .- μ; σ² = dot(r, F \ r) / n
    σ² > 0 || return nothing
    return (F=F, μ=μ, ℓ=-0.5 * (n * log(2π * σ²) + 2 * sum(log, diag(F.U)) + n))
end

function pgls(Cmat, rows, tr, te, y)
    Ctr = Cmat[rows[tr], rows[tr]]
    best = nothing
    for λ in LAMBDAS
        f = gls_fit(scale_lambda(Ctr, λ), y[tr])
        f === nothing && continue
        (best === nothing || f.ℓ > best.f.ℓ) && (best = (f=f, λ=λ))
    end
    best === nothing && return fill(NaN, length(te)), NaN
    Cte = Cmat[rows[te], rows[tr]]
    best.λ == 1.0 || (Cte = Cte .* best.λ)
    return best.f.μ .+ Cte * (best.f.F \ (y[tr] .- best.f.μ)), best.λ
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

function inner_base(rows, tr, y, fams, scheme, seed)
    inner = scheme == "RandomCV" ?
            random_folds(length(tr), N_INNER, MersenneTwister(seed)) :
            family_folds_random(fams[tr], N_INNER, MersenneTwister(seed))
    B = fill(NaN, length(tr), 3)
    for (itr, ite) in inner
        isempty(ite) && continue
        src, dst = tr[itr], tr[ite]
        length(src) < 30 && continue
        B[ite, 1], _ = pgls(C_OTL, rows[tr], itr, ite, y[tr])
        B[ite, 2], _ = pgls(C_RAX, rows[tr], itr, ite, y[tr])
        B[ite, 3] = lgbm_predict_tuned(KMER[rows[src], :], y[src], KMER[rows[dst], :])
    end
    return B
end

function evaluate(label, rows, y, scheme, seed)
    n = length(y); n < 200 && return NamedTuple[]
    fams = FAMS[rows]
    folds = scheme == "RandomCV" ? random_folds(n, N_FOLDS, MersenneTwister(seed)) :
                                   family_folds_random(fams, N_FOLDS, MersenneTwister(seed))
    pooled = Dict(a => Float64[] for a in ARMS); actual = Float64[]
    for (fi, (tr, te)) in enumerate(folds)
        (isempty(te) || length(tr) < 50) && continue
        ŷ_otl, _ = pgls(C_OTL, rows, tr, te, y)
        ŷ_rax, _ = pgls(C_RAX, rows, tr, te, y)
        ŷ_kmer   = lgbm_predict_tuned(KMER[rows[tr], :], y[tr], KMER[rows[te], :])
        append!(pooled["OTL-PGLS"],   ŷ_otl)
        append!(pooled["RAxML-PGLS"], ŷ_rax)
        append!(pooled[KM],           ŷ_kmer)

        B = inner_base(rows, tr, y, fams, scheme, seed + 7fi)
        ok = vec(all(isfinite, B; dims=2))
        if count(ok) >= 50
            base = hcat(ŷ_otl, ŷ_rax, ŷ_kmer)
            for (arm, cols) in (("Stack+RAxML", [1, 2]), (SK, [1, 3]), (SB, [1, 2, 3]))
                w = ridge_fit(B[ok, cols], y[tr][ok])
                append!(pooled[arm], w(base[:, cols]))
            end
        else
            for arm in ("Stack+RAxML", SK, SB)
                append!(pooled[arm], ŷ_otl)
            end
        end
        append!(actual, y[te])
    end
    isempty(actual) && return NamedTuple[]
    return [(target=label, arm=a, scheme=scheme, seed=seed, n=n, r2=r2(pooled[a], actual))
            for a in ARMS]
end

# Run (resumes per target, scheme and seed)
DONE = done_set(OUT_CSV)
isempty(DONE) || println("resuming: $(length(DONE)) combinations already done")
for (label, kind) in TARGETS
    rows, y = target_rows(label, kind)
    isempty(rows) && continue
    for (scheme, seeds) in (("RandomCV", RAND_SEEDS), ("FamilyCV", FAM_SEEDS)), sd in seeds
        (label, scheme, sd) in DONE && continue
        t = @elapsed res = evaluate(label, rows, y, scheme, sd)
        isempty(res) && continue
        for row in res; append_row!(OUT_CSV, row); end
        g(a) = res[findfirst(r -> r.arm == a, res)].r2
        @printf("  %-5s %-9s %d n=%4d  OTL=%.3f RAx=%.3f km=%.3f | +RAx=%.3f +km=%.3f +both=%.3f [%.0fs]\n",
                label, scheme, sd, length(y), g("OTL-PGLS"), g("RAxML-PGLS"), g(KM),
                g("Stack+RAxML"), g(SK), g(SB), t)
        flush(stdout)
    end
end

# Summary
tab = CSV.read(OUT_CSV, DataFrame)
println(OUT_CSV, ": ", nrow(tab), " rows")

wp(d) = (d = filter(!iszero, d); length(d) < 3 ? NaN : pvalue(ExactSignedRankTest(d)))
summ = NamedTuple[]
for scheme in ("RandomCV", "FamilyCV")
    m = combine(groupby(tab[tab.scheme .== scheme, :], [:target, :arm]), :r2 => mean => :r2)
    T = sort(unique(m.target))
    g(t, a) = only(m.r2[(m.target .== t) .& (m.arm .== a)])
    println("\n", scheme, scheme == "FamilyCV" ? " (mean of seeds 302-305)" : " (mean of seeds 301-305)",
            ", ", length(T), " targets")
    @printf("  median R2: OTL-PGLS %.3f | tuned k-mer GBM %.3f\n", median(g.(T, "OTL-PGLS")), median(g.(T, KM)))
    for (lab, a, b) in [("+ RAxML tree", "Stack+RAxML", "OTL-PGLS"), ("+ k-mer", SK, "OTL-PGLS"),
                        ("+ both", SB, "OTL-PGLS"), ("beyond own tree", SB, "Stack+RAxML")]
        d = [g(t, a) - g(t, b) for t in T]
        p = wp(d)
        push!(summ, (scheme=scheme, contrast=lab, first=a, second=b, median_delta=median(d),
                     mean_delta=mean(d), first_ahead=count(>(0), d), n_targets=length(d), p_wilcoxon=p))
        @printf("  %-16s median %+.4f  ahead %2d/%d  p %.2g\n", lab, median(d), count(>(0), d), length(d), p)
    end
end
CSV.write(SUM_CSV, DataFrame(summ)); println("\nwrote ", SUM_CSV)
