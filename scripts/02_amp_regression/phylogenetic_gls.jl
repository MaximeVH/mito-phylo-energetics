# PGLS-lambda on every AmP species with an OTL tip
#
# Seeds 301-305, random and family-blocked. Needs the OTL caches
# (fetch_open_tree.py).
# Output: results/phylogenetic_gls.csv. Resumes per (target, scheme, seed).
# Run with OPENBLAS_NUM_THREADS=2.

include(joinpath(@__DIR__, "..", "..", "src", "tree_and_sequence_data.jl"))

const OUT_CSV    = joinpath(RESULTS_DIR, "phylogenetic_gls.csv")
const TNRS_CACHE = joinpath(TREE_DIR, "amp_otl_name_matches.csv")
const TREE_CACHE = joinpath(TREE_DIR, "amp_otl_induced_subtree.tre")
const LAMBDAS    = [0.0, 0.25, 0.5, 0.7, 0.85, 0.95, 1.0]
const SEEDS      = 301:305

# Data — the Open Tree of Life universe
(isfile(TNRS_CACHE) && isfile(TREE_CACHE)) ||
    error("Run scripts/01_data/fetch_open_tree.py first to build the OTL caches.")

tref = CSV.read(joinpath(SCRAPE_DIR, "AMP_tref_parameters.csv"), DataFrame)
amp  = CSV.read(joinpath(SCRAPE_DIR, "AMP_collection.csv"), DataFrame)
filter!(r -> !ismissing(r.Family) && !ismissing(r.Order) && !ismissing(r.Class), tref)
tref[!, :binomial] = [replace(String(r.ID), "_" => " ") for r in eachrow(tref)]
unique!(tref, :ID)

mt = CSV.read(TNRS_CACHE, DataFrame)
matches = Dict(lowercase(String(r.binomial)) => Int(r.ott_id) for r in eachrow(mt))
tref[!, :ott] = [get(matches, lowercase(b), 0) for b in tref.binomial]
filter!(r -> r.ott > 0, tref)

otl = parse_newick(read(TREE_CACHE, String))
let ch = otl.children, pa = otl.parent
    for v in eachindex(pa)
        p = pa[v]
        otl.brlen[v] = (p > 0 && length(ch[p]) >= 2) ? 1.0 : 0.0
    end
end
Dfull, labels = path_distances(otl; unit_branches=false)

"""Root-to-tip depth for every tip, in the same order `path_distances` returns."""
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
H = tip_depths(otl, otl.brlen)

# C_ij = shared root-to-MRCA path = (h_i + h_j - d_ij) / 2. Float32 halves a
# 6350² matrix to 160 MB; fold blocks are promoted to Float64 before factoring.
const C = let n = size(Dfull, 1)
    M = Matrix{Float32}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        M[i, j] = Float32((H[i] + H[j] - Dfull[i, j]) / 2)
    end
    M
end
Dfull = nothing; GC.gc()

tip = Dict{Int,Int}()
for (i, lab) in enumerate(labels)
    m = match(r"ott(\d+)", lab)
    m === nothing || (tip[parse(Int, m.captures[1])] = i)
end
data = filter(r -> haskey(tip, r.ott), tref)
data[!, :Tip]   = [tip[r.ott] for r in eachrow(data)]
data[!, :genus] = [String(split(b, ' ')[1]) for b in data.binomial]
@printf("species: %d | families: %d\n", nrow(data), length(unique(data.Family)))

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

# Phylogenetic GLS / BLUP
"""Restricted profile log-likelihood of an intercept-only phylogenetic model,
together with the fitted mean. Working from the Cholesky factor keeps this
O(n^3) once rather than once per quantity needed."""
function gls_fit(Ctr::Matrix{Float64}, y::Vector{Float64})
    F = cholesky!(Symmetric(Ctr); check=false)
    issuccess(F) || return nothing
    n = length(y)
    ones_ = ones(n)
    Ci1 = F \ ones_
    Ciy = F \ y
    μ = dot(ones_, Ciy) / dot(ones_, Ci1)
    r = y .- μ
    Cir = F \ r
    σ² = dot(r, Cir) / n
    σ² > 0 || return nothing
    logdet_ = 2 * sum(log, diag(F.U))
    ℓ = -0.5 * (n * log(2π * σ²) + logdet_ + n)
    return (F=F, μ=μ, σ²=σ², ℓ=ℓ)
end

"""Pagel's lambda scales the off-diagonals, leaving the variances alone: the
part of the covariance attributable to shared history shrinks while the
species-level variance is retained."""
function scaled_block(Csub::AbstractMatrix, λ::Float64)
    A = Float64.(Csub)
    if λ != 1.0
        d = diag(A)
        A .*= λ
        @inbounds for i in axes(A, 1); A[i, i] = d[i]; end
    end
    @inbounds for i in axes(A, 1); A[i, i] += 1e-8; end   # jitter for conditioning
    return A
end

"""Conditional mean at the held-out tips. `fit` is from `gls_fit` on the
training block; C_te_tr is the cross-covariance under the same lambda."""
gls_predict(fit, C_te_tr::Matrix{Float64}, y::Vector{Float64}) =
    fit.μ .+ C_te_tr * (fit.F \ (y .- fit.μ))

"""One fold: fit at every lambda on the training rows, keep the maximiser."""
function pgls_fold(tips_tr, tips_te, y_tr, λs)
    Craw_tr = @view C[tips_tr, tips_tr]
    Craw_te = @view C[tips_te, tips_tr]
    best = nothing
    for λ in λs
        f = gls_fit(scaled_block(Craw_tr, λ), y_tr)
        f === nothing && continue
        (best === nothing || f.ℓ > best.f.ℓ) && (best = (f=f, λ=λ))
    end
    best === nothing && return fill(NaN, length(tips_te)), NaN
    Cte = Float64.(Craw_te)
    best.λ == 1.0 || (Cte .*= best.λ)      # off-diagonal by construction: i != j
    return gls_predict(best.f, Cte, y_tr), best.λ
end

# Evaluation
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

function evaluate(label, rows, y, scheme, seed)
    sub = data[rows, :]
    n = length(y); n < 200 && return nothing
    tips = sub.Tip; fams = String.(sub.Family)
    folds = scheme == "RandomCV" ? random_folds(n, N_FOLDS, MersenneTwister(seed)) :
                                   family_folds_random(fams, N_FOLDS, MersenneTwister(seed))
    pred = Float64[]; actual = Float64[]; λs_used = Float64[]
    for (tr, te) in folds
        (isempty(te) || length(tr) < 50) && continue
        ŷ, λ = pgls_fold(tips[tr], tips[te], y[tr], LAMBDAS)
        append!(pred, ŷ); push!(λs_used, λ)
        append!(actual, y[te])
    end
    isempty(actual) && return nothing
    return (target=label, arm="PGLS-lambda", scheme=scheme, seed=seed, n=n,
            r2=r2(pred, actual), lambda=median(filter(isfinite, λs_used)))
end

# Run
DONE = done_set(OUT_CSV)
isempty(DONE) || println("resuming: $(length(DONE)) combinations already done")
for (label, kind) in TARGETS
    rows, y = target_rows(label, kind)
    isempty(rows) && continue
    for scheme in ("RandomCV", "FamilyCV"), sd in SEEDS
        (label, scheme, sd) in DONE && continue
        t = @elapsed res = evaluate(label, rows, y, scheme, sd)
        res === nothing && continue
        append_row!(OUT_CSV, res)
        @printf("  %-5s %-9s %d n=%4d  PGLS-lambda R2 %.3f (lambda %.2f)  [%.0fs]\n",
                label, scheme, sd, res.n, res.r2, res.lambda, t)
        flush(stdout)
    end
end
println(OUT_CSV, ": ", nrow(CSV.read(OUT_CSV, DataFrame)), " rows")
