# Shared code for the phylogenetic analyses
#
# Species set, OTL tree and cladistic covariance, k-mer and PC features,
# PGLS-lambda, TaxonMean, random and family-blocked folds, signed-rank test,
# incremental output. Family-blocked folds use a shuffled greedy pack, so
# different seeds give different partitions.
# Run with OPENBLAS_NUM_THREADS=2 (see regression_tuned_gbms.jl).

using DataFrames, CSV, Statistics, LinearAlgebra, Random, Printf
using LightGBM, MLJBase, CategoricalArrays

# Paths come from config.jl at the repository root. Nothing here is absolute,
# so the only file to edit when moving machines is that one.
include(joinpath(@__DIR__, "..", "config.jl"))

const N_FOLDS  = 6
const LAMBDAS  = [0.0, 0.25, 0.5, 0.7, 0.85, 0.95, 1.0]
const EMB_K    = 120
const LHI_TARGETS  = ["ab", "am", "Lb", "Li", "Lim", "Lp", "Ri", "tg", "tp", "tx",
                      "Wwb", "Wwi", "Wwim", "Wwp"]
# [E_G] is not a target: AmP sets it from the class-assigned specific density d_V
const TREF_TARGETS = ["E_Hb", "E_Hj", "E_Hp", "E_Hx", "h_a", "p_Am", "p_M"]

# Newick
struct Tree
    parent::Vector{Int}; children::Vector{Vector{Int}}
    brlen::Vector{Float64}; label::Vector{String}; root::Int
end

function parse_newick(str::AbstractString)
    s = replace(strip(str), r"\[[^\]]*\]" => "")
    endswith(s, ";") && (s = s[1:end-1])
    parent, children, brlen, label = Int[], Vector{Int}[], Float64[], String[]
    newnode!(p) = (push!(parent, p); push!(children, Int[]); push!(brlen, 0.0);
                   push!(label, ""); length(parent))
    i, n = 1, lastindex(s); root = newnode!(0); cur = root
    while i <= n
        c = s[i]
        if c == '('
            ch = newnode!(cur); push!(children[cur], ch); cur = ch; i += 1
        elseif c == ','
            sb = newnode!(parent[cur]); push!(children[parent[cur]], sb); cur = sb; i += 1
        elseif c == ')'
            cur = parent[cur]; i += 1
        elseif c == ':'
            j = i + 1
            while j <= n && (isdigit(s[j]) || s[j] in ('.', '-', '+', 'e', 'E')); j += 1; end
            brlen[cur] = parse(Float64, s[i+1:j-1]); i = j
        elseif c in (' ', '\n', '\r', '\t')
            i += 1
        else
            j = i
            while j <= n && !(s[j] in ('(', ')', ',', ':', ';')); j += 1; end
            label[cur] = strip(s[i:j-1], ['\'', '"', ' ']); i = j
        end
    end
    return Tree(parent, children, brlen, label, root)
end

"""Unit weight on an edge whose parent branches, zero on unifurcation chains."""
function cladistic!(t::Tree)
    for v in eachindex(t.parent)
        p = t.parent[v]
        t.brlen[v] = (p > 0 && length(t.children[p]) >= 2) ? 1.0 : 0.0
    end
    return t
end

function path_distances(t::Tree, bl)
    nn = length(t.parent); depth = zeros(nn); visit, tips = Int[], Int[]
    stack = [t.root]
    while !isempty(stack)
        v = pop!(stack); push!(visit, v)
        isempty(t.children[v]) && push!(tips, v)
        for c in Iterators.reverse(t.children[v])
            depth[c] = depth[v] + bl[c]; push!(stack, c)
        end
    end
    lo = zeros(Int, nn); hi = zeros(Int, nn); ti = zeros(Int, nn)
    for (k, v) in enumerate(tips); ti[v] = k; end
    for v in Iterators.reverse(visit)
        if isempty(t.children[v])
            lo[v] = hi[v] = ti[v]
        else
            lo[v] = minimum(lo[c] for c in t.children[v])
            hi[v] = maximum(hi[c] for c in t.children[v])
        end
    end
    td = [depth[v] for v in tips]
    D = zeros(length(tips), length(tips))
    for v in visit
        length(t.children[v]) < 2 && continue
        ch = t.children[v]; d2 = 2 * depth[v]
        for a in 1:length(ch)-1, b in a+1:length(ch)
            for i in lo[ch[a]]:hi[ch[a]], j in lo[ch[b]]:hi[ch[b]]
                d = td[i] + td[j] - d2; D[i, j] = d; D[j, i] = d
            end
        end
    end
    return D, [t.label[v] for v in tips], td
end

# Universe: AmP species placed on the OTL tree
"""AmP species with taxonomy and an OTL tip, plus the cladistic distance matrix
and the implied phylogenetic covariance, both restricted to those species.

`extra_filter` narrows the species set before the (expensive) matrix build --
pass a predicate on the AmP row, e.g. requiring a mitogenome."""
function load_universe(; extra_filter=nothing)
    isfile(TNRS_CACHE) && isfile(OTL_TREE) ||
        error("Missing OTL caches. Run scripts/01_data/fetch_open_tree.py first.")
    tref = CSV.read(joinpath(SCRAPE_DIR, "AMP_tref_parameters.csv"), DataFrame)
    filter!(r -> !ismissing(r.Family) && !ismissing(r.Order) && !ismissing(r.Class) &&
                 !ismissing(r.Phylum), tref)
    tref[!, :binomial] = [replace(String(r.ID), "_" => " ") for r in eachrow(tref)]
    unique!(tref, :ID)
    extra_filter === nothing || filter!(extra_filter, tref)

    mt = CSV.read(TNRS_CACHE, DataFrame)
    matches = Dict(lowercase(String(r.binomial)) => Int(r.ott_id) for r in eachrow(mt))
    tref[!, :ott] = [get(matches, lowercase(b), 0) for b in tref.binomial]
    filter!(r -> r.ott > 0, tref)

    otl = cladistic!(parse_newick(read(OTL_TREE, String)))
    D, labels, depths = path_distances(otl, otl.brlen)
    idx = Dict{Int,Int}()
    for (i, lab) in enumerate(labels)
        m = match(r"ott(\d+)", lab)
        m === nothing || (idx[parse(Int, m.captures[1])] = i)
    end
    filter!(r -> haskey(idx, r.ott), tref)
    tref[!, :Tip]   = [idx[r.ott] for r in eachrow(tref)]
    tref[!, :genus] = [String(split(b, ' ')[1]) for b in tref.binomial]

    n = nrow(tref); t = tref.Tip
    DD = [D[t[i], t[j]] for i in 1:n, j in 1:n]
    C  = [(depths[t[i]] + depths[t[j]] - D[t[i], t[j]]) / 2 for i in 1:n, j in 1:n]
    C ./= mean(diag(C))
    @printf("universe: %d species | %d families\n", n, length(unique(tref.Family)))
    return tref, DD, C
end

"""Observed life-history values and reference-temperature parameters, keyed by
AmP ID. Both are returned as a function of (target, kind) giving rows and
log-values, so the Task scripts share one target definition."""
function target_loader(data)
    amp = CSV.read(joinpath(SCRAPE_DIR, "AMP_collection.csv"), DataFrame)
    obs = Dict{Tuple{String,String},Float64}()
    for r in eachrow(amp)
        (ismissing(r.Data) || ismissing(r.Observed)) && continue
        v = r.Observed isa Number ? Float64(r.Observed) : NaN
        (isfinite(v) && v > 0) && (obs[(String(r.ID), String(r.Data))] = v)
    end
    return function (label, kind)
        rows, y = Int[], Float64[]
        for (i, r) in enumerate(eachrow(data))
            v = kind === :lhi ? get(obs, (String(r.ID), label), NaN) :
                                (ismissing(r[Symbol(label)]) ? NaN : Float64(r[Symbol(label)]))
            (isfinite(v) && v > 0) || continue
            push!(rows, i); push!(y, log(v))
        end
        return rows, y
    end
end

all_targets() = vcat([(t, :lhi) for t in LHI_TARGETS], [(t, :tref) for t in TREF_TARGETS])

# Features
"""Length-normalised frequency of every k-mer. Non-ACGT characters break the
current window."""
function kmer_features(seqs::AbstractVector, k::Int=4)
    code = fill(-1, 256)
    for (ch, v) in (('A', 0), ('C', 1), ('G', 2), ('T', 3),
                    ('a', 0), ('c', 1), ('g', 2), ('t', 3))
        code[Int(ch)+1] = v
    end
    nfeat = 4^k; mask = nfeat - 1
    X = zeros(Float64, length(seqs), nfeat)
    for (r, s) in enumerate(seqs)
        idx = 0; run = 0; tot = 0
        for ch in codeunits(String(s))
            c = code[Int(ch)+1]
            if c < 0
                run = 0; idx = 0; continue
            end
            idx = ((idx << 2) | c) & mask
            run += 1
            if run >= k
                X[r, idx+1] += 1; tot += 1
            end
        end
        tot > 0 && (X[r, :] ./= tot)
    end
    return X
end

"""Top-k principal components fitted on the training rows only."""
function pc_features(X, tr, te, k)
    μ = mean(X[tr, :], dims=1)
    A = X[tr, :] .- μ
    F = svd(A)
    kk = min(k, length(F.S), size(A, 1) - 1)
    V = F.V[:, 1:kk]
    return A * V, (X[te, :] .- μ) * V
end

# Phylogenetic estimators
function gls_fit(Ctr, y)
    F = cholesky!(Symmetric(Ctr); check=false)
    issuccess(F) || return nothing
    n = length(y); one_ = ones(n)
    μ = dot(one_, F \ y) / dot(one_, F \ one_)
    r = y .- μ; σ² = dot(r, F \ r) / n
    σ² > 0 || return nothing
    return (F=F, μ=μ, ℓ=-0.5 * (n * log(2π * σ²) + 2 * sum(log, diag(F.U)) + n))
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

"""Intercept-only phylogenetic GLS with Pagel's lambda by ML on the training
rows; prediction is the conditional mean at the held-out tips."""
function pgls_predict(C, rows, tr, te, y)
    Ctr = C[rows[tr], rows[tr]]
    best = nothing
    for λ in LAMBDAS
        f = gls_fit(scale_lambda(Ctr, λ), y[tr])
        f === nothing && continue
        (best === nothing || f.ℓ > best.f.ℓ) && (best = (f=f, λ=λ))
    end
    best === nothing && return fill(NaN, length(te)), NaN
    Cte = C[rows[te], rows[tr]]
    best.λ == 1.0 || (Cte = Cte .* best.λ)
    return best.f.μ .+ Cte * (best.f.F \ (y[tr] .- best.f.μ)), best.λ
end

"""Mean of the smallest containing taxon with training support."""
function taxon_mean_predict(sub, y, tr, te)
    grand = mean(y[tr])
    ranks = (:genus, :Family, :Order, :Class, :Phylum)
    means = Dict{Symbol,Dict{String,Float64}}()
    for rk in ranks
        d = Dict{String,Vector{Float64}}()
        for t in tr; push!(get!(d, String(sub[t, rk]), Float64[]), y[t]); end
        means[rk] = Dict(k => mean(v) for (k, v) in d)
    end
    return [begin
        v = grand
        for rk in ranks
            m = get(means[rk], String(sub[i, rk]), nothing)
            m === nothing || (v = m; break)
        end
        v
    end for i in te]
end

# Folds
random_folds(n, k, rng) = (p = randperm(rng, n);
                           [(setdiff(1:n, p[i:k:n]), p[i:k:n]) for i in 1:k])

"""Whole families held out together. Families are shuffled before the greedy
size-balanced pack, so different seeds give different partitions."""
function family_folds(families::Vector{String}, k, rng)
    fams = shuffle(rng, unique(families))
    sizes = Dict(f => count(==(f), families) for f in fams)
    assign = Dict{String,Int}(); load = zeros(Int, k)
    for f in fams
        b = argmin(load); assign[f] = b; load[b] += sizes[f]
    end
    bucket = [findall(i -> assign[families[i]] == b, 1:length(families)) for b in 1:k]
    return [(setdiff(1:length(families), bucket[b]), bucket[b]) for b in 1:k]
end

# Reporting
r2(ŷ, y) = (sst = sum((y .- mean(y)) .^ 2); sst > 0 ? 1 - sum((y .- ŷ) .^ 2) / sst : NaN)

"""Exact two-sided Wilcoxon signed-rank p-value."""
function signed_rank(d::Vector{Float64})
    d = filter(!iszero, filter(isfinite, d)); n = length(d)
    n < 3 && return NaN
    a = abs.(d); ord = sortperm(a); ranks = zeros(n); i = 1; tied = false
    while i <= n
        j = i
        while j < n && a[ord[j+1]] == a[ord[i]]; j += 1; end
        j > i && (tied = true)
        for t in i:j; ranks[ord[t]] = (i + j) / 2; end
        i = j + 1
    end
    W = sum((ranks[k] for k in 1:n if d[k] > 0); init=0.0)
    tied && return NaN
    tot = n * (n + 1) ÷ 2
    c = zeros(Float64, tot + 1); c[1] = 1.0
    for r in 1:n, s in tot:-1:r; c[s+1] += c[s-r+1]; end
    wi = round(Int, W)
    return min(1.0, 2 * min(sum(c[1:wi+1]), sum(c[wi+1:end])) / 2.0^n)
end

function append_row!(path, row)
    mkpath(dirname(path))
    exists = isfile(path)
    CSV.write(path, DataFrame([row]); append=exists, writeheader=!exists)
end

"""Every (target, scheme, seed) already in `path`, so an interrupted run resumes
instead of repeating itself (rows are appended as soon as they are computed)."""
function done_set(path)
    acc = Set{Tuple{String,String,Int}}()
    isfile(path) || return acc
    for r in eachrow(CSV.read(path, DataFrame))
        push!(acc, (String(r.target), String(r.scheme), Int(r.seed)))
    end
    return acc
end

println("phylogenetic_cv.jl loaded.")
