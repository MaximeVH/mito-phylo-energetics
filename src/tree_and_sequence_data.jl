# Shared code for the scripts that use the mitogenome tree or Evo 2 embeddings
#
# Newick parsing and distances, species set, phylogenetic eigenvectors, PCA of
# the embeddings, k-mer features, classification helpers, incremental output.

using DataFrames, CSV, Statistics, LinearAlgebra, Random, Printf
using LightGBM, MLJBase, CategoricalArrays

include(joinpath(@__DIR__, "..", "config.jl"))
const TREE_PATH  = RAX_TREE

const N_FOLDS  = 6
const PHYLO_K  = 60      # phylogenetic eigenvectors
const EMB_K    = 120     # embedding principal components
const KNN_K    = 5       # PhyloNN5

# Newick → cladistic (topology-only) distances
# Raw ML branch lengths let rate heterogeneity dominate and
# degrade every phylogenetic model, so branch lengths are set to 1 throughout.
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
    i, n = 1, lastindex(s)
    root = newnode!(0); cur = root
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

function path_distances(t::Tree; unit_branches=true)
    bl = unit_branches ? fill(1.0, length(t.brlen)) : t.brlen
    nn = length(t.parent)
    depth = zeros(nn); visit, tips = Int[], Int[]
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
    return D, [t.label[v] for v in tips]
end

# Data
"""Classification table restricted to species that have a tip in the tree and an
Evo2 embedding, with the tree-tip and embedding-row indices attached."""
function load_universe(; class::Union{Nothing,String}=nothing)
    D, tips = path_distances(parse_newick(read(TREE_PATH, String)))
    tipindex = Dict(tips[i] => i for i in eachindex(tips))

    emb_acc = CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession
    embindex = Dict(String(emb_acc[i]) => i for i in eachindex(emb_acc))

    cls = CSV.read(joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), DataFrame)
    class === nothing || filter!(r -> r.Class == class, cls)
    filter!(r -> !ismissing(r.Family) && !ismissing(r.Order) && !ismissing(r.ID) &&
                 haskey(tipindex, String(r.accession)) && haskey(embindex, String(r.accession)), cls)
    sort!(cls, :accession)
    cls[!, :Tip] = [tipindex[String(a)] for a in cls.accession]
    cls[!, :EmbRow] = [embindex[String(a)] for a in cls.accession]
    return cls, D
end

"""Full Evo2 embedding matrix (rows aligned with the CSV order)."""
function load_embeddings()
    df = CSV.read(EMB_PATH, DataFrame)
    return Matrix{Float64}(DataFrames.select(df, Not(:accession)))
end

const LHI_TARGETS = ["ab", "am", "Lb", "Li", "Lim", "Lp", "Ri", "tg", "tp", "tx",
                     "Wwb", "Wwi", "Wwim", "Wwp"]
# [E_G] is not a target: AmP sets it from the taxonomy-assigned specific
# density d_V, so it carries no species-level information to predict.
const TREF_TARGETS = ["E_Hb", "E_Hj", "E_Hp", "E_Hx", "h_a", "p_Am", "p_M"]

# Incremental output: rows are appended as soon as they are computed, so an
# interrupted run keeps everything finished so far and resumes from there.
"""Append one result row to `path`, writing the header only on first use."""
function append_row!(path, row)
    exists = isfile(path)
    CSV.write(path, DataFrame([row]); append=exists, writeheader=!exists)
end

"""Every (target, scheme, seed) already in `path`, so a resumed run skips it."""
function done_set(path)
    acc = Set{Tuple{String,String,Int}}()
    isfile(path) || return acc
    for r in eachrow(CSV.read(path, DataFrame))
        push!(acc, (String(r.target), String(r.scheme), Int(r.seed)))
    end
    return acc
end

# Folds
random_folds(n, k, rng) = (p = randperm(rng, n);
                           [(setdiff(1:n, p[i:k:n]), p[i:k:n]) for i in 1:k])

# Feature blocks — both fit on the training rows only and projected out-of-sample
"""Phylogenetic eigenvectors: PCoA of the cladistic distances (training rows),
held-out rows projected in with Gower's formula."""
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
    Ftr = U .* sqrt.(λ)'
    B = -0.5 .* ((D[rows_test, rows_train] .^ 2) .- r')
    return Ftr, (B * U) ./ sqrt.(λ)'
end

"""Top-k principal components of the Evo2 embeddings, fit on the training rows.
Randomized SVD — a full 4096-column SVD per fold would dominate the runtime."""
function embedding_features(X, rows_train, rows_test, k, rng; oversample=15, power=2)
    Xtr = @view X[rows_train, :]
    μ = mean(Xtr, dims=1)
    A = Xtr .- μ
    ℓ = min(k + oversample, size(A, 1) - 1, size(A, 2))
    Y = A * randn(rng, size(A, 2), ℓ)
    for _ in 1:power
        Y = A * (A' * Matrix(qr(Y).Q))
    end
    Q = Matrix(qr(Y).Q)
    Bm = Q' * A                       # ℓ × p
    F = svd(Bm)
    kk = min(k, size(F.V, 2))
    V = F.V[:, 1:kk]
    return A * V, (X[rows_test, :] .- μ) * V
end

# Model + evaluation
r2(ŷ, y) = (sst = sum((y .- mean(y)) .^ 2); sst > 0 ? 1 - sum((y .- ŷ) .^ 2) / sst : NaN)

# k-mer features
"""Frequency of every k-mer (k=4 → 256 features), normalised by sequence length.
Non-ACGT characters break the current window, as in the existing k-mer scripts."""
function kmer_features(seqs::AbstractVector, k::Int=4)
    # 1-based lookup table: entry i+1 holds the code for byte value i.
    code = fill(-1, 256)
    for (ch, v) in (('A', 0), ('C', 1), ('G', 2), ('T', 3),
                    ('a', 0), ('c', 1), ('g', 2), ('t', 3))
        code[Int(ch)+1] = v
    end
    nfeat = 4^k
    X = zeros(Float64, length(seqs), nfeat)
    for (r, s) in enumerate(seqs)
        str = String(s)
        idx = 0; run = 0; tot = 0
        mask = nfeat - 1
        for ch in codeunits(str)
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

# Classification helpers
"""LightGBM classifier with the package defaults, which is what the classification tables used."""
function lgbm_classify(Xtr::AbstractMatrix, ytr::Vector{String}, Xte::AbstractMatrix)
    size(Xtr, 2) == 0 && return fill(mode_label(ytr), size(Xte, 1))
    m = LightGBM.MLJInterface.LGBMClassifier(num_threads=1)
    mach = machine(m, DataFrame(Xtr, :auto), categorical(ytr))
    MLJBase.fit!(mach, verbosity=0)
    return String.(MLJBase.predict_mode(mach, DataFrame(Xte, :auto)))
end

mode_label(v) = (c = Dict{String,Int}();
                 for x in v; c[x] = get(c, x, 0) + 1; end; argmax(c))

accuracy(y, p) = mean(y .== p)

"""Cohen's κ — reported alongside accuracy because the classes are
heavily imbalanced and accuracy alone flatters a majority-class predictor."""
function cohens_kappa(y::Vector{String}, p::Vector{String})
    labs = unique(vcat(y, p)); n = length(y)
    po = accuracy(y, p)
    pe = sum((count(==(l), y) / n) * (count(==(l), p) / n) for l in labs)
    return pe ≈ 1 ? NaN : (po - pe) / (1 - pe)
end

"""Random oversampling of minority classes within a training fold, as the classification protocol's
models were trained with. Returns indices into `rows`; never touches test rows.
`ratio` is the minimum size of a class relative to the largest one."""
function oversample_indices(labels::Vector{String}, rows::Vector{Int}, rng; ratio=0.4)
    byclass = Dict{String,Vector{Int}}()
    for i in rows; push!(get!(byclass, labels[i], Int[]), i); end
    target = round(Int, ratio * maximum(length(v) for v in values(byclass)))
    out = Int[]
    for (_, v) in byclass
        append!(out, v)
        length(v) < target && append!(out, rand(rng, v, target - length(v)))
    end
    return out
end

"""Weighted majority vote among the k nearest tips — the classification analogue
of PhyloNN5, and like it involves no training at all."""
function phylo_knn_classify(D, rows, labels, tr, te, k)
    out = Vector{String}(undef, length(te))
    for (ii, i) in enumerate(te)
        d = [D[rows[i], rows[j]] for j in tr]
        idx = partialsortperm(d, 1:min(k, length(tr)))
        w = Dict{String,Float64}()
        for t in idx
            l = labels[tr[t]]
            w[l] = get(w, l, 0.0) + 1 / (d[t] + 1e-9)
        end
        out[ii] = argmax(w)
    end
    return out
end

println("tree_and_sequence_data.jl loaded.")
