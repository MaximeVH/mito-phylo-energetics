# Fig S1b: confusion matrix of PGLS-lambda for the chordate model types
#
# Random six-fold partition, seed 123. Predictions are cached in
# results/model_type_confusion_predictions_chordata_stratified.csv;
# CONFUSION_RECOMPUTE=1 recomputes them.
# Output: figures/Fig_confusion_chordata_pgls_stratified_makie.{png,pdf}

include(joinpath(@__DIR__, "..", "..", "src", "tree_and_sequence_data.jl"))

const TNRS_CACHE = joinpath(TREE_DIR, "amp_otl_name_matches.csv")
const OTL_TREE   = joinpath(TREE_DIR, "amp_otl_induced_subtree.tre")
const LAMBDAS    = [0.0, 0.25, 0.5, 0.7, 0.85, 0.95, 1.0]
const SEED       = 123
const RECOMPUTE  = get(ENV, "CONFUSION_RECOMPUTE", "0") == "1"

const STAG    = "stratified"                       # filename tag
const WORDING = "species-stratified six-fold"      # title wording
const PROBLEM = (name="Chordata5", tag="chordata", order=["abj", "std", "stx", "stf", "ssj"])

# Class colours, following the typified-model overview figure: s-models
# lavender, a-models pink, h-models green. Within a category the classes are
# given distinct lightnesses of the same hue, so that a pie with four s-models
# in it does not show four identical wedges while still reading as one family.
using Colors

category_of(m) = startswith(m, "s") ? "s" : startswith(m, "a") ? "a" : "h"

const CATEGORY_BASE = Dict(
    "s" => Colors.RGB(0.765, 0.757, 0.941),   # lavender, the s-models
    "a" => Colors.RGB(0.969, 0.808, 0.808),   # pink, the a-models
    "h" => Colors.RGB(0.659, 0.863, 0.659))   # green, the h-models

"""`k` lightnesses of one hue, light to dark, for the members of one category."""
function shades_of(base, k)
    hsl = convert(Colors.HSL, base)
    k == 1 && return [Colors.RGB(base)]
    ls = range(min(0.88, hsl.l + 0.10), max(0.40, hsl.l - 0.30); length=k)
    return [Colors.RGB(Colors.HSL(hsl.h, hsl.s, l)) for l in ls]
end

"""One colour per class, assigned so that each category keeps its hue from the
typified-model figure and its members are separated by lightness."""
function class_palette(classes)
    out = Vector{Colors.RGB{Float64}}(undef, length(classes))
    for cat in ("s", "a", "h")
        idx = [i for i in eachindex(classes) if category_of(classes[i]) == cat]
        isempty(idx) && continue
        for (j, i) in enumerate(idx)
            out[i] = shades_of(CATEGORY_BASE[cat], length(idx))[j]
        end
    end
    return out
end

predpath(ptag, stag) = joinpath(RESULTS_DIR,
    "model_type_confusion_predictions_$(ptag)_$(stag).csv")

# Universe: the species set of model_type_classification.jl, built once
const UNIVERSE = Ref{Any}(nothing)

function build_universe()
    UNIVERSE[] === nothing || return UNIVERSE[]
    mito = CSV.read(joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), DataFrame)
    tref = CSV.read(joinpath(SCRAPE_DIR, "AMP_tref_parameters.csv"), DataFrame)
    filter!(r -> !ismissing(r.Family) && !ismissing(r.Order) && !ismissing(r.Class) &&
                 !ismissing(r.Phylum), tref)
    tref[!, :binomial] = [replace(String(r.ID), "_" => " ") for r in eachrow(tref)]
    unique!(tref, :ID)

    emb_acc = CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession
    embindex = Dict(String(emb_acc[i]) => i for i in eachindex(emb_acc))
    seqmap = Dict{String,String}(); modmap = Dict{String,String}()
    for r in eachrow(mito)
        (ismissing(r.ID) || ismissing(r.sequence) || ismissing(r.Mod)) && continue
        haskey(embindex, String(r.accession)) || continue
        seqmap[String(r.ID)] = String(r.sequence)
        modmap[String(r.ID)] = String(r.Mod)
    end
    filter!(r -> haskey(seqmap, String(r.ID)), tref)

    mt = CSV.read(TNRS_CACHE, DataFrame)
    matches = Dict(lowercase(String(r.binomial)) => Int(r.ott_id) for r in eachrow(mt))
    tref[!, :ott] = [get(matches, lowercase(b), 0) for b in tref.binomial]
    filter!(r -> r.ott > 0, tref)

    # tree handling, copied from model_type_classification.jl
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
    data[!, :Tip] = [ott_index[r.ott] for r in eachrow(data)]
    n = nrow(data)
    C = let t = data.Tip
        M = [Float64((H_otl[t[i]] + H_otl[t[j]] - D_otl[t[i], t[j]]) / 2) for i in 1:n, j in 1:n]
        M ./ mean(diag(M))
    end
    D_otl = nothing; GC.gc()

    mods = [modmap[String(r.ID)] for r in eachrow(data)]
    @printf("universe: %d species | %d families | %d typified models\n",
            n, length(unique(String.(data.Family))), length(unique(mods)))
    UNIVERSE[] = (data=data, C=C, mods=mods)
    return UNIVERSE[]
end

# Estimator and folds, as in model_type_classification.jl
scale_lambda(Csub, λ) = begin
    A = copy(Csub)
    if λ != 1.0
        d = diag(A); A .*= λ
        @inbounds for i in axes(A, 1); A[i, i] = d[i]; end
    end
    @inbounds for i in axes(A, 1); A[i, i] += 1e-8; end
    A
end
scale_lambda_cross(Cte, λ) = Cte .* λ

function pgls_classify(C, rows, labs, tr, te)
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

function predictions_for(problem, stag)
    p = predpath(problem.tag, stag)
    if !RECOMPUTE && isfile(p)
        println("reusing cached predictions: ", basename(p))
        return CSV.read(p, DataFrame)
    end
    U = build_universe()
    rows = [i for i in eachindex(U.mods) if String(U.data.Phylum[i]) == "Chordata"]
    labs = U.mods[rows]
    folds = random_folds(length(rows), N_FOLDS, MersenneTwister(SEED))
    ids = String[]; actual = String[]; pred = String[]
    for (fi, (tr, te)) in enumerate(folds)
        (isempty(te) || length(tr) < 50) && continue
        append!(pred, pgls_classify(U.C, rows, labs, tr, te))
        append!(ids, String.(U.data.ID[rows[te]]))
        append!(actual, labs[te])
        @printf("  %-11s fold %d: %d held out\n", problem.name, fi, length(te))
    end
    df = DataFrame(ID=ids, actual=actual, predicted=pred)
    CSV.write(p, df)
    @printf("predictions written: %s (%d species)\n", basename(p), nrow(df))
    return df
end

"""Row-normalised confusion matrix: entry (i,j) is the share of true class i
predicted as class j."""
function row_normalised(actual, pred, classes)
    n = length(classes)
    cm = zeros(Float64, n, n)
    for i in 1:n
        tc = sum(actual .== classes[i])
        for j in 1:n
            cm[i, j] = tc == 0 ? 0.0 :
                sum((actual .== classes[i]) .& (pred .== classes[j])) / tc
        end
    end
    return cm
end

# Rendering
import CairoMakie as Mke
Mke.activate!(type="png")

function render_makie(CMm, classes, counts, ptag, stag, wording)
    n = length(classes); total = sum(counts)
    fig = Mke.Figure(size=(1100, 460), fontsize=13)

    ax = Mke.Axis(fig[1, 1], title="Confusion matrix (row-normalised), $wording",
                  xlabel="Predicted", ylabel="True",
                  xticks=(1:n, classes), yticks=(1:n, classes),
                  aspect=Mke.DataAspect())
    hm = Mke.heatmap!(ax, 1:n, 1:n, permutedims(CMm), colormap=:Blues, colorrange=(0, 1))
    for i in 1:n, j in 1:n
        v = CMm[i, j]
        Mke.text!(ax, j, i; text=string(round(v, digits=3)),
                  align=(:center, :center), fontsize=11,
                  color = v > 0.6 ? :white : :black)
    end
    Mke.Colorbar(fig[1, 2], hm, width=12)

    ax2 = Mke.Axis(fig[1, 3], aspect=Mke.DataAspect(), title="Typified model counts")
    Mke.hidedecorations!(ax2); Mke.hidespines!(ax2)
    palette = class_palette(classes)
    θ = 0.0
    for i in 1:n
        Δ = 2π * counts[i] / total
        # Concretely typed: a Vector{Any} here sends Makie's argument
        # conversion into a deep recursion rather than a clear error.
        pts = Mke.Point2f[Mke.Point2f(0, 0)]
        for a in range(θ, θ + Δ; length=64)
            push!(pts, Mke.Point2f(cos(a), sin(a)))
        end
        Mke.poly!(ax2, pts, color=palette[i], strokecolor=:white, strokewidth=1.5)
        θ += Δ
    end
    Mke.limits!(ax2, -1.15, 1.15, -1.15, 1.15)

    # Counts go in a legend rather than as radial labels: the rarest classes
    # are a degree or so wide, and text against them would collide.
    Mke.Legend(fig[1, 4],
               [Mke.PolyElement(color=palette[i]) for i in 1:n],
               ["$(classes[i])  ($(counts[i]))" for i in 1:n],
               framevisible=false, labelsize=12, patchsize=(14, 14))

    Mke.save(joinpath(FIGURE_DIR, "Fig_confusion_$(ptag)_pgls_$(stag)_makie.png"),
             fig, px_per_unit=3)
    Mke.save(joinpath(FIGURE_DIR, "Fig_confusion_$(ptag)_pgls_$(stag)_makie.pdf"), fig)
end

# Run
println("\n", "="^70, "\n", PROBLEM.name, " — ", WORDING, "\n", "="^70)
df = predictions_for(PROBLEM, STAG)
actual = String.(df.actual); pred = String.(df.predicted)
@printf("pooled accuracy %.4f | Cohen's kappa %.4f | n = %d\n",
        accuracy(actual, pred), cohens_kappa(actual, pred), length(actual))

present = unique(vcat(actual, pred))
classes = vcat([c for c in PROBLEM.order if c in present],
               sort([c for c in present if !(c in PROBLEM.order)]))
CMm = row_normalised(actual, pred, classes)
counts = [sum(actual .== c) for c in classes]
println("class counts: ",
        join(["$(classes[i])=$(counts[i])" for i in eachindex(classes)], "  "))

render_makie(CMm, classes, counts, PROBLEM.tag, STAG, WORDING)
println("written: ", joinpath(FIGURE_DIR, "Fig_confusion_$(PROBLEM.tag)_pgls_$(STAG)_makie.{png,pdf}"))
