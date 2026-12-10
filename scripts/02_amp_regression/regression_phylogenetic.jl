# Phylogenetic predictors on the main AmP species set
#
# TaxonMean, PhyloNN1, PhyloNN5 and PGLS-lambda on the OTL tree, and
# PGLS-lambda on the mitogenome tree. Seeds 301-305, random and family-blocked.
# Output: results/regression_phylogenetic.csv. Resumes per (target, scheme, seed).
# Run with OPENBLAS_NUM_THREADS=2.

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

const OUT_CSV   = joinpath(OUT_DIR, "regression_phylogenetic.csv")
const COI_FILE  = joinpath(DATA_DIR, "Bold_AMP_COI_Final2025.csv")
const MITO_FILE = joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv")
const RAX_FILE  = RAX_TREE
const SEEDS     = collect(301:305)
const KNN_K     = 5
const ARMS = ["Mit tree PGLS-lambda", "TaxonMean", "PhyloNN1", "PhyloNN5", "PGLS-lambda"]

# Species set (identical filter in regression_tuned_gbms.jl)
"""Species (with '_' replaced by ' ') that have at least one sequence."""
function species_with_sequence(path, namecol, seqcol)
    df = CSV.read(path, DataFrame)
    Set(replace(String(r[namecol]), "_" => " ") for r in eachrow(df)
        if !(ismissing(r[namecol]) || ismissing(r[seqcol])))
end

println("Reading sequence sets …")
coi_species = species_with_sequence(COI_FILE, :identification, :nuc)
mito = CSV.read(MITO_FILE, DataFrame)
emb_acc = Set(String.(CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession))
accmap = Dict{String,String}()
for r in eachrow(mito)
    (ismissing(r.ID) || ismissing(r.sequence)) && continue
    acc = String(r.accession)
    acc in emb_acc || continue
    accmap[String(r.ID)] = acc
end

rax = parse_newick(read(RAX_FILE, String))
D_rax, lab_rax, H_rax = path_distances(rax, fill(1.0, length(rax.brlen)))
rax_index = Dict(lab_rax[i] => i for i in eachindex(lab_rax))

data, DD, C = load_universe(extra_filter = r ->
    haskey(accmap, String(r.ID)) &&
    replace(String(r.ID), "_" => " ") in coi_species &&
    haskey(rax_index, get(accmap, String(r.ID), "")))
const N = nrow(data)
const FAMS = String.(data.Family)

const C_RAX = let t = [rax_index[accmap[String(r.ID)]] for r in eachrow(data)]
    M = [(H_rax[t[i]] + H_rax[t[j]] - D_rax[t[i], t[j]]) / 2 for i in 1:N, j in 1:N]
    M ./ mean(diag(M))
end
D_rax = nothing; GC.gc()
@printf("species set: %d species | %d families\n", N, length(unique(FAMS)))

target_rows = target_loader(data)
TARGETS = all_targets()

# Estimators
"""Inverse-distance weighted mean of the k nearest training tips."""
function phylo_knn_predict(D, rows, y, tr, te, k)
    out = Vector{Float64}(undef, length(te))
    for (ii, i) in enumerate(te)
        d = [D[rows[i], rows[j]] for j in tr]
        idx = partialsortperm(d, 1:min(k, length(tr)))
        num = 0.0; den = 0.0
        for t in idx
            w = 1 / (d[t] + 1e-9); num += w * y[tr[t]]; den += w
        end
        out[ii] = num / den
    end
    return out
end

function evaluate(label, rows, y, scheme, seed)
    n = length(y); n < 100 && return NamedTuple[]
    sub = data[rows, :]; fams = FAMS[rows]
    folds = scheme == "RandomCV" ? random_folds(n, N_FOLDS, MersenneTwister(seed)) :
                                   family_folds(fams, N_FOLDS, MersenneTwister(seed))
    pooled = Dict(a => Float64[] for a in ARMS); actual = Float64[]
    for (tr, te) in folds
        (isempty(te) || length(tr) < 30) && continue
        p = Dict{String,Vector{Float64}}()
        p["Mit tree PGLS-lambda"] = first(pgls_predict(C_RAX, rows, tr, te, y))
        p["TaxonMean"] = taxon_mean_predict(sub, y, tr, te)
        p["PhyloNN1"]  = phylo_knn_predict(DD, rows, y, tr, te, 1)
        p["PhyloNN5"]  = phylo_knn_predict(DD, rows, y, tr, te, KNN_K)
        p["PGLS-lambda"] = first(pgls_predict(C, rows, tr, te, y))
        for a in ARMS
            append!(pooled[a], p[a])
        end
        append!(actual, y[te])
    end
    isempty(actual) && return NamedTuple[]
    return [(target=label, arm=a, scheme=scheme, seed=seed, n=n, r2=r2(pooled[a], actual)) for a in ARMS]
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
        for row in res; append_row!(OUT_CSV, row); end
        isempty(res) || @printf("  %-5s %-9s seed %d  n=%4d  PGLS %.3f  Mit tree PGLS %.3f  [%.0fs]\n",
            label, scheme, sd, res[1].n,
            only(r.r2 for r in res if r.arm == "PGLS-lambda"),
            only(r.r2 for r in res if r.arm == "Mit tree PGLS-lambda"), t)
        flush(stdout)
    end
end

df = CSV.read(OUT_CSV, DataFrame)
println(OUT_CSV, ": ", nrow(df), " rows")
