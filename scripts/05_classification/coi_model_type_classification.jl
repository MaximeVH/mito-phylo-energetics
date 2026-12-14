# COI k-mer classification of typified DEB models (Table S13)
#
# On all species with COI, and on the species set of model_type_classification.jl.
# Random seeds 301-305; family-blocked seeds 302-305 (as in the regression analyses).
# Output: results/coi_model_type_classification.csv

include(joinpath(@__DIR__, "..", "..", "src", "tree_and_sequence_data.jl"))

const OUT_CSV   = joinpath(RESULTS_DIR, "coi_model_type_classification.csv")
const BOLD_COI  = joinpath(DATA_DIR, "Bold_AMP_COI_Final2025.csv")
const COINR_COI = joinpath(DATA_DIR, "COInr_AMP_COI_Final2025.csv")
const TNRS_CACHE = joinpath(TREE_DIR, "amp_otl_name_matches.csv")
const OTL_TREE   = joinpath(TREE_DIR, "amp_otl_induced_subtree.tre")
const OVERSAMPLE_RATIO = 0.4
const RAND_SEEDS = 301:305
const FAM_SEEDS  = 302:305

# COI sequences — BOLD and COInr pooled, longest per species
function add_longest!(best, path, namecol, seqcol)
    isfile(path) || (@warn "missing $path"; return best)
    df = CSV.read(path, DataFrame)
    for r in eachrow(df)
        (ismissing(r[namecol]) || ismissing(r[seqcol])) && continue
        sp = String(r[namecol]); s = String(r[seqcol])
        length(s) >= 200 || continue
        (!haskey(best, sp) || length(s) > length(best[sp])) && (best[sp] = s)
    end
    return best
end

println("Reading COI sequences …")
coi_seq = Dict{String,String}()
add_longest!(coi_seq, BOLD_COI, :identification, :nuc)
n_bold = length(coi_seq)
add_longest!(coi_seq, COINR_COI, :identification, :sequence)
@printf("  BOLD %d species; +COInr -> %d species\n", n_bold, length(coi_seq))

# Species tables
tref = CSV.read(joinpath(SCRAPE_DIR, "AMP_tref_parameters.csv"), DataFrame)
filter!(r -> !ismissing(r.Family) && !ismissing(r.Order) && !ismissing(r.Class) &&
             !ismissing(r.Phylum) && !ismissing(r.Mod), tref)
tref[!, :binomial] = [replace(String(r.ID), "_" => " ") for r in eachrow(tref)]
unique!(tref, :ID)
filter!(r -> haskey(coi_seq, r.binomial), tref)
@printf("AmP species with a COI sequence and a model label: %d\n", nrow(tref))

# the Common subset: also mitogenome, Evo2 embedding and an OTL tip
mito = CSV.read(joinpath(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), DataFrame)
emb_acc = CSV.read(EMB_PATH, DataFrame; select=[:accession]).accession
embset = Set(String.(emb_acc))
has_mito_emb = Set{String}()
for r in eachrow(mito)
    (ismissing(r.ID) || ismissing(r.sequence)) && continue
    String(r.accession) in embset && push!(has_mito_emb, String(r.ID))
end

mt = CSV.read(TNRS_CACHE, DataFrame)
matches = Dict(lowercase(String(r.binomial)) => Int(r.ott_id) for r in eachrow(mt))
otl = parse_newick(read(OTL_TREE, String))
otl_setts = Set{Int}()
for lab in otl.label
    m = match(r"ott(\d+)", lab)
    m === nothing || push!(otl_setts, parse(Int, m.captures[1]))
end
on_otl(b) = (o = get(matches, lowercase(b), 0); o > 0 && o in otl_setts)

tref[!, :common] = [String(r.ID) in has_mito_emb && on_otl(r.binomial) for r in eachrow(tref)]
@printf("  of which also mitogenome + Evo2 + OTL tip: %d\n", count(tref.common))

# The three problems, as in model_type_classification.jl
category3(mod) = startswith(mod, "s") ? "s" : startswith(mod, "a") ? "a" : "h"

function problems_for(df)
    n = nrow(df)
    mods = [String(r.Mod) for r in eachrow(df)]
    out = Vector{Any}()
    push!(out, ("ModelCategory3", collect(1:n), [category3(m) for m in mods]))
    push!(out, ("ModelType11", collect(1:n), mods))
    ch = [i for i in 1:n if String(df.Phylum[i]) == "Chordata"]
    push!(out, ("Chordata5", ch, mods[ch]))
    return out
end

"""Family-blocked folds with the family order shuffled, so that the partition
actually depends on the seed. Copied from model_type_classification.jl."""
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
function evaluate(universe, df, COI, problem, rows, labs, scheme, seed)
    n = length(rows)
    fams = String.(df.Family)[rows]
    folds = scheme == "RandomCV" ? random_folds(n, N_FOLDS, MersenneTwister(seed)) :
                                   family_folds_random(fams, N_FOLDS, MersenneTwister(seed))
    pred = String[]; actual = String[]
    for (fi, (tr, te)) in enumerate(folds)
        (isempty(te) || length(tr) < 50) && continue
        rng = MersenneTwister(seed + 13fi)
        os = oversample_indices(labs, tr, rng; ratio=OVERSAMPLE_RATIO)
        append!(pred, lgbm_classify(COI[rows[os], :], labs[os], COI[rows[te], :]))
        append!(actual, labs[te])
    end
    isempty(actual) && return nothing
    return (universe=universe, problem=problem, arm="COI k-mer GBM", scheme=scheme,
            seed=seed, n=n, n_classes=length(unique(labs)),
            accuracy=accuracy(actual, pred), kappa=cohens_kappa(actual, pred))
end

# Run both universes
rows_out = NamedTuple[]
for (universe, df) in (("COIset", tref), ("Common", tref[tref.common, :]))
    @printf("\n=== %s: %d species, %d families ===\n",
            universe, nrow(df), length(unique(String.(df.Family))))
    COI = kmer_features([coi_seq[r.binomial] for r in eachrow(df)], 4)
    for (name, rows, labs) in problems_for(df)
        for (scheme, seeds) in (("RandomCV", RAND_SEEDS), ("FamilyCV", FAM_SEEDS))
            for sd in seeds
                t = @elapsed res = evaluate(universe, df, COI, name, rows, labs, scheme, sd)
                res === nothing && continue
                push!(rows_out, res)
                @printf("  %-14s %-9s seed=%d n=%4d  acc=%.3f κ=%.3f  [%.0fs]\n",
                        name, scheme, sd, res.n, res.accuracy, res.kappa, t)
                flush(stdout)
            end
        end
    end
end

CSV.write(OUT_CSV, DataFrame(rows_out))
println("\nwritten: ", OUT_CSV)

# Summary, averaged over seeds
println("\n", "="^78)
@printf("%-9s %-15s %-10s %s\n", "universe", "problem", "scheme", "acc / kappa")
println("="^78)
for u in ("COIset", "Common"), p in ("ModelCategory3", "ModelType11", "Chordata5"),
    s in ("RandomCV", "FamilyCV")
    m = filter(r -> r.universe == u && r.problem == p && r.scheme == s, rows_out)
    isempty(m) && continue
    @printf("%-9s %-15s %-10s %.2f / %.2f   (n=%d)\n", u, p, s,
            mean(r.accuracy for r in m), mean(r.kappa for r in m), m[1].n)
end
