# PGLS-lambda on the OTL tree and on TimeTree, cladistic and dated (Table 3)
#
# Species on both trees; seeds 301-305, both schemes; with all observations
# and with guesses removed (life-history traits only).
# Output: results/timetree_comparison.csv. Resumes per (target, scheme, seed).

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

const OUT_CSV   = joinpath(OUT_DIR, "timetree_comparison.csv")
const SEEDS     = collect(301:305)

isfile(TT_NWK) || error("TimeTree newick not found at $TT_NWK")

# guessed observations (as in guessed_parameter_sensitivity.jl)
function guess_flags()
    amp = CSV.read(joinpath(SCRAPE_DIR, "AMP_collection.csv"), DataFrame)
    g = Dict{Tuple{String,String},Bool}()
    for r in eachrow(amp)
        (ismissing(r.Data) || ismissing(r.Observed)) && continue
        v = r.Observed isa Number ? Float64(r.Observed) : NaN
        (isfinite(v) && v > 0) || continue
        ref = ismissing(r.Reference) ? "" : lowercase(String(r.Reference))
        g[(String(r.ID), String(r.Data))] = occursin("guess", ref)
    end
    return g
end
GUESS = guess_flags()

# the two trees on their intersection (as in timetree_dated_covariance.jl)
data, _, C_otl_full = load_universe()
amp_id = String.(data.ID)
pos_of = Dict(amp_id[i] => i for i in eachindex(amp_id))

tt_raw = parse_newick(read(TT_NWK, String))
tt_index = Dict{String,Int}()
for t in eachindex(tt_raw.parent)
    isempty(tt_raw.children[t]) || continue
    lab = replace(tt_raw.label[t], " " => "_")
    haskey(pos_of, lab) && (tt_index[lab] = t)
end
keep_ids = sort(collect(keys(tt_index)))

function covariance(tree, ids, brlen)
    D, labels, depths = path_distances(tree, brlen)
    ord = Dict(replace(labels[i], " " => "_") => i for i in eachindex(labels))
    t = [ord[id] for id in ids]; n = length(t)
    C = [(depths[t[i]] + depths[t[j]] - D[t[i], t[j]]) / 2 for i in 1:n, j in 1:n]
    return C ./ mean(diag(C))
end
C_tt_dated = covariance(tt_raw, keep_ids, copy(tt_raw.brlen))
tt_clad = cladistic!(parse_newick(read(TT_NWK, String)))
C_tt_clad = covariance(tt_clad, keep_ids, tt_clad.brlen)
sub_pos = [pos_of[id] for id in keep_ids]
C_otl = C_otl_full[sub_pos, sub_pos]; C_otl ./= mean(diag(C_otl))
C_otl_full = nothing; GC.gc()

sub  = data[sub_pos, :]
FAMS = String.(sub.Family)
IDS  = String.(sub.ID)
@printf("intersection: %d species | %d families\n", length(keep_ids), length(unique(FAMS)))

target_rows = target_loader(sub)
const ARMS = ("OTL-cladistic" => C_otl, "TT-cladistic" => C_tt_clad, "TT-dated" => C_tt_dated)

function evaluate(rows, y, scheme, seed)
    folds = scheme == "RandomCV" ? random_folds(length(y), N_FOLDS, MersenneTwister(seed)) :
                                   family_folds(FAMS[rows], N_FOLDS, MersenneTwister(seed))
    out = Float64[]
    for (_, Cm) in ARMS
        p, a = Float64[], Float64[]
        for (tr, te) in folds
            (isempty(te) || length(tr) < 60) && continue
            pr, _ = pgls_predict(Cm, rows, tr, te, y)
            append!(p, pr); append!(a, y[te])
        end
        push!(out, isempty(a) ? NaN : r2(p, a))
    end
    return out
end

# done_set keys on (target, scheme, seed); the variant is folded into the target
# label so that the two variants of one target resume independently.
DONE = done_set(OUT_CSV)

for (label, kind) in all_targets()
    rows_all, y_all = target_rows(label, kind)
    variants = kind === :lhi ? ("all", "noguess") : ("all",)
    for variant in variants
        keep = variant == "all" ? trues(length(rows_all)) :
               [!get(GUESS, (IDS[r], label), false) for r in rows_all]
        rows, y = rows_all[keep], y_all[keep]
        length(y) < 200 && continue
        key = variant == "all" ? label : label * "|noguess"
        for scheme in ("RandomCV", "FamilyCV"), sd in SEEDS
            (key, scheme, sd) in DONE && continue
            t = @elapsed sc = evaluate(rows, y, scheme, sd)
            for ((arm, _), v) in zip(ARMS, sc)
                append_row!(OUT_CSV, (target=key, variant=variant, scheme=scheme,
                                      seed=sd, n=length(y), arm=arm, r2=v))
            end
            @printf("  %-12s %-9s seed %d n=%4d  OTL %.3f  TTclad %.3f  TTdated %.3f [%.0fs]\n",
                    key, scheme, sd, length(y), sc..., t)
            flush(stdout)
        end
    end
end
println(OUT_CSV, ": ", nrow(CSV.read(OUT_CSV, DataFrame)), " rows")
