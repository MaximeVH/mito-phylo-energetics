# Basal metabolic rate of endotherms: AnAge and Genoud et al. (2018)
#
# AnAge: mammals and birds with a metabolic rate and the body mass at
# measurement. Genoud: the SELECT set of Table S2 (convert_genoud_bmr.py first).
# Output: results/bmr_traits.csv, results/bmr_genoud_traits.csv

using CSV, DataFrames, Printf

include(joinpath(@__DIR__, "..", "..", "config.jl"))
const IN = joinpath(INPUT_DIR, "bmr", "anage", "anage_data.txt")
const OUT = joinpath(RESULTS_DIR, "bmr_traits.csv")

a = CSV.read(IN, DataFrame; delim='\t')
rename!(a, "Metabolic rate (W)" => :bmr_W, "Body mass (g)" => :mass_g)
filter!(r -> r.Class in ("Mammalia", "Aves") && !ismissing(r.bmr_W) && !ismissing(r.mass_g) &&
             r.bmr_W > 0 && r.mass_g > 0, a)
out = DataFrame(species=[string(r.Genus, "_", r.Species) for r in eachrow(a)],
                class=String.(a.Class), order=String.(a.Order), family=String.(a.Family),
                bmr_W=Float64.(a.bmr_W), mass_g=Float64.(a.mass_g))
unique!(out, :species)
CSV.write(OUT, out)
@printf("AnAge: %d endotherm species (%d mammals, %d birds)\n", nrow(out),
        count(==("Mammalia"), out.class), count(==("Aves"), out.class))

# Mammals: Genoud, Isler & Martin (2018), Table S2, SELECT set (CSV from
# convert_genoud_bmr.py). BMR in ml O2/h, mass in g. The table gives no family,
# so it is taken from AnAge, by species or else by genus.
const GENOUD = joinpath(INPUT_DIR, "bmr", "genoud2018_tableS2_Feuil1.csv")
const OUT_G = joinpath(RESULTS_DIR, "bmr_genoud_traits.csv")
g = CSV.read(GENOUD, DataFrame; header=2, missingstring=["", "NA"])
filter!(r -> !ismissing(r.SELECT) && r.SELECT == 1 && !ismissing(r["Species W&R"]) &&
             !ismissing(r["body mass"]) && !ismissing(r.BMR), g)
anage_all = CSV.read(IN, DataFrame; delim='\t')
fam = Dict(string(r.Genus, "_", r.Species) => String(r.Family) for r in eachrow(anage_all))
famg = Dict{String,String}()
for r in eachrow(anage_all)
    r.Class == "Mammalia" && (famg[String(r.Genus)] = String(r.Family))
end
sp = [replace(strip(String(s)), " " => "_") for s in g[!, "Species W&R"]]
outg = DataFrame(species=sp, class=fill("Mammalia", nrow(g)), order=String.(g.Order),
                 family=[get(fam, s, get(famg, split(s, "_")[1], "NA")) for s in sp],
                 bmr_W=Float64.(g.BMR), mass_g=Float64.(g[!, "body mass"]))
unique!(outg, :species)
CSV.write(OUT_G, outg)
@printf("Genoud SELECT: %d mammal species (family known for %d)\n", nrow(outg), count(!=("NA"), outg.family))
