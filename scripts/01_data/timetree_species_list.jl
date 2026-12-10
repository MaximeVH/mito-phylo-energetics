# Species list for the TimeTree upload
#
# The OTL-matched AmP species as "Genus species", plus a map back to AmP IDs
# (TimeTree may return synonyms). Also written in two halves, because the
# uploader has a size cap.
# Output: data/trees/TimeTree_species_list{,_part1,_part2}.txt, TimeTree_species_map.csv

include(joinpath(@__DIR__, "..", "..", "src", "phylogenetic_cv.jl"))

data, _, _ = load_universe()
names_ = [replace(String(r.ID), "_" => " ") for r in eachrow(data)]
ord = sortperm(names_)
names_ = names_[ord]
sub = data[ord, :]

full = joinpath(TREE_DIR, "TimeTree_species_list.txt")
write(full, join(names_, "\n") * "\n")

half = ceil(Int, length(names_) / 2)
write(joinpath(TREE_DIR, "TimeTree_species_list_part1.txt"),
      join(names_[1:half], "\n") * "\n")
write(joinpath(TREE_DIR, "TimeTree_species_list_part2.txt"),
      join(names_[half+1:end], "\n") * "\n")

CSV.write(joinpath(TREE_DIR, "TimeTree_species_map.csv"),
          DataFrame(ID=String.(sub.ID), binomial=names_, ott=sub.ott,
                    Family=String.(sub.Family), Class=String.(sub.Class)))

@printf("wrote %d species\n", length(names_))
@printf("  %s\n", basename(full))
@printf("  part1 %d, part2 %d\n", half, length(names_) - half)
@printf("  TimeTree_species_map.csv (AmP ID <-> binomial <-> ott)\n")
println("\nfirst five lines:")
for n in names_[1:5]; println("  ", n); end
