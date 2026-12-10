# Fig 2c: UMAP of the Evo 2 embeddings, coloured by the life-history index
#
# Reads umaps/2D_umap.csv (UMAP coordinates per accession) and the
# accession -> species ID map of Mitogenomes_for_reduced_embeddings.csv, both
# from the large-data archive. Define `lhidf` (columns species, PC1: the
# life-history index of Fig 2b) first.
# Output: figures/evo2_umap_lhi_pc1.svg

include(joinpath(@__DIR__, "..", "..", "config.jl"))
using DataFrames, CSV, Plots

isdefined(Main, :lhidf) ||
    error("define `lhidf` (species, PC1) from the life-history PCA of Fig 2b first")

umap = CSV.read(joinpath(UMAP_DIR, "2D_umap.csv"), DataFrame)
classinfo = CSV.read(joinpath(LARGE_DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), DataFrame;
                     select=[:accession, :ID])
annotated = leftjoin(umap, classinfo, on=:accession)

lhi = filter(r -> r.species in unique(skipmissing(annotated.ID)), lhidf)
withlhi = filter(r -> !ismissing(r.ID) && r.ID in unique(lhi.species), annotated)
common_df = innerjoin(lhi, withlhi, on=[:species => :ID])

fig = scatter(common_df.UMAP1, common_df.UMAP2, marker_z=common_df.PC1, color=:viridis,
              markerstrokewidth=0, xlabel="UMAP1", ylabel="UMAP2", title="",
              colorbar_title="LHI", size=(1500, 600))
Plots.savefig(fig, joinpath(FIGURE_DIR, "evo2_umap_lhi_pc1.svg"))
println("wrote ", joinpath(FIGURE_DIR, "evo2_umap_lhi_pc1.svg"))
