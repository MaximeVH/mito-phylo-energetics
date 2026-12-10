# config.jl: every path the Julia scripts use
#
# Large inputs (sequence tables, Evo 2 embeddings, UMAP coordinates) are on
# Zenodo (doi:10.5281/zenodo.25046209): unpack them into large_data/ or set
# DEB_LARGE_DATA.

const REPO_ROOT = @__DIR__

# inside the repository
const RESULTS_DIR = joinpath(REPO_ROOT, "results")
const TREE_DIR    = joinpath(REPO_ROOT, "data", "trees")
const INPUT_DIR   = joinpath(REPO_ROOT, "data", "inputs")
const SCRAPE_DIR  = joinpath(INPUT_DIR, "amp_scrape")
const FIGURE_DIR  = joinpath(REPO_ROOT, "figures")
const TABLE_DIR   = joinpath(REPO_ROOT, "tables")

# outside the repository (Zenodo deposit)
const LARGE_DATA_DIR = get(ENV, "DEB_LARGE_DATA", joinpath(REPO_ROOT, "large_data"))

# Named large inputs (not checked on load: scripts that never touch them
# should run without the archive).
const EMB_PATH  = joinpath(LARGE_DATA_DIR, "all_reduced_evo2_embeddings.csv")
const UMAP_DIR  = joinpath(LARGE_DATA_DIR, "umaps")

# named files inside the repository
const OTL_TREE   = joinpath(TREE_DIR, "amp_otl_induced_subtree.tre")
const TNRS_CACHE = joinpath(TREE_DIR, "amp_otl_name_matches.csv")
const TT_NWK     = joinpath(TREE_DIR, "TimeTree_species_list.nwk")
const RAX_TREE   = joinpath(TREE_DIR, "amp_mitogenome_raxml.bestTree")  # RAxML ML tree of the mitogenome alignment

# Aliases used by the scripts: raw inputs live in the archive, outputs in results/.
const DATA_DIR = LARGE_DATA_DIR
const OUT_DIR  = RESULTS_DIR

for d in (RESULTS_DIR, FIGURE_DIR, TABLE_DIR)
    isdir(d) || mkpath(d)
end
