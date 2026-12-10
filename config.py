"""config.py: every path the Python scripts use; counterpart of config.jl.
"""

import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
TREE_DIR = os.path.join(REPO_ROOT, "data", "trees")
INPUT_DIR = os.path.join(REPO_ROOT, "data", "inputs")
SCRAPE_DIR = os.path.join(INPUT_DIR, "amp_scrape")
FIGURE_DIR = os.path.join(REPO_ROOT, "figures")
TABLE_DIR = os.path.join(REPO_ROOT, "tables")

OTL_TREE = os.path.join(TREE_DIR, "amp_otl_induced_subtree.tre")
TNRS_CACHE = os.path.join(TREE_DIR, "amp_otl_name_matches.csv")
TT_NWK = os.path.join(TREE_DIR, "TimeTree_species_list.nwk")
RAX_TREE = os.path.join(TREE_DIR, "amp_mitogenome_raxml.bestTree")

LARGE_DATA_DIR = os.environ.get("DEB_LARGE_DATA", os.path.join(REPO_ROOT, "large_data"))
DATA_DIR = LARGE_DATA_DIR
EMB_PATH = os.path.join(LARGE_DATA_DIR, "all_reduced_evo2_embeddings.csv")
