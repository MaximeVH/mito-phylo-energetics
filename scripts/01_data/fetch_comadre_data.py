"""OTL tree and mitogenomes for a collection independent of AmP.

COMADRE by default; for BMR set FETCH_TAG=bmr or bmr_genoud and
FETCH_SPECIES=results/<tag>_traits.csv. Run after comadre_life_history.jl or
bmr_dataset.jl. Names are matched to OTL exactly (no approximate matching).
Mitogenomes are taken from the AmP table where available, otherwise from NCBI
(RefSeq preferred). Standard library only; NCBI_API_KEY is optional.

Writes (cached; rerunning skips what exists):
  data/trees/<tag>_otl_name_matches.csv, data/trees/<tag>_otl_induced_subtree.tre
  data/inputs/<tag>/<tag>_mitogenomes.csv
"""
import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import DATA_DIR, TREE_DIR, RESULTS_DIR
import fetch_open_tree as otl

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# FETCH_TAG selects the dataset: its species list (a CSV with a `species`
# column) and the cache names. Default: COMADRE.
TAG = os.environ.get("FETCH_TAG", "comadre")
TRAITS = os.environ.get("FETCH_SPECIES", os.path.join(RESULTS_DIR, "comadre_traits.csv"))
TNRS = os.path.join(TREE_DIR, "%s_otl_name_matches.csv" % TAG)
TREE = os.path.join(TREE_DIR, "%s_otl_induced_subtree.tre" % TAG)
MITO = os.path.join(REPO, "data", "inputs", TAG, "%s_mitogenomes.csv" % TAG)
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
KEY = os.environ.get("NCBI_API_KEY", "")
PAUSE = 0.12 if KEY else 0.4

csv.field_size_limit(10**9)


def eutil(name, **params):
    if KEY:
        params["api_key"] = KEY
    url = EUTILS + name + ".fcgi?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                time.sleep(PAUSE)
                return r.read().decode()
        except Exception as e:  # network hiccup or rate limit: back off and retry
            time.sleep(2 * (attempt + 1))
            last = e
    raise RuntimeError("E-utilities failed: %s" % last)


def ncbi_mitogenome(binomial):
    """(accession, sequence) of one complete mitogenome, or None."""
    base = '"%s"[Organism] AND mitochondrion[Title] AND "complete genome"[Title]' % binomial
    for term in (base + " AND srcdb_refseq[Properties]", base):
        js = json.loads(eutil("esearch", db="nuccore", term=term, retmode="json", retmax=20))
        ids = js["esearchresult"]["idlist"]
        if not ids:
            continue
        summ = json.loads(eutil("esummary", db="nuccore", id=",".join(ids), retmode="json"))
        recs = [summ["result"][i] for i in summ["result"]["uids"]]
        recs = [r for r in recs if 12000 <= int(r.get("slen", 0)) <= 50000]
        if not recs:
            continue
        best = max(recs, key=lambda r: (r["caption"].startswith("NC_"), int(r["slen"])))
        fasta = eutil("efetch", db="nuccore", id=best["uid"], rettype="fasta", retmode="text")
        seq = "".join(l.strip() for l in fasta.splitlines() if not l.startswith(">"))
        return best["accessionversion"], seq
    return None


def main():
    with open(TRAITS, encoding="utf-8") as fh:
        species = [r["species"].replace("_", " ") for r in csv.DictReader(fh)]
    print("%s species: %d" % (TAG, len(species)))

    if os.path.exists(TNRS):
        with open(TNRS, encoding="utf-8") as fh:
            matches = {r["binomial"]: int(r["ott_id"]) for r in csv.DictReader(fh)}
    else:
        matches = otl.match_names(species)
        with open(TNRS, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["binomial", "ott_id"]); w.writerows(sorted(matches.items()))
    print("OTL matches: %d/%d" % (len(matches), len(species)))
    if not os.path.exists(TREE):
        newick = otl.induced_subtree(sorted(set(matches.values())))
        with open(TREE, "w", encoding="utf-8") as fh:
            fh.write(newick)
    print("induced subtree: %s" % TREE)

    have = {}
    if os.path.exists(MITO):
        with open(MITO, encoding="utf-8") as fh:
            have = {r["species"]: r for r in csv.DictReader(fh)}
    amp = {}
    with open(os.path.join(DATA_DIR, "Mitogenomes_for_reduced_embeddings.csv"), encoding="utf-8",
              errors="replace") as fh:
        for r in csv.DictReader(fh):
            if r.get("ID") and r.get("sequence"):
                amp[r["ID"].replace("_", " ").lower()] = r
    rows = []
    for i, sp in enumerate(species, 1):
        if sp in have:
            rows.append(have[sp]); continue
        a = amp.get(sp.lower())
        if a is not None:
            rows.append({"species": sp, "accession": a.get("Accession", a.get("accession", "")),
                         "source": "AmP set", "sequence": a["sequence"]})
            continue
        got = ncbi_mitogenome(sp)
        rows.append({"species": sp, "accession": got[0] if got else "",
                     "source": "NCBI" if got else "none", "sequence": got[1] if got else ""})
        print("  %3d/%d %-35s %s" % (i, len(species), sp, got[0] if got else "-"), flush=True)
        if i % 20 == 0:  # checkpoint
            write(rows + [have[s] for s in have if s not in {r["species"] for r in rows}])
    write(rows)
    n = sum(1 for r in rows if r["sequence"])
    print("mitogenomes: %d/%d (%d from the AmP set)" %
          (n, len(rows), sum(1 for r in rows if r["source"] == "AmP set")))


def write(rows):
    with open(MITO, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["species", "accession", "source", "sequence"])
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
