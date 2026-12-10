"""Open Tree of Life name matches and induced subtree for the AmP species.

Standard library only. Writes data/trees/amp_otl_name_matches.csv and
data/trees/amp_otl_induced_subtree.tre; later scripts run offline.
"""

import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import SCRAPE_DIR, TREE_DIR

API = "https://api.opentreeoflife.org/v3"
TNRS_CACHE = os.path.join(TREE_DIR, "amp_otl_name_matches.csv")
TREE_CACHE = os.path.join(TREE_DIR, "amp_otl_induced_subtree.tre")
BATCH = 250


def post(path, payload, timeout=600):
    """POST JSON, returning (status, parsed body). Errors carry a body too --
    an unresolvable OTT id comes back as HTTP 400 with the offending ids
    listed, which is information the caller needs rather than an exception."""
    req = urllib.request.Request(
        API + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def amp_binomials():
    path = os.path.join(SCRAPE_DIR, "AMP_tref_parameters.csv")
    with open(path, encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    seen, out = set(), []
    for r in rows:
        if not (r.get("Family") and r.get("Class")):
            continue
        b = r["ID"].replace("_", " ")
        if b not in seen:
            seen.add(b)
            out.append(b)
    return out


def match_names(names):
    """Resolve names to OTT ids. Exact matching only: approximate matching over
    6500 binomials silently maps a species AmP has but OTL does not onto its
    nearest lexical neighbour, which would invent a tree position rather than
    admit a miss. A synonym match is kept -- it resolves to the accepted taxon,
    which is the node we want."""
    out = {}
    nb = (len(names) + BATCH - 1) // BATCH
    for bi, lo in enumerate(range(0, len(names), BATCH), start=1):
        chunk = names[lo:lo + BATCH]
        for attempt in range(4):
            status, js = post("/tnrs/match_names",
                              {"names": chunk, "context_name": "Animals",
                               "do_approximate_matching": False}, timeout=180)
            if status == 200:
                break
            time.sleep(2 * (attempt + 1))
        else:
            print("  batch %d failed: %s" % (bi, js.get("message", status)))
            continue
        for res in js.get("results", []):
            for m in res.get("matches", []):
                if "taxon" in m:
                    out[res["name"].lower()] = int(m["taxon"]["ott_id"])
                    break
        print("  TNRS batch %2d/%d -- %d resolved so far" % (bi, nb, len(out)), flush=True)
    return out


def induced_subtree(ott_ids):
    """The subtree of the synthetic tree spanning these tips. Ids absent from
    the synthesis come back in an `unknown` field rather than being skipped, so
    the call is retried with those dropped."""
    ids = list(ott_ids)
    for attempt in range(1, 9):
        status, js = post("/tree_of_life/induced_subtree",
                          {"ott_ids": ids, "label_format": "id"})
        if status == 200 and "newick" in js:
            print("  induced subtree: %d ids requested, %d reported broken"
                  % (len(ids), len(js.get("broken", {}))))
            return js["newick"]
        bad = {int(k.replace("ott", "")) for k in js.get("unknown", {})}
        if not bad:
            raise SystemExit("induced_subtree failed: %s" % js.get("message", status))
        print("  attempt %d: dropping %d ids not in the synthetic tree" % (attempt, len(bad)),
              flush=True)
        ids = [i for i in ids if i not in bad]
    raise SystemExit("induced_subtree still failing after 8 rounds of pruning")


def main():
    names = amp_binomials()
    print("AmP species with taxonomy: %d" % len(names))

    if os.path.exists(TNRS_CACHE):
        with open(TNRS_CACHE, encoding="utf-8") as fh:
            matches = {r["binomial"]: int(r["ott_id"]) for r in csv.DictReader(fh)}
        print("name matches: %d (cached)" % len(matches))
    else:
        print("Resolving AmP names against the OTL taxonomy ...")
        matches = match_names(names)
        with open(TNRS_CACHE, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["binomial", "ott_id"])
            w.writerows(sorted(matches.items()))
        print("resolved %d/%d (%.1f%%)" % (len(matches), len(names),
                                           100.0 * len(matches) / len(names)))

    if os.path.exists(TREE_CACHE):
        print("induced subtree: cached")
        return
    print("Fetching the induced subtree ...")
    newick = induced_subtree(sorted(set(matches.values())))
    with open(TREE_CACHE, "w", encoding="utf-8") as fh:
        fh.write(newick)
    print("wrote %s (%.1f MB)" % (os.path.basename(TREE_CACHE),
                                  os.path.getsize(TREE_CACHE) / 1e6))


if __name__ == "__main__":
    sys.exit(main())
