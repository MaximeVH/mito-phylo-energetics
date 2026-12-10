"""Convert Table S2 of Genoud, Isler & Martin (2018) from xlsx to CSV.

Download brv12350-sup-0003-tables2.xlsx by hand (Wiley refuses scripted
downloads) into data/inputs/bmr/. Standard library only; every worksheet is
written as data/inputs/bmr/genoud2018_tableS2_<sheet>.csv.
"""
import csv
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = os.path.join(REPO, "data", "inputs", "bmr")
SRC = os.path.join(DIR, "brv12350-sup-0003-tables2.xlsx")
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def col_index(ref):
    letters = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n - 1


def main():
    z = zipfile.ZipFile(SRC)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    for sh in wb.find("m:sheets", NS):
        name = sh.get("name")
        path = "xl/" + target[sh.get("{%s}id" % NS["r"])].lstrip("/").replace("xl/", "")
        rows = []
        for row in ET.fromstring(z.read(path)).iter("{%s}row" % NS["m"]):
            vals = {}
            for c in row.findall("m:c", NS):
                v = c.find("m:v", NS)
                if v is None:
                    t = c.find("m:is/m:t", NS)
                    val = t.text if t is not None else ""
                else:
                    val = shared[int(v.text)] if c.get("t") == "s" else v.text
                vals[col_index(c.get("r"))] = val
            if vals:
                rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
        width = max((len(r) for r in rows), default=0)
        out = os.path.join(DIR, "genoud2018_tableS2_%s.csv" % re.sub(r"\W+", "_", name).strip("_"))
        with open(out, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(r + [""] * (width - len(r)) for r in rows)
        print("%-30s %5d rows x %d columns -> %s" % (name, len(rows), width, os.path.basename(out)))


if __name__ == "__main__":
    sys.exit(main())
