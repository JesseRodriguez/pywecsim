"""Minimal .xlsx/.xlsm reader: parses the sheet XML only (macros in .xlsm files are never touched).

``read(path)`` -> {sheet name: {row (1-based): {column (0-based): value}}}; ``read_sheet(path, name)``.
"""
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def col_idx(ref):
    s = re.match(r"([A-Z]+)", ref).group(1)
    n = 0
    for ch in s:
        n = n * 26 + ord(ch) - 64
    return n - 1


def read(path, only=None):
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    rmap = {r.get("Id"): r.get("Target") for r in rels}
    out = {}
    for sh in wb.find("m:sheets", NS):
        if only is not None and sh.get("name") != only:
            continue
        rid = sh.get("{%s}id" % NS["r"])
        tgt = rmap[rid].lstrip("/")
        if not tgt.startswith("xl/"):
            tgt = "xl/" + tgt
        root = ET.fromstring(z.read(tgt))
        rows = {}
        for row in root.iter("{%s}row" % NS["m"]):
            rn = int(row.get("r"))
            vals = {}
            for c in row.findall("m:c", NS):
                t = c.get("t")
                v = c.find("m:v", NS)
                if t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter("{%s}t" % NS["m"]))
                elif v is None:
                    continue
                elif t == "s":
                    val = ss[int(v.text)]
                elif t in ("str", "e"):
                    val = v.text
                elif t == "b":
                    val = bool(int(v.text))
                else:
                    try:
                        val = float(v.text)
                    except ValueError:
                        val = v.text
                vals[col_idx(c.get("r"))] = val
            rows[rn] = vals
        out[sh.get("name")] = rows
    return out


def read_sheet(path, name):
    return read(path, only=name)[name]


if __name__ == "__main__":
    d = read(sys.argv[1])
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    only = sys.argv[3] if len(sys.argv) > 3 else None
    for name, rows in d.items():
        if only and name != only:
            continue
        print("=== sheet", name, len(rows))
        for rn in sorted(rows)[:lim]:
            r = rows[rn]
            if r:
                print(rn, [(k, r[k]) if isinstance(r[k], float) else r[k] for k in sorted(r)][:40])
