"""Step 1: parse the four GEO cohorts into gene-level (Entrez) matrices and tidy metadata.

Outputs (data/processed/):
  <cohort>_expr.pkl  genes x samples, log2 scale, index = Entrez ID (str)
  <cohort>_meta.csv  one row per sample
Cohorts: detroit (GSE149440), calgary (GSE59491), newyork (GSE108497), vdaart (GSE85307)
"""
import gzip, io, os, re, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)


def read_series_matrix(fn):
    """Return (characteristics DataFrame indexed by GSM, other sample fields dict, expression DataFrame or None)."""
    chars, fields, table = [], {}, []
    in_table = False
    with gzip.open(fn, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                table.append(line)
                continue
            if line.startswith("!Sample_characteristics_ch1"):
                chars.append([v.strip().strip('"') for v in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!Sample_"):
                key = line.split("\t")[0][8:]
                fields.setdefault(key, [v.strip().strip('"') for v in line.rstrip("\n").split("\t")[1:]])
    gsm = fields["geo_accession"]
    rows = [{} for _ in gsm]
    for c in chars:
        for i, v in enumerate(c):
            if ": " in v:
                k, x = v.split(": ", 1)
                rows[i][k.strip()] = x.strip()
    meta = pd.DataFrame(rows, index=gsm)
    for k in ("title", "description", "platform_id"):
        if k in fields:
            meta[k] = fields[k]
    expr = None
    if len(table) > 1:
        expr = pd.read_csv(io.StringIO("".join(table)), sep="\t", index_col=0)
        expr.index = expr.index.astype(str).str.strip('"')
        expr.columns = [c.strip('"') for c in expr.columns]
    return meta, expr


def read_annot(fn):
    with gzip.open(fn, "rt", encoding="utf-8", errors="replace") as fh:
        lines = [l for l in fh if not l.startswith(("!", "#", "^"))]
    ann = pd.read_csv(io.StringIO("".join(lines)), sep="\t", dtype=str)
    ann = ann[["ID", "Gene ID", "Gene symbol"]].dropna()
    ann = ann[~ann["Gene ID"].str.contains("///")]  # drop multi-gene probes
    return ann.set_index("ID")


def collapse_max_mean(expr, probe2gene):
    """Keep, for each gene, the probe with the highest mean expression."""
    e = expr.loc[expr.index.intersection(probe2gene.index)].copy()
    e["gene"] = probe2gene.loc[e.index].values
    e["m"] = e.drop(columns="gene").mean(axis=1)
    e = e.sort_values("m", ascending=False).drop_duplicates("gene")
    return e.set_index("gene").drop(columns="m")


def quantile_normalise(df):
    ranks = df.rank(axis=0, method="first").astype(int) - 1
    sorted_mean = np.sort(df.values, axis=0).mean(axis=1)
    out = df.copy()
    for c in df.columns:
        out[c] = sorted_mean[ranks[c].values]
    return out


def affy_entrez(expr):
    e = expr[expr.index.str.match(r"^\d+_at$")].copy()
    e.index = e.index.str.replace("_at", "", regex=False)
    return e


# ---------------- Detroit (GSE149440, HTA 2.0, BrainArray ENTREZG v23) ----------------
meta, expr = read_series_matrix(os.path.join(RAW, "GSE149440_series_matrix.txt.gz"))
m = pd.DataFrame({
    "woman": meta["individual"],
    "ga": meta["gestational age"].astype(float),
    "group": meta["group"],
    "ga_delivery": pd.to_numeric(meta["gadelivery"], errors="coerce"),
    "sample_date": pd.to_datetime(meta["sample_date"], format="%d-%b-%y", errors="coerce"),
    "del_date": pd.to_datetime(meta["del_date"], format="%d-%b-%y", errors="coerce"),
    "subgroup": meta["subgroup"],
    "batch": meta["batch"],
})
m["days_to_delivery"] = (m["del_date"] - m["sample_date"]).dt.days
m["outcome"] = m["group"].map({"Control": "term", "sPTD": "sPTB", "PPROM": "sPTB", "Early_Preeclampsia": "PE"})
m["subtype"] = m["group"].map({"Control": "term", "sPTD": "sPTL", "PPROM": "PPROM", "Early_Preeclampsia": "PE"})
m["woman"] = "D" + m["woman"].astype(str)
e = affy_entrez(expr)[m.index]
e.to_pickle(os.path.join(OUT, "detroit_expr.pkl"))
m.to_csv(os.path.join(OUT, "detroit_meta.csv"))
print("detroit", e.shape, m["group"].value_counts().to_dict())

# ---------------- Calgary (GSE59491, HuGene 2.1 ST, BrainArray ENTREZG v18) ----------------
meta, expr = read_series_matrix(os.path.join(RAW, "GSE59491_series_matrix.txt.gz"))
m = pd.DataFrame({
    "woman": "C" + meta["individual id"].astype(str),
    "timepoint": meta["sample collected at time pt (17-23weeks 1, 27-33weeks 2)"].astype(int),
    "ga": meta["gest age at sampling (weeks)"].astype(float),
    "ga_delivery": meta["gest age at delivery (weeks)"].astype(float),
})
sub = meta["birthing outcome (sptl 1, pprom 2, term 3)"].map({"1": "sPTL", "2": "PPROM", "3": "term"})
m["subtype"] = sub
m["outcome"] = np.where(sub == "term", "term", "sPTB")
e = affy_entrez(expr)[m.index]
e.to_pickle(os.path.join(OUT, "calgary_expr.pkl"))
m.to_csv(os.path.join(OUT, "calgary_meta.csv"))
print("calgary", e.shape, m["subtype"].value_counts().to_dict())

# ---------------- New York (GSE108497, Illumina HT-12 v4) ----------------
meta, _ = read_series_matrix(os.path.join(RAW, "GSE108497_series_matrix.txt.gz"))
m = pd.DataFrame({
    "woman": "N" + meta["donor_id"].astype(str),
    "array": meta["description"],
    "tp": meta["tp"],
    "ga": pd.to_numeric(meta["ga_at_collection"], errors="coerce"),
    "ga_delivery": pd.to_numeric(meta["ga_at_end_of_pregnancy"], errors="coerce"),
    "sle": meta["sle"],
    "pe": meta["pe"],
    "race": meta.get("race"),
    "batch": meta["batch"],
})
raw = pd.read_csv(os.path.join(RAW, "GSE108497_normalized_data.txt.gz"), sep="\t", index_col=0)
raw = raw[[c for c in raw.columns if not c.startswith("Detection")]]
keep = m[(m["sle"] == "0") & (m["tp"].isin(["1", "2", "3", "4"])) & m["ga"].notna()].copy()
keep = keep[keep["array"].isin(raw.columns)]
x = raw[keep["array"]]
# GenomeStudio background-subtracted values can be negative: floor, offset, log2, quantile-normalise
x = np.log2(x.clip(lower=0) + 16)
x = quantile_normalise(x)
x.columns = keep.index
ann = read_annot(os.path.join(RAW, "GPL10558.annot.gz"))
e = collapse_max_mean(x, ann["Gene ID"])
e.index = e.index.astype(str)
keep["outcome"] = np.where(keep["ga_delivery"] < 37, "PTB", "term")
keep["subtype"] = keep["outcome"]
e.to_pickle(os.path.join(OUT, "newyork_expr.pkl"))
keep.to_csv(os.path.join(OUT, "newyork_meta.csv"))
print("newyork", e.shape, keep["outcome"].value_counts().to_dict(), "women", keep["woman"].nunique())

# ---------------- VDAART (GSE85307, HuGene 1.0 ST) ----------------
meta, expr = read_series_matrix(os.path.join(RAW, "GSE85307-GPL6244_series_matrix.txt.gz"))
m = pd.DataFrame({
    "woman": "V" + meta["recruitment_id"].astype(str),
    "ga": meta["blood_draw_at_gestation_week"].astype(float),
    "ga_delivery": meta["gestation_weeks"].astype(float),
    "condition": meta["pregnancy_condition"],
    "ethnicity": meta["ethnicity"],
    "batch": meta.get("batch_id", meta.get("microarray_hybridization_date")),
})
m["outcome"] = np.where(m["ga_delivery"] < 37, "PTB", "term")
m["subtype"] = m["outcome"]
expr.index = expr.index.astype(str)
ann = read_annot(os.path.join(RAW, "GPL6244.annot.gz"))
e = collapse_max_mean(expr[m.index], ann["Gene ID"])
e.index = e.index.astype(str)
e.to_pickle(os.path.join(OUT, "vdaart_expr.pkl"))
m.to_csv(os.path.join(OUT, "vdaart_meta.csv"))
print("vdaart", e.shape, m["condition"].value_counts().to_dict())
