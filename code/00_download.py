"""Step 0: download the public input files into data/raw/.

Files already present are skipped. Sources: NCBI GEO FTP and the MSigDB release site.
"""
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
os.makedirs(RAW, exist_ok=True)

GEO = "https://ftp.ncbi.nlm.nih.gov/geo"
FILES = {
    # Detroit, HTA 2.0 (BrainArray Entrez CDF)
    "GSE149440_series_matrix.txt.gz": f"{GEO}/series/GSE149nnn/GSE149440/matrix/GSE149440_series_matrix.txt.gz",
    # Calgary, HuGene 2.1 ST (BrainArray Entrez CDF)
    "GSE59491_series_matrix.txt.gz": f"{GEO}/series/GSE59nnn/GSE59491/matrix/GSE59491_series_matrix.txt.gz",
    # New York, Illumina HT-12 v4: sample metadata + normalised expression (supplementary file)
    "GSE108497_series_matrix.txt.gz": f"{GEO}/series/GSE108nnn/GSE108497/matrix/GSE108497_series_matrix.txt.gz",
    "GSE108497_normalized_data.txt.gz": f"{GEO}/series/GSE108nnn/GSE108497/suppl/GSE108497_normalized_data.txt.gz",
    # VDAART, HuGene 1.0 ST
    "GSE85307-GPL6244_series_matrix.txt.gz": f"{GEO}/series/GSE85nnn/GSE85307/matrix/GSE85307-GPL6244_series_matrix.txt.gz",
    # Platform annotations (probe -> Entrez)
    "GPL10558.annot.gz": f"{GEO}/platforms/GPL10nnn/GPL10558/annot/GPL10558.annot.gz",
    "GPL6244.annot.gz": f"{GEO}/platforms/GPL6nnn/GPL6244/annot/GPL6244.annot.gz",
    # MSigDB Hallmark gene sets, Entrez IDs (release 2023.2.Hs)
    "h.all.entrez.gmt": "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2023.2.Hs/h.all.v2023.2.Hs.entrez.gmt",
}

for name, url in FILES.items():
    dest = os.path.join(RAW, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"have  {name}")
        continue
    print(f"get   {name}", flush=True)
    try:
        urllib.request.urlretrieve(url, dest + ".part")
        os.replace(dest + ".part", dest)
    except Exception as e:  # leave a clear message and keep going
        print(f"FAILED {name}: {e}\n       download it manually from {url}", file=sys.stderr)
print("done")
