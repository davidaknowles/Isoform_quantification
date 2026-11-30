"""
Cell classes for the Hardwick et al. 2022 nuclei (donors FCtx1, FCtx2). CellTypist on the long-read gene counts sends
most low-count nuclei to microglia, so labels come from short reads where they exist:

  FCtx1  CellTypist Adult_Human_MTG (majority voting over a PCA + k-means over-clustering, as
         kinnex_parse/celltypist_labels.py) on the 10x short-read matrix (GEO GSE178175; both GEO samples carry this
         donor's matrix), supertypes mapped to classes (hardwick_truth.cell_class).
  FCtx2  no short-read matrix: a multinomial logistic regression trained on FCtx1's long-read gene counts
         (log CP10k, the genes most variable in FCtx1) with the short-read classes, applied to FCtx2's long-read counts;
         its 5-fold cross-validated accuracy on FCtx1 is printed. Nuclei with class probability < MIN_PROB are left out.

Writes <hardwick_dir>/labels.tsv (cell, donor, cell_class, source, prob) for hardwick_truth.py.

Run (CellTypist venv, Python 3.12 module): python analyses/human_brain/hardwick_labels.py <hardwick_dir>
"""

import sys
from pathlib import Path

import anndata
import celltypist
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classes import cell_class  # noqa: E402

MIN_PROB, N_GENES, MIN_UMIS = 0.5, 3000, 100


def sr_labels(hdir):
    g = hdir / "geo" / "GSM5381311_FCtx1_10X_sc_"
    X = sp.csr_matrix(scipy.io.mmread(g.with_name(g.name + "matrix.mtx.gz"))).T.tocsr().astype(np.float32)
    bc = pd.read_csv(g.with_name(g.name + "barcodes.tsv.gz"), header=None)[0].str.replace("-1", "", regex=False)
    fe = pd.read_csv(g.with_name(g.name + "features.tsv.gz"), sep="\t", header=None)
    ad = anndata.AnnData(X=X, obs=pd.DataFrame(index=("FCtx1_" + bc).to_numpy()), var=pd.DataFrame(index=fe[1].to_numpy()))
    ad.var_names_make_unique()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    pca = sc.pp.pca(ad, n_comps=50, copy=True).obsm["X_pca"]
    cl = MiniBatchKMeans(n_clusters=max(2, ad.n_obs // 25), random_state=0, n_init=3).fit_predict(pca)
    p = celltypist.annotate(ad, model="Adult_Human_MTG.pkl", majority_voting=True, over_clustering=cl.astype(str))
    sup = p.predicted_labels["majority_voting"].astype(str).str.replace(" ", "_")
    return pd.Series([cell_class(s) for s in sup], index=ad.obs_names)


def main(hdir):
    hdir = Path(hdir)
    md = hdir / "molecules"
    X = sp.csr_matrix(scipy.io.mmread(md / "counts.mtx")).astype(np.float32)
    cells = np.array((md / "cells.txt").read_text().split()[: X.shape[0]])
    genes = np.array((md / "genes.txt").read_text().split())
    umis = np.asarray(X.sum(1)).ravel()
    keep = umis >= MIN_UMIS
    X, cells = X[keep], cells[keep]
    Xn = sp.diags(1e4 / np.asarray(X.sum(1)).ravel()) @ X
    Xn.data = np.log1p(Xn.data)
    donor = np.where(pd.Series(cells).str.startswith("FCtx1_"), "FCtx1", "FCtx2")

    sr = sr_labels(hdir)
    y = pd.Series(cells).map(sr).to_numpy()
    tr = (donor == "FCtx1") & pd.notna(y)
    mu = np.asarray(Xn[tr].mean(0)).ravel()
    var = np.asarray(Xn[tr].multiply(Xn[tr]).mean(0)).ravel() - mu ** 2
    top = np.argsort(-var)[:N_GENES]
    clf = LogisticRegression(max_iter=2000, C=0.1)
    cv = cross_val_predict(clf, Xn[tr][:, top], y[tr], cv=5)
    print(f"FCtx1 long-read classifier, 5-fold accuracy {np.mean(cv == y[tr]):.3f}")
    print(pd.crosstab(pd.Series(y[tr], name="short reads"), pd.Series(cv, name="long reads (CV)")).to_string())
    clf.fit(Xn[tr][:, top], y[tr])
    te = donor == "FCtx2"
    pr = clf.predict_proba(Xn[te][:, top])
    out = pd.concat([
        pd.DataFrame({"cell": cells[tr], "donor": "FCtx1", "cell_class": y[tr], "source": "short reads", "prob": 1.0}),
        pd.DataFrame({"cell": cells[te], "donor": "FCtx2", "cell_class": clf.classes_[pr.argmax(1)],
                      "source": "long-read classifier", "prob": pr.max(1)})], ignore_index=True)
    out = out[out.prob >= MIN_PROB]
    out.to_csv(hdir / "labels.tsv", sep="\t", index=False)
    print(pd.crosstab(out.cell_class, out.donor).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
