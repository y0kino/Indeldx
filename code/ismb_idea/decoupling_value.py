"""Is the decoupling step worth anything on its own?

Holds the site-axis source set fixed and only removes the decoupling, so the
difference isolates what decoupling itself buys. Reports the per-assay sign
consistency, a bootstrap interval, and a paired test. This is the number the
paper needs, because the pooled gain is dominated by adding sources.
"""
import sys
import numpy as np
from scipy.stats import wilcoxon, binomtest

sys.path.insert(0, r"D:\arxiv_llm_db\bio_survey_2026\_ismb_idea")
import core                                                   # noqa: E402

S = core.load()
B = core.build(S)
ids, Y, meta = S["ids"], S["Y"], S["meta"]
RZ, ST = B["RZ"], B["ST"]

MODS = [m for m in S["MODS"] if m != "PoET"]
print("assays", len(ids), "models", len(MODS))


def ens(d, exclude=("PoET",)):
    ms = [m for m in MODS if m not in exclude]
    return np.nanmean(np.vstack([RZ[m][d] for m in ms]), axis=0)


def site_axis(d, w_struct=0.5, exclude=("PoET",)):
    """The three-source site axis, structure weighted 0.5 as in the paper."""
    return (ens(d, exclude) + w_struct * ST[d]) / (1 + w_struct)


def combo(d, beta, w_struct=0.5, exclude=("PoET",)):
    """Total score: site axis plus a shrunken edit component."""
    e = ens(d, exclude)
    site = site_axis(d, w_struct, exclude)
    edit = e - np.nanmean(e)          # residual within the assay
    return site + beta * edit


def per_assay(beta, w_struct=0.5):
    out = {}
    for d in ids:
        r = core.rho(combo(d, beta, w_struct), Y[d])
        if r is not None:
            out[d] = r
    return out


# coupled: edit information enters at full weight (equivalent to no decoupling)
# decoupled: edit information enters at the shrunken weight chosen by the paper
for beta in (0.0, 0.2, 0.25, 1.0):
    r = per_assay(beta)
    print("beta=%.2f  mean rho %.4f  n=%d" % (beta, np.mean(list(r.values())), len(r)))

coupled = per_assay(1.0)
decoupled = per_assay(0.20)
common = sorted(set(coupled) & set(decoupled))
a = np.array([coupled[d] for d in common])
b = np.array([decoupled[d] for d in common])
diff = b - a
print()
print("paired assays:", len(common))
print("mean coupled   %.4f" % a.mean())
print("mean decoupled %.4f" % b.mean())
print("mean delta     %+.4f" % diff.mean())
print("assays improved %d/%d (%.0f%%)" % ((diff > 0).sum(), len(diff), 100 * (diff > 0).mean()))
print("sign test p=%.3g" % binomtest(int((diff > 0).sum()), len(diff), 0.5).pvalue)
try:
    print("Wilcoxon p=%.3g" % wilcoxon(diff).pvalue)
except Exception:                                             # noqa: BLE001
    pass
rng = np.random.default_rng(0)
bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
print("bootstrap 95%% CI [%+.4f, %+.4f]" % (np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
