
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = (
    PROJECT_ROOT
    / "Documents"
    / "retrieval_depth_success.png"
)


# Frozen retrieval-depth results
k = [1, 3, 5, 10, 20]

dense = [
    15.0,
    33.3,
    43.3,
    50.0,
    56.7,
]

bm25 = [
    11.7,
    33.3,
    38.3,
    41.7,
    48.3,
]

hybrid_rrf = [
    21.7,
    36.7,
    40.0,
    45.0,
    55.0,
]


plt.figure(
    figsize=(6.2, 3.5)
)

plt.plot(
    k,
    dense,
    marker="o",
    label="Dense",
)

plt.plot(
    k,
    bm25,
    marker="s",
    label="BM25",
)

plt.plot(
    k,
    hybrid_rrf,
    marker="^",
    label="Hybrid RRF",
)

plt.xlabel(
    "Retrieval depth (k)"
)

plt.ylabel(
    "Complete required-evidence success (%)"
)

plt.xticks(k)

plt.ylim(
    0,
    65,
)

plt.legend(
    frameon=False,
    ncol=3,
    loc="upper center",
)

plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print(
    f"Saved figure:\n{OUTPUT_FILE}"
)