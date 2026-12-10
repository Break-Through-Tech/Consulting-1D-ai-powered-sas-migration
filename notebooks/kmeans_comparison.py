"""Compare scikit-learn's KMeans stars with SAS's, for the README.

Run from the main project folder: pip install scikit-learn, then
python notebooks/kmeans_comparison.py
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline.program2 import quintile_median_seeds  # noqa: E402
from src.data_io import load_sas_output  # noqa: E402


def different_stars(use_sas_seeds=False, random_state=None):
    """Hospitals whose KMeans star differs from SAS, over all three peer groups."""
    star = load_sas_output("star_2025jul")
    total = 0
    for _, group in star[star["report_indicator"] == 1].groupby("cnt_grp"):
        scores = group["summary_score"].to_numpy(float)
        if use_sas_seeds:
            seeds = np.asarray(quintile_median_seeds(scores)).reshape(-1, 1)
            model = KMeans(n_clusters=5, init=seeds, n_init=1, tol=0, max_iter=1000)
        else:
            model = KMeans(n_clusters=5, n_init=10, random_state=random_state)
        labels = model.fit_predict(scores.reshape(-1, 1))
        # Stars are the clusters ranked by their means.
        stars = np.argsort(np.argsort(model.cluster_centers_.ravel())) + 1
        total += int((stars[labels] != group["star"].to_numpy()).sum())
    return total


if __name__ == "__main__":
    random_starts = [different_stars(random_state=seed) for seed in range(30)]
    print("With SAS's starting points:", different_stars(use_sas_seeds=True))
    print("With random starting points, 30 seeds:", min(random_starts), "to", max(random_starts))
