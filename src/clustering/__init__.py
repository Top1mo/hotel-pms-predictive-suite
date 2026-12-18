"""Clustering: discover booking/customer segments in the City Hotel (H2) data.

Files
- preprocessing.py            features used for clustering (log + scale, 0/1 flags, one-hot categories)
- experiment.py               shared engine: same split, preprocessing, scores and selection rule for every model
- kmeans_baseline.py / kmeans_tuned.py                 K-Means
- gmm_baseline.py / gmm_tuned.py                       Gaussian Mixture
- agglomerative_baseline.py / agglomerative_tuned.py   Agglomerative (hierarchical)
- compare_models.py           one table with every baseline and tuned model
- run_all.py                  runs everything above in the right order

Run everything: python -m src.clustering.run_all
Trained models: artifacts/clustering/. New-booking prediction for the app: src/inference/clustering.py
"""
