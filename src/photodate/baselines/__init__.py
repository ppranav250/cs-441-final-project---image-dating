"""Stage 3 baselines: median year, CLIP-embedding regressors/classifiers, KNN and
a random forest on pixel statistics.

numpy, pandas, PIL and scikit-learn only: nothing here imports torch or faiss,
so the baselines can run beside a GPU job without OpenMP conflicts.
"""
