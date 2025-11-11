import numpy as np

# This file 'cvpr_compare' works as a helper function file, for distance_compute() in cvpr_visualsearch,py
# choosing each of these distance function to compare query image distance with other images
# 3 distances used - Euclidean, mahanobis and cosine distance

def euclidean_distance(F1, F2):     # Euclidean distance de(F1, F2) = np.sqrt((F1-F2)**2)
    x = F1 - F2
    x = x**2
    x = sum(x)
    dst = np.sqrt(x)
    return dst

def mahalanobis_distance(F1, F2, inv_sqrt_eig): # Mahalanobis distance dm(F1, F2) = np.sqrt(np.sum(((F1-F2)/inv_sqrt_eig)**2))
    x = (F1-F2) * inv_sqrt_eig
    dst = np.sqrt(np.sum(x**2))
    return dst


def cosine_distance(F1, F2, eps=1e-12):         # Cosine distance dc(F1,F2) = 1 - (dot(F1,F2) / (normF1 * normF2))
    dot = float(np.dot(F1, F2))
    norm1 = np.linalg.norm(F1)
    norm2 = np.linalg.norm(F2)
    return 1.0 - dot / (norm1 * norm2 + eps)

