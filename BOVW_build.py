# %%
import os
import numpy as np
import cv2
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from pathlib import Path
import scipy.io as sio

## This file contains the entire pipeline of building and training the Kmeans codebook,
## using SIFT descriptors from images to form centres of clusters
## Finally computing TF-IDF histograms to each images as descriptors


K = 2000     # K means - Number of visual word clusters in our codebook
IMG_DIR = 'MSRC_ObjCategImageDatabase_v2/Images'
OUT_CODEBOOK = f'descriptors/bovw_codebook_k{K}.npz'
desc_per_img = 400      # Limited the amount of SIFT descriptors we get from each image, to prevent exploding
RANDOM_STATE = 42
OUT_SUBFOLDER = f'descriptors/bovw_k'

os.makedirs('descriptors', exist_ok=True)

def compute_sift(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)        # Converts our images to grayscale, as we are extracting SIFT texture descriptors
    sift = cv2.SIFT_create()
    keypoints, desc = sift.detectAndCompute(gray, None)     # Each sift descriptor is a 128-dimensional vector, as each SIFT descritor is 4x4 grid of cells, each cells contains 8-bins histogram. 4*4*8 = 128
    return desc.astype(np.float32)

def extract_SIFT_codebook(img_paths):
    all_desc = []       # An array to store our SIFT descriptors before Kmeans training
    img_names = [f for f in sorted (os.listdir(IMG_DIR)) if f.lower().endswith('.bmp')]
   # Iterating all images to extract SIFT descriptors from all images
    for i, fname in enumerate(img_names, 1):        
        path = os.path.join(IMG_DIR, fname)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        D = compute_sift(img)
        # If the number of descriptors > 400 per image, we will randomly pick 400 SIFT descriptors
        if len(D) > desc_per_img:        
            # Using Random_state + i here, so that every image uses a different random seed
            idx = np.random.default_rng(RANDOM_STATE + i).choice(len(D), desc_per_img, replace = False)
            D = D[idx]
        all_desc.append(D)
    X = np.vstack(all_desc)
    print(f"[collect] total descriptors of {len(X)}")
    return X

def train_kmeans_codebook(X, K):    # Training our K means clusters with our SIFT desciptors
    print(f"Start training with kmeans K = {K}")
    kmeans = MiniBatchKMeans(
        n_clusters = K,     # Number of visual words = K
        batch_size = 4096,      # We are training in small batches for faster speed and efficiency
        n_init = 'auto',        # We let k-means to choose good initialization settings
        random_state = RANDOM_STATE
    )
    kmeans.fit(X)       # X is a giant array of all SIFT descriptors from my dataset (2000194, 128)
                        # K- means function will find the K cluster centers in space. Each cluster becomes a visual word for our model
    # We now extract the codebook (K clusters centres), which is a matrix of (K, 128), K number of visual words, and each visual word is a SIFT pattern
    centers = kmeans.cluster_centers_.astype(np.float32)        
    out_path = OUT_CODEBOOK.format(K=K)
    np.savez_compressed(out_path, centers=centers)          # Saving the code book to descriptors folder
    print(f"Saved codebook to {out_path}")
    return centers

def main():
    img_paths = [os.path.join(IMG_DIR, f)
                 for f in sorted(os.listdir(IMG_DIR)) if f.endswith('.bmp')]
    
    # Compute code book
    X = extract_SIFT_codebook(img_paths)
    centers = train_kmeans_codebook(X, K)

if __name__ == "__main__":
    main()

# %%        ###################     PART 2 Commputes Bags of visual words descriptors for every image       ################### 

def load_codebook_build_nnindex():      # Load the codebook of cluster centres and we build a NearestNeighbor index over the centres
    data = np.load(OUT_CODEBOOK)
    centers = data['centers'].astype(np.float32)
    print(f"Loaded codebook")
    nn = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(centers)
    return centers, nn      # This is for assigning each images sift desciptor to nearest clusters later

def quantize_descriptors(desc, nn, K):
    _, idx = nn.kneighbors(desc, return_distance=True)      # For each SIFT descriptor, find its nearest cluster center
    idx = idx.ravel()
    H, _ = np.histogram(idx, bins=np.arange(K+1))       # Create a histogram of the frequency of each visual word appearing. This creates a TF histogram (Term frequency)
    return H.astype(np.float32)

def compute_idf(img_paths, nn, k):      # Computes the Inverse Document frequency for all K visual words
    df = np.zeros(K, dtype = np.int32)
    for i, path in enumerate(img_paths):        # Loops over all images
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        D = compute_sift(img)
        H = quantize_descriptors(D, nn, K)
        df += (H>0).astype(np.int32)    # df[i] is the number of images where visual word i appeared
    N = len(img_paths)
    idf = np.log((N+1) / (df+1)) + 1.0      # Here we compute the weight where common words get downweighted, rare words get up-weighted
    return idf.astype(np.float32)

def compute_bovw_histograms(img_paths, nn, K, idf):       # Compute TF-IDF BOVW for each image, and save as F
    for i, path in enumerate(img_paths):    # Loops over all images
        fname = Path(path).name
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        D = compute_sift(img)
        H = quantize_descriptors(D, nn, K)      # Each image becomes a histogram of TF histogram
        H = H * idf     # We multiply TF histograms with IDF weights
        H = H/ (H.sum() + 1e-12)      # L1 Normalisation
        fout = os.path.join(OUT_SUBFOLDER, fname.replace('.bmp', '.mat'))
        sio.savemat(fout, {'F': H})
        if i % 50 == 0:
            print(f"[idf]{i}/{len(img_paths)} images processed")
        np.savez_compressed(os.path.join(OUT_SUBFOLDER, 'idf.npz'), idf=idf)
        print(f"BOVW saved")

def main():
    # Load codebook and build assignment index
    img_paths = [os.path.join(IMG_DIR, f)
                 for f in sorted(os.listdir(IMG_DIR)) if f.endswith('.bmp')]
    centers, nn = load_codebook_build_nnindex()
    # Compute IDF
    idf = compute_idf(img_paths, nn, centers.shape[0])
    # Compute TF-IDF per image and save
    compute_bovw_histograms(img_paths, nn, centers.shape[0], idf)
if __name__ == "__main__":
    main()