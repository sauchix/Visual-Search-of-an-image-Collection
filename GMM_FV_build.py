# %%
import os   
import numpy as np
import cv2
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from pathlib import Path
import scipy.io as sio
from numpy.linalg import norm
from joblib import dump, load

## This python file contains the pipeline of building and training of GMM model,
## building of Fisher Vector and compute Fisher Vector descriptors for all images.

IMG_DIR = 'MSRC_ObjCategImageDatabase_v2/Images'
OUT_GMM_PKL = f'descriptors/fv_m.joblib'
OUT_FV = Path(f'descriptors/fv_m')
desc_per_img = 1000
max_samples = 300000
RANDOM_STATE = 0
OUT_SUBFOLDER = f'descriptors/FV_GMM'

os.makedirs('descriptors', exist_ok=True)

def _to_unit8(x):       # This function rescale all pixel values in range 0,1
    m, M = x.min(), x.max()    
    if M - m < 1e-8:
        return np.zeros_like(x, dtype = np.uint8)
    y = (x-m) / (M-m)
    return (y * 255.0).astype(np.uint8) # Multiplying by 255 converts range to 0-255

def _rootsift(desc, eps= 1e-12):        # Turning SIFT into RootSIFT
    desc = desc.astype(np.float32)      # After some reasearches I have learned that taking the square root makes the SIFT descriptors stronger
    l1 = np.sum(np.abs(desc), axis = 1, keepdims = True) + eps
    desc = np.sqrt(desc / l1)
    return desc


def compute_sift(img):
    bgr = img.astype(np.float32)
    B, G, R = bgr[:,:,0], bgr[:,:,1], bgr[:,:,2]
    #  Opponent channels
    O1 = (R-G) / np.sqrt(2.0)       # O1 is the red vs green difference
    O2 = (R + G - 2.0*B) / np.sqrt(6.0)     # O2 is the yellow vs blue difference
    O3 = (R + G + B) / np.sqrt(3.0)     # O3 is the overall intensity
    I1, I2, I3 = _to_unit8(O1), _to_unit8(O2), _to_unit8(O3)    # Convert opponent channels to unit8
    sift = cv2.SIFT_create()
    kps = sift.detect(I3, None)
    _, d1 = sift.compute(I1, kps)   # Compute SIFT descriptors on all 3 channels
    _, d2 = sift.compute(I2, kps)
    _, d3 = sift.compute(I3, kps)
    n = min(len(d1), len(d2), len(d3))      # Matching descriptors lengths
    d1, d2, d3 = d1[:n], d2[:n], d3[:n]
    d1 = _rootsift(d1)      # Root SIFT normalisation
    d2 = _rootsift(d2)
    d3 = _rootsift(d3)
    D = np.concatenate([d1,d2,d3], axis = 1).astype(np.float32)
    return D

def collect_sift(img_paths):        # This function is same as the one in BOVW pipeline file
    all_desc = []
    img_names = [f for f in sorted (os.listdir(IMG_DIR)) if f.lower().endswith('.bmp')]
    for i, fname in enumerate(img_names, 1):
        path = os.path.join(IMG_DIR, fname)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        D = compute_sift(img)
        if len(D) > desc_per_img:
            idx = np.random.default_rng(RANDOM_STATE + i).choice(len(D), desc_per_img, replace = False)
            D = D[idx]
        all_desc.append(D)
    X = np.vstack(all_desc)
    print(f"[collect] total descriptors of {len(X)}")
    if len(X) > max_samples:
        idx = np.random.default_rng(RANDOM_STATE).choice(len(X), max_samples, replace = False)
        X = X[idx]
        print(f"Downsampled to {len(X)}")
    return X



# Training GMM
def train_gmm(X, M=128):      # Loading in our ROOTSIFT descriptors
    print(f"GMM training")
    gmm = GaussianMixture(      
        n_components=M,         # M is the number of Gaussian components, which is soft visual word
        covariance_type='diag',     # Diagonal which is the standard, faster to train
        max_iter= 200,
        reg_covar = 1e-6,
        init_params = 'kmeans',     # Initalises GMM parameters with Kmeans
        random_state=420,
        verbose=1
    )
    gmm.fit(X)
    dump(gmm, OUT_GMM_PKL)          # The GMM model is saved as a file, will be used to compute FV for each image later
    print(f"Saved GMM to {OUT_GMM_PKL}")
    return gmm

#############################################################################################
# This function implements the Fisher Vector encoding for an image using SIFT descriptors
# and a trained GMM. Fisher Vector captures how the descriptor deviates from GMM parameters
# by computing the gradients of the log-likelihood with respect to means and variances of each
# Gaussian. This implementation follows the standard Fisher Vector presented in 
# the Fisher Kernel literature - Sánchez et al., 2013; Perronnin et al., 2010

def fisher_vector(desc, gmm, eps = 1e-12, power_alpha=0.5):
    gamma = gmm.predict_proba(desc)
    T = float(desc.shape[0])
    # We are extracting GMM model weights here
    pi = gmm.weights_   #   Mixture weights
    mu = gmm.means_     #   Means
    cov = gmm.covariances_      # Diagonal variances
    sigma = np.sqrt(cov)        # Standard deviation

    x = desc
    x_exp = x[:, None, :]       # Inserts an extra dimension to compare every Gaussian
    mu_exp = mu[None, :, :]     # New dimension for mean to broadcast
    sigma_exp = sigma[None, :, :]       # New dimension for std to broadcast

    x_mu = (x_exp - mu_exp) / (sigma_exp + eps)     # Standardized residuals, captures how many standard deviations each descriptor is away from the Gaussian mean
    x_mu2 = x_mu**2     # Squared standardized residuals
    gamma_exp = gamma[:, :, None]       # Expand responsibilities to match feature dims

    # First Order Mean computations
    u = (gamma_exp * x_mu).sum(axis=0)      # Weighted sum of standardized residuals over all descriptors
    u = u / (T * np.sqrt(pi[:, None] + eps))        # Divided by T which average over desciptors, and normalized. Information of how images descriptor shift the means of each Gaussian
    
    # Second Order - Variance computations
    v = (gamma_exp * (x_mu2 - 1)).sum(axis=0)       # Weighted sum of standardized square - 1, 
    v = v / (T * np.sqrt(2*pi[:, None] + eps))      # FV normalization
    fv = np.concatenate([u,v], axis = 1).ravel().astype(np.float32)
    fv = np.sign(fv) * np.sqrt(np.abs(fv) + eps)        # Power normalization
    fv = fv / (norm(fv) + eps)      # L2 normalization
    return fv.astype(np.float32)


####        Build FV for every image        ####

def compute_fv_all(IMG_DIR):
    gmm = load(OUT_GMM_PKL)
    img_names = [f for f in sorted (os.listdir(IMG_DIR)) if f.lower().endswith('.bmp')]
    all_paths = []
    for i, fname in enumerate(img_names, 1):        # Loop over all images and build FV descriptors on all iamges
        path = os.path.join(IMG_DIR, fname)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        D = compute_sift(img)
        fv = fisher_vector(D, gmm)
        fout = os.path.join(OUT_SUBFOLDER, fname.replace('.bmp', '.mat'))
        sio.savemat(fout, {'F': fv})
        if i % 50 == 0 or i == len(img_names):
                print(f"[fv]{i}/{len(img_names)} images processed")
    print(f"FV saved")


# %%        #### PART 1 Training GMM model  ####

img_paths = [os.path.join(IMG_DIR, f)
                 for f in sorted(os.listdir(IMG_DIR)) if f.endswith('.bmp')]

X = collect_sift(img_paths)
gmm = train_gmm(X)

# %%        #### PART 2 Computing Fisher Vector for all images  ####

compute_fv_all(IMG_DIR)