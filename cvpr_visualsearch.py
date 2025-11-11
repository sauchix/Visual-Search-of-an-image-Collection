# %%
import os
import numpy as np
import scipy.io as sio
import cv2
from random import randint
from cvpr_compare import euclidean_distance, mahalanobis_distance, cosine_distance
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA


##### IMPORTANT PARAMETERS  #####
DESCRIPTOR_FOLDER = 'descriptors'
# Three different descriptor subfolders for 3 different types of descriptors
DESCRIPTOR_SUBFOLDER = 'globalRGBhisto'     # Descriptor subfolder for GlobalcolorHistogram or Spatial Grid descriptors
BOVW_SUBFOLDER = 'bovw_k'                   # Descriptor subfolder for Bag of visual word descriptors
FV_SUBFOLDER = 'FV_GMM'                     # Descriptor sub folder for Gaussian Mixture Model and Fisher Vector descriptors
method = "cos"      # DEFINING which distance compute method we are using, cos, eucli, maha, IMPORTANT



# 1 DATA LOADING Load all descriptors
def descriptor_select(descriptor):
   
    ALLFEAT = []
    ALLFILES = []
    for filename in sorted(os.listdir(os.path.join(DESCRIPTOR_FOLDER, descriptor))):    
        if filename.endswith('.mat'):
            img_path = os.path.join(DESCRIPTOR_FOLDER, descriptor, filename)    # This function loops and loads every descriptor file that ends with .mat
            img_data = sio.loadmat(img_path)                                    # extracts the feature vector stored under 'F' and append to ALLFEAT list
            ALLFILES.append(img_path)                                           # This gives us a numpy array of all the image descriptors
            ALLFEAT.append(img_data['F'][0])  # Assuming F is a 1D array
    # 2 Convert ALLFEAT to a numpy array
    ALLFEAT = np.array(ALLFEAT)
    NIMG = ALLFEAT.shape[0]
    # Computing PCA

    pca_dim = 32        # Choosing pca dimensions and fitting pca to our ALLFEAT arrays. In compute_distance() we can turn pca on / off
    pca = PCA(n_components=pca_dim, random_state= 88)       # Consistent random_state for comparing
    pca.fit(ALLFEAT)
    ALLFEAT_PCA = pca.transform(ALLFEAT)
    # Computing Eigan Variance
    eigenvals = pca.explained_variance_     # We can get eiganvals from build-in pca.explained_Variance
    inv_sqrt_eig = 1.0/np.sqrt(eigenvals)   # We get inv_sqrt_eig which will be a variable we use to calculate mahalanobis distances
    category = np.array([category_from_mat(p) for p in ALLFILES])
    return ALLFEAT, ALLFILES, NIMG, ALLFEAT_PCA, inv_sqrt_eig, category



# 3 Building categories
def category_from_mat(path):
    return int(Path(path).stem.split('_')[0])       # This function uses the first number of each mat file to determine the label (category) of each image




# 5 Compute distances
def distance_compute(ALLFEAT_PCA, ALLFEAT, NIMG, qidx, inv_sqrt_eig, pca = True, method=method):
    if pca:                         # pca = True / False allows us to turn pca on or off
        q = ALLFEAT_PCA[qidx]
        feats = ALLFEAT_PCA
    else:
        q = ALLFEAT[qidx]
        feats = ALLFEAT             # Depending on which distance method we choose at the top, this function loops through all images and compare their distances with the query image
    if method == "eucli":
        dst = [(euclidean_distance(q, feats[i]), i) for i in range(NIMG) if i != qidx]
    elif method == "maha":
        dst = [(mahalanobis_distance(q, feats[i], inv_sqrt_eig), i) for i in range(NIMG) if i!=qidx]
    elif method == "cos":
        dst = [(cosine_distance(q, feats[i]), i) for i in range(NIMG) if i != qidx]
    dst.sort(key = lambda x: x[0])      # Sorting the array of distances+ indices with least distance at top, for showing top 15
    return dst



# 6 Computing PR
def compute_pr(category, dst, qidx: int, K: int):       # Load in our dst list from compute_distance()
    ranked_idx = np.array([i for _, i in dst if i!=qidx], dtype = int)[:K]      # We keep top K (15) as ranked_idx (our top rankings)
    qcat = category[qidx]                                           # qcat as category of the query image
    relevant = (category[ranked_idx] == qcat).astype(np.int32)      # I created a list relevant, where I identify each ranked_idx image, where I marked 1 if it’s the
                                                                    # same category as qcat, otherwise 0
    tp_cum = np.cumsum(relevant)                                    # The cumulative true positives at each rank position, up to K 
    total_relevant = int((category == qcat).sum() - 1)              # total number of images with the same category as the query image in the entire dataset, subtracted by 1 to exclude the queryimage

    precisions = tp_cum / (np.arange(K) + 1)                        # The precision of each query image at each rank
    recalls = tp_cum / total_relevant                               # recalls is the number of true positives divided by the total true positives in the whole dataset at each rank.
    ap = precisions[relevant == 1].sum() / min(total_relevant, K)   # Average precision values at rank K, where the denominator is min(total_relevant, K), so it is not damaged by relevant items not fitin the top 15

    return {"query_category": int(qcat),                            # Saved as dictionary of results
            "relevant": relevant,
            "precisions": precisions,
            "recalls": recalls,
            "total_relevant": total_relevant,
            "ranked_idx": ranked_idx,
            "AP_at_K": float(ap),
            "correct_images": relevant.sum()
    }

# 7 Mean PR over all categories             # This function calculates the MAP, MP across all images at rank 15, also plot the PR curves
def mean_pr_over_all(K, descriptor):
    descriptor = descriptor
    ALLFEAT, ALLFILES, NIMG, ALLFEAT_PCA, inv_sqrt_eig, category = descriptor_select(descriptor)

    sum_P = np.zeros(K, dtype=float)
    sum_R = np.zeros(K, dtype=float)
    aps = []

    for qidx in range(NIMG):                # Loops through all images and treat each as query, each query we do distance_compute and compute_pr
        dst = distance_compute(ALLFEAT_PCA, ALLFEAT, NIMG, qidx, inv_sqrt_eig)  
        pr = compute_pr(category, dst, qidx=qidx, K=K)
        aps.append(pr["AP_at_K"])
        sum_P += pr['precisions']           # Adding up all precision values at 15
        sum_R += pr['recalls']              # Adding up all recall values at 15

    mAP = float(np.mean(aps))               # Mean average precision
    mean_P = sum_P / NIMG                   # Divided by the number of images to get mean precisions and recalls
    mean_R = sum_R / NIMG
    print(f"Mean Precision and Recall rate for all images. Distance Method = {method}")
    print(f"Mean Average Precision (MAP) = {mAP:.3f}")
    print(f"Mean Precision at {K} = {mean_P[-1]:.3f}")
    print(f"Mean Recall at {K} = {mean_R[-1]:.3f}")
    plt.plot(mean_R, mean_P, marker = 'o')          # Plotting our PR curve, mean precision and mean recall values at K, to K = 15
    plt.xlabel(f"Recall at K")
    plt.ylabel(f"Precision at K")
    plt.title(f"GMM & FV, Cosine, Mean PR curve - Top {K}")
    plt.grid(True, alpha=0.314)
    plt.show()


# 8 Convert paths
def mat_to_bmp_path(mat_path: str) -> str:          # This function is used in display_image() to display top 15 images from our query results
    fname = Path(mat_path).name.replace('.mat', '.bmp')
    return str(Path("MSRC_ObjCategImageDatabase_v2") / 'Images' / fname)

# 8 Single query by name of the file                # This function is used to display top 15 images in python for single query, just by entering query mat file name
def run_single_query_by_name(target_mat:str, K, descriptor):
    ALLFEAT, ALLFILES, NIMG, ALLFEAT_PCA, inv_sqrt_eig, category = descriptor_select(descriptor)
    name_to_idx = {Path(p).name: i for i, p in enumerate(ALLFILES)}
    qidx = name_to_idx[target_mat]
    dst = distance_compute(ALLFEAT_PCA, ALLFEAT, NIMG, qidx, inv_sqrt_eig)
    pr = compute_pr(category, dst, qidx=qidx, K=K)
    correct_images = pr["correct_images"]
    print(f"Query = {target_mat}, Category = {pr['query_category']}")
    print(f"Total relevant = {pr['total_relevant']}")
    print(f"correct_image = {correct_images}")
    display_images(ALLFILES, dst, qidx=qidx, K=K)   # Calls display_images

# 9 Displaying Images for single query by name      # The function to display top 15 images for single query
def display_images(ALLFILES, dst, qidx: int, K: int):
    top_paths = [mat_to_bmp_path(ALLFILES[dst[i][1]]) for i in range(K)]
    target_path = mat_to_bmp_path(ALLFILES[qidx])
    total = K + 1
    rows = int(np.ceil(total/5))
    plt.figure(figsize = (15, 3 * rows))
    img = cv2.imread(target_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(rows, 5, 1)
    plt.imshow(img); plt.axis('off'); plt.title("Target")
    # Top results
    for j, path in enumerate(top_paths, start = 2):
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(rows, 5, j)
        plt.imshow(img); plt.axis('off'); plt.title(f"Rank {j-1}")
        






# %%        ## Computing mean metrics for all images as queries ##
            ## Can change K value, or choose descritor between DESCRIPTOR_SUBFOLDER, BOVW_SUBFOLDER and FV_SUBFOLDER

mean_pr_over_all(K=15, descriptor = FV_SUBFOLDER)

# %%        ## Optional for displaying top 15 images of any query in python

# 1) Single query by name:
run_single_query_by_name("15_9_s.mat", K=15, descriptor = FV_SUBFOLDER)

