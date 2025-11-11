# %%

import os
import numpy as np
import scipy.io as sio
from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
## This file implements SVM classifier machine learnning to test on Spatial Grid, 
## Bag of visual words and GMM+FV descriptors. Precision, recall confusion will be
## computed to compare the results

# 1. LOADING ALL THE DATA
DESCRIPTOR_FOLDER = 'descriptors'
DESCRIPTOR_SUBFOLDER = 'globalRGBhisto'
BOVW_SUBFOLDER = 'bovw_k'
FV_SUBFOLDER = 'FV_GMM'

def category_from_mat(path):
    return int(Path(path).stem.split('_')[0])

def descriptor_select(descriptor):      # Load all images and get their indices and categoreies
    ALLFEAT = []
    ALLFILES = []
    for filename in sorted(os.listdir(os.path.join(DESCRIPTOR_FOLDER, descriptor))):
        if filename.endswith('.mat'):
            img_path = os.path.join(DESCRIPTOR_FOLDER, descriptor, filename)
            img_data = sio.loadmat(img_path)
            ALLFILES.append(img_path)
            ALLFEAT.append(img_data['F'][0])  # Assuming F is a 1D array
    # 2 Convert ALLFEAT to a numpy array
    ALLFEAT = np.array(ALLFEAT)
    NIMG = ALLFEAT.shape[0]
    category = np.array([category_from_mat(p) for p in ALLFILES])
    return ALLFEAT, ALLFILES, NIMG, category




descriptor = FV_SUBFOLDER
ALLFEAT, ALLFILES, NIMG, category = descriptor_select(descriptor)

print("Shape of feature:", ALLFEAT.shape)
print("Number of classes:", len(np.unique(category)))


split = 0.6     # Splitting the test and training set, with training set = split = 0.6
X_train, X_test, y_train, y_test = train_test_split(ALLFEAT, category, test_size = 1 - split, random_state=420)
pca = PCA(n_components=64, whiten= True, random_state= 13)      # PCA beforehand, works way better for GMM + FV, espeically with whiten
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

print("Training sample = ", len(X_train))
print("Testing sample = ", len(X_test))

####    SVM Training   ####     #
svm = SVC(C = 100, kernel = 'rbf', verbose = False)     # SVM training parameters
svm.fit(X_train, y_train)

train_pred = svm.predict(X_train)       # Predicting the training set with trained SVM
test_pred = svm.predict(X_test)         # Predicint the testing set with trained SVM

train_acc = accuracy_score(y_train, train_pred)     # Display the train score
test_acc = accuracy_score(y_test, test_pred)        # Display the test score
print(f"Classification training score: {train_acc:.4f}")
print(f"Classification testing score: {test_acc:.4f}")


# A build-in function ConfusionMatrixDisplay from sklearn, that gives us the 
# confusion matrix by counting how many times each class appeared
labels = np.unique(category)
# Raw-count confusion matrix
cm = confusion_matrix(y_test, test_pred, labels=labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
fig, ax = plt.subplots(figsize=(8, 8))
disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
ax.set_title("GMM & FV Spatial Grid (Counts)")
plt.tight_layout()
plt.show()
