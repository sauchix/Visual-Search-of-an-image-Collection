## Link to report PDF

[Visual Search of an image Collection (PDF)](Visual%20Search$20of%20an%20image%20Collection.pdf)

####################################################################################################################################################################################
## README

## The file 'cvpr_visualsearch.py' will act as the main script of all the codes
## 1. Loads all data via descriptor_select(), descriptors include Global Colour Histogram, Spatial Grid Color+Texture, Bag Of Visual Words and Gaussian Mixture Model & Fisher Vector
## 2. Build index (category) for each image
## 3. distance_compute() is a function that loops through all images and calculate choices of euclidean, mahalanobis and cosine distances
## 4. compute_pr() gives us the precision, recall and average precision at K when we query an image
## 5. mean_pr_over_all() computes the main metrics I use to experiement different descriptors, which are mean average precision, mean precision and mean recall. Also plots PR curve
## 6. Optional, run_single_query_by_name() and display_images() lets you display top 15 images for a single query, only need to enter query mat file name

####################################################################################################################################################################################
