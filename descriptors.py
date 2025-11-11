import cv2
import numpy as np

## This file contains functions that changes image files into descriptor .mat files
## Including global_colour_histogram() and grid_colour_texture_descriptor()


def quantize_image(img, Q):             # A function that gets the RGB values of an image and quantize the RGB values in Q number of bins
    img_u16 = img.astype(np.uint16)     # We must use uint16 format to hold all values after quantisation
    Bq = (img_u16[:,:,0] * Q) // 256    # We use // instead of / to get the bin index
    Gq = (img_u16[:,:,1] * Q) // 256
    Rq = (img_u16[:,:,2] * Q) // 256
    c_bins = (Rq * (Q**2)) + (Gq * Q) + Bq  # Converting the color channels into 1 single bin index of 0 to (Q^3) - 1
    return c_bins

def global_colour_histogram(img, Q=8):      # global colour histogram function that converts an image to its overall colour distribution histogram descriptor, with Q^3 bins
    c_bins = quantize_image(img, Q)
    H = np.bincount(c_bins.ravel(), minlength = Q**3).astype(np.float32) # Creating a histogram of Q^3 bins
    H /= H.sum()
    return H

def texture_descriptor(img, T):             # Texture descriptor that uses Sobel filter
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)     # Using grayscale since its a texture descriptor
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize =3)            # Measures horizontal gradient changes
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize =3)            # Measures vertical gradient changes

    # Computing angle and magnitude mannually instead of using cv2.cartToPolar function
    mag = np.sqrt(gx*gx + gy*gy)            # Gets the magniture = √(gx2 + gy2)
    ang_deg = np.degrees(np.arctan2(gy, gx))    # Gets the angle orientations
    ang_deg = ang_deg % 180.0 # 180 degrees     # Applying modulo 180 changes it to unsigned angles 0 - 180, opposite direction doesnt matter for texture
    t_bins = np.floor((ang_deg/180.0) * T).astype(np.int32)     # Quantized the angles into T angular bins, the higher the T level, the more precise in angle gradient
    t_bins = np.clip(t_bins, 0, T-1)
    return t_bins, mag


def grid_color_texture_descriptor(img, Q=4, T=8, grid=(8, 8)):      # 8 by 8 grids
    c_bins = quantize_image(img, Q)                 # Takes color bins
    t_bins, mag = texture_descriptor(img, T=T)      # Takes texture bins

    H, W = c_bins.shape                             # Use the colour bins shape as H, W
    rows = np.linspace(0, H, grid[0] + 1, dtype = int)
    columns = np.linspace(0, W, grid[1] +1, dtype = int)

    parts = []                                      # For loop to loop over all rows and columns = number of grids
    for r in range(grid[0]):
        for c in range(grid[1]):
            y0, y1 = rows[r], rows[r+1]
            x0, x1 = columns[c], columns[c+1]

            # Color histogram each grid
            sub_c = c_bins[y0:y1, x0:x1].ravel()
            H_c = np.bincount(sub_c, minlength = Q**3).astype(np.float32) # Creating a histogram of Q^3 bins
            sc = H_c.sum()
            if sc > 0: # Normalisation
                H_c /= sc
            # H_c = []

            # Texture histogram each grid
            sub_t = t_bins[y0:y1, x0:x1].ravel()
            sub_magnitude = mag[y0:y1, x0:x1].ravel()
            H_t = np.bincount(sub_t, weights = sub_magnitude, minlength=T).astype(np.float32)
            st = H_t.sum()
            if st > 0:
                H_t /= st
            # H_t = []

            # Concat texture and color for each grid
            parts.append(np.concatenate([H_c, H_t], axis = 0))
    desc = np.concatenate(parts, axis = 0)      # Concat all grids together as our descriptors for an image
    return desc

