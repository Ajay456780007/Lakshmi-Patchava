import numpy as np
import mahotas

def tamura_coarseness(img):
    img = img.astype(np.float32)
    w, h = img.shape
    kmax = 5  # suggested in literature
    E = np.zeros((kmax, w, h))

    for k in range(kmax):
        size = 2**k
        kernel = np.ones((size, size))
        S = mahotas.convolve(img, kernel) / (size * size)
        E[k] = S

    # Compute best size for each pixel
    Sbest = np.zeros((w, h))
    for k in range(1, kmax):
        diff = np.abs(E[k] - E[k-1])
        Sbest = np.maximum(Sbest, diff * (2**k))

    return Sbest.mean()


def tamura_contrast(img):
    """Computes Tamura Contrast."""
    img = img.astype(np.float32)
    mean = img.mean()
    std = img.std()
    if std == 0:
        return 0.0
    kurt = np.mean((img - mean)**4) / (std**4 + 1e-6)
    return std / (kurt ** 0.25)


def tamura_directionality(img):
    """Computes Tamura Directionality."""
    img = img.astype(np.float32)

    # Sobel horizontal gradient
    gx = mahotas.sobel(img)          # horizontal edges

    # Sobel vertical gradient (transpose method)
    gy = mahotas.sobel(img.T).T      # vertical edges

    # Angle calculation
    theta = np.arctan2(gy, gx)

    # Histogram of directions
    hist, _ = np.histogram(theta, bins=16, range=(-np.pi, np.pi))

    hist = hist.astype(np.float32)
    hist = hist / (hist.sum() + 1e-6)

    return np.std(hist)



def extract_tamura_features(roi_ct):
    """
    Extract Tamura features (coarseness, contrast, directionality)
    slice-wise from CT ROI.
    Returns: 1D vector => mean + std (6 features)
    """
    features = []

    Z = roi_ct.shape[0]

    for z in range(Z):
        slice_img = roi_ct[z]

        # Skip blank slices
        if np.max(slice_img) == np.min(slice_img):
            continue

        # Normalize to 0–255
        norm = slice_img - slice_img.min()
        if norm.max() > 0:
            norm = (norm / norm.max()) * 255
        norm = norm.astype(np.uint8)

        # Compute individual Tamura features
        C = tamura_coarseness(norm)
        K = tamura_contrast(norm)
        D = tamura_directionality(norm)

        features.append([C, K, D])

    if len(features) == 0:
        print("Warning: No usable slices for Tamura. Returning zeros.")
        return np.zeros(6, dtype=np.float32)

    feat_arr = np.array(features)     # shape = (slices, 3)

    # Mean + Std → total 6 features
    mean_vals = feat_arr.mean(axis=0)
    std_vals = feat_arr.std(axis=0)

    final_feat = np.concatenate([mean_vals, std_vals]).astype(np.float32)

    print(f"Tamura features extracted: {final_feat.shape[0]}")

    return final_feat

# https://github.com/Rohit-Kundu/Traditional-Feature-Extraction/blob/main/Tamura.py