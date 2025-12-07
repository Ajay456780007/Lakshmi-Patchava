import numpy as np
import mahotas


def extract_zernike_features(roi_ct, order=8):
    """
    Extract Zernike moments from CT slices ONLY (no mask needed).

    Steps:
      1. Normalize CT slice
      2. Threshold (OTSU) → binary image
      3. Compute Zernike moments
      4. Aggregate mean + std across slices

    Inputs:
        roi_ct: numpy array (Z, H, W)
        order : Zernike polynomial order (default=8)

    Returns:
        1D numpy array of Zernike features (mean + std)
    """

    zernike_list = []
    Z = roi_ct.shape[0]

    for z in range(Z):
        slice_img = roi_ct[z].astype(np.float32)

        # Skip blank or noisy slices
        if np.max(slice_img) == np.min(slice_img):
            continue

        # Normalize to 0-255
        norm = slice_img - slice_img.min()
        if norm.max() > 0:
            norm = norm / norm.max()
        norm = (norm * 255).astype(np.uint8)

        # OTSU threshold to convert CT slice → binary shape
        T = mahotas.otsu(norm)
        binary = (norm > T).astype(np.uint8)

        # Zernike requires square + centered image
        h, w = binary.shape
        dim = max(h, w)
        padded = np.zeros((dim, dim), dtype=np.uint8)
        padded[:h, :w] = binary

        radius = dim // 2

        # Compute Zernike moments
        zm = mahotas.features.zernike_moments(padded, radius, degree=order)

        zernike_list.append(zm)

    # If no slice produced usable Zernike moments
    if len(zernike_list) == 0:
        print("Warning: No Zernike moments computed. Returning zeros.")
        return np.zeros(order * 2, dtype=np.float32)

    # Convert to array
    z_arr = np.array(zernike_list)

    # Mean & Std across slices
    z_mean = np.mean(z_arr, axis=0)
    z_std = np.std(z_arr, axis=0)

    zernike_features = np.concatenate([z_mean, z_std]).astype(np.float32)

    print(f"Zernike features extracted: {zernike_features.shape[0]}")

    return zernike_features


# https://github.com/ProfBressan/FeatureExtraction/blob/master/extraction/zernike.py