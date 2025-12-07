import numpy as np
import mahotas


def extract_haralick_features(roi_ct, roi_mask):
    """
    Extract Haralick texture features (2D slice-wise) using mahotas.
    Returns a 1D vector: mean + std across slices.
    """
    haralick_list = []

    Z = roi_ct.shape[0]

    for z in range(Z):
        slice_img = roi_ct[z]
        slice_mask = roi_mask[z]

        # Apply mask (remove outside region)
        slice_img = slice_img * (slice_mask > 0)

        # Haralick requires uint8 or int
        # Normalize to 0-255
        slice_norm = slice_img - slice_img.min()
        if slice_norm.max() > 0:
            slice_norm = (slice_norm / slice_norm.max()) * 255

        slice_norm = slice_norm.astype(np.uint8)

        # Compute Haralick features (returns 4-direction 13-feature matrix => shape (4,13))
        har = mahotas.features.haralick(slice_norm, return_mean=False)

        # Flatten 4x13 => (52,)
        har = har.reshape(-1)

        haralick_list.append(har)

    har_arr = np.array(haralick_list)

    har_mean = np.mean(har_arr, axis=0)
    har_std = np.std(har_arr, axis=0)

    # Combine into 1D vector → shape (104,)
    har_features = np.concatenate([har_mean, har_std]).astype(np.float32)

    print(f"Haralick features extracted: {har_features.shape[0]} features")

    return har_features


# def haralick_features(img):  # Haralick features like contrast, homogeneity, entropy
#     gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     distance = [1, 2, 3]
#     angle = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
#     glcm = greycomatrix(gray_img,
#                         distances=distance,
#                         angles=angle,
#                         symmetric=True,
#                         normed=True)
#     terms = ['contrast', 'energy', 'homogeneity', 'correlation', 'dissimilarity']
#     contrast = greycoprops(glcm, terms[0]).flatten()
#     homogeneity = greycoprops(glcm, terms[1]).flatten()
#     entropy_value = entropy(gray_img)
#     haralick = np.hstack((contrast, homogeneity, entropy_value))
#     return [haralick]

# https://github.com/ProfBressan/FeatureExtraction/blob/master/extraction/haralick.py