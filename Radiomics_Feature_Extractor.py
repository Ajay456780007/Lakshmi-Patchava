import SimpleITK as sitk
import numpy as np
from radiomics import featureextractor


def extract_radiomics_features(roi_ct, roi_mask, spacing=(1, 1, 1)):
    # Ensure binary mask
    roi_mask = (roi_mask > 0).astype(np.uint8)

    # Convert numpy → SimpleITK
    sitk_ct = sitk.GetImageFromArray(roi_ct.astype(np.float32))
    sitk_mask = sitk.GetImageFromArray(roi_mask.astype(np.uint8))

    sitk_ct.SetSpacing(spacing)
    sitk_mask.SetSpacing(spacing)

    # Initialize radiomics extractor
    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.enableAllFeatures()

    # Extract features
    results = extractor.execute(sitk_ct, sitk_mask)

    feature_keys = sorted(
        k for k, v in results.items()
        if not k.startswith("diagnostics") and isinstance(v, (int, float, np.number))
    )

    features = np.array([results[k] for k in feature_keys], dtype=np.float32)

    return features

# https://github.com/AIM-Harvard/pyradiomics/blob/master/radiomics/featureextractor.py