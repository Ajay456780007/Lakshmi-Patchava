import numpy as np
import pandas as pd

import SimpleITK as sitk


def ROI_Extraction(img, mask):
    # img, mask: sitk.Image
    roi = sitk.Mask(img, mask, outsideValue=0)
    return roi
