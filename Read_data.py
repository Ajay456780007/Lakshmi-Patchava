from glob import glob
import numpy as np
import os
import SimpleITK as sitk
from Feature_Extraction.Radiomics_Feature_Extractor import extract_radiomics_features
from Feature_Extraction.harlic_feature_extractor import extract_haralick_features
from Feature_Extraction.Zernike_Features import extract_zernike_features
from Feature_Extraction.Tamura_Features import extract_tamura_features
from Feature_Extraction.transformer_resnet_feat import get_transformer_resnet_features_volume
# from Feature_Extraction.ROI_Extraction import ROI_Extraction
# from Feature_Extraction.Radiomics_Feature_Extractor import Radiomics_Feature_Extractor_1
# from Feature_Extraction.harlic_feature_extractor import Harlick_Features_1
# from Feature_Extraction.Tamura_Features import tamura_features
# from Feature_Extraction.Zernike_Features import zernike_features_from_roi


def read_bndbox_from_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    obj = root.find("object")
    if obj is None:
        return None

    box = obj.find("bndbox")
    xmin = int(box.find("xmin").text)
    ymin = int(box.find("ymin").text)
    xmax = int(box.find("xmax").text)
    ymax = int(box.find("ymax").text)

    return xmin, ymin, xmax, ymax


def create_mask_from_bbox(img_shape, bbox):
    mask = np.zeros(img_shape, dtype=np.uint8)
    xmin, ymin, xmax, ymax = bbox
    mask[ymin:ymax, xmin:xmax] = 1
    return mask


def Preprocessing(DB):
    if DB != "DB2":
        return

    dcm_root = "Dataset/Dataset2/Lung_Dx-E0002"
    xml_root = "Dataset/Dataset2/Lung-PET-CT-Dx-Annotations-XML-Files-rev12222020/Annotation"

    all_features = []
    all_labels = []

    # Read top-level folders: A0170, B0012, E0002, G0012
    class_folders = [f for f in os.listdir(dcm_root) if f.startswith("Lung_Dx-")]

    for case in class_folders:
        case_path = os.path.join(dcm_root, case)

        # CLASS LABEL (A,B,E,G)
        class_id = case[8]  # 'A', 'B', 'E', 'G'
        xml_case_folder = os.path.join(xml_root, case[8:] + case[9:])  # A0170, B0012...

        print("\nProcessing case:", case, " → Class:", class_id)

        dcm_list = []
        xml_list = []

        # Walk through nested folders → collect DICOMs
        for root_dir, _, files in os.walk(case_path):
            for f in files:
                if f.lower().endswith(".dcm"):
                    full_dcm = os.path.join(root_dir, f)

                    ds = pydicom.dcmread(full_dcm)
                    uid = ds.SOPInstanceUID
                    xml_path = os.path.join(xml_case_folder, uid + ".xml")

                    if os.path.exists(xml_path):
                        dcm_list.append(full_dcm)
                        xml_list.append(xml_path)

        if not dcm_list:
            print("No matching XML annotations for:", case)
            continue

        print(f"Matched {len(dcm_list)} slices in case {case}")

        # Build 3D ROI volume
        roi_slices = []
        mask_slices = []

        for dcm_path, xml_path in zip(dcm_list, xml_list):
            roi, mask = get_roi_from_dcm_xml(dcm_path, xml_path)

            if roi is not None:
                roi_slices.append(roi)
                mask_slices.append(mask)

        if len(roi_slices) == 0:
            print("No ROI slices in this case!")
            continue

        roi_ct = np.stack(roi_slices)
        roi_mask = np.stack(mask_slices)

        print("ROI 3D shape:", roi_ct.shape)

        # --- APPLY ALL FEATURE EXTRACTIONS ---
        radiomics_feat = extract_radiomics_features(roi_ct, roi_mask)
        haralick_feat = extract_haralick_features(roi_ct)
        zernike_feat = extract_zernike_features(roi_ct)
        tamura_feat = extract_tamura_features(roi_ct)
        transformer_feat = get_transformer_resnet_features(roi_ct)

        # FUSION
        final_feat = np.concatenate([
            radiomics_feat,
            haralick_feat,
            zernike_feat,
            tamura_feat,
            transformer_feat
        ])

        all_features.append(final_feat)
        all_labels.append(class_id)

        print("Final fused feature length:", len(final_feat))

    return np.array(all_features), np.array(all_labels)


def Preprocessing(DB):
    if DB != "DB2":
        return

    dcm_root = "Dataset/Dataset2/Lung_Dx-E0002"
    xml_root = "Dataset/Dataset2/Lung-PET-CT-Dx-Annotations-XML-Files-rev12222020/Annotation"

    all_features = []
    all_labels = []

    # Read top-level folders: A0170, B0012, E0002, G0012
    class_folders = [f for f in os.listdir(dcm_root) if f.startswith("Lung_Dx-")]

    for case in class_folders:
        case_path = os.path.join(dcm_root, case)

        # CLASS LABEL (A,B,E,G)
        class_id = case[8]  # 'A', 'B', 'E', 'G'
        xml_case_folder = os.path.join(xml_root, case[8:] + case[9:])  # A0170, B0012...

        print("\nProcessing case:", case, " → Class:", class_id)

        dcm_list = []
        xml_list = []

        # Walk through nested folders → collect DICOMs
        for root_dir, _, files in os.walk(case_path):
            for f in files:
                if f.lower().endswith(".dcm"):
                    full_dcm = os.path.join(root_dir, f)

                    ds = pydicom.dcmread(full_dcm)
                    uid = ds.SOPInstanceUID
                    xml_path = os.path.join(xml_case_folder, uid + ".xml")

                    if os.path.exists(xml_path):
                        dcm_list.append(full_dcm)
                        xml_list.append(xml_path)

        if not dcm_list:
            print("No matching XML annotations for:", case)
            continue

        print(f"Matched {len(dcm_list)} slices in case {case}")

        # Build 3D ROI volume
        roi_slices = []
        mask_slices = []

        for dcm_path, xml_path in zip(dcm_list, xml_list):
            roi, mask = get_roi_from_dcm_xml(dcm_path, xml_path)

            if roi is not None:
                roi_slices.append(roi)
                mask_slices.append(mask)

        if len(roi_slices) == 0:
            print("No ROI slices in this case!")
            continue

        roi_ct = np.stack(roi_slices)
        roi_mask = np.stack(mask_slices)

        print("ROI 3D shape:", roi_ct.shape)

        # --- APPLY ALL FEATURE EXTRACTIONS ---
        radiomics_feat = extract_radiomics_features(roi_ct, roi_mask)
        haralick_feat = extract_haralick_features(roi_ct)
        zernike_feat = extract_zernike_features(roi_ct)
        tamura_feat = extract_tamura_features(roi_ct)
        transformer_feat = get_transformer_resnet_features(roi_ct)

        # FUSION
        final_feat = np.concatenate([
            radiomics_feat,
            haralick_feat,
            zernike_feat,
            tamura_feat,
            transformer_feat
        ])

        all_features.append(final_feat)
        all_labels.append(class_id)

        print("Final fused feature length:", len(final_feat))

    return np.array(all_features), np.array(all_labels)





import SimpleITK as sitk
import numpy as np

# from Feature_Extraction.pre_trained_trans_resnet import get_transformer_resnet_features


def load_mhd_as_array(path):
    """
    Loads an .mhd file and returns both the SimpleITK image and numpy array.
    Array shape from SimpleITK is (Slices, H, W)
    """
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    return img, arr


def preprocess_ct_image(itk_img):
    """
    Apply Gaussian + Median filtering on the CT image (3D operations)
    """
    print("Applying Gaussian filter...")
    gauss_img = sitk.SmoothingRecursiveGaussian(itk_img, sigma=1.0)

    print("Applying Median filter...")
    med_img = sitk.Median(gauss_img, radius=[2, 2, 2])

    filtered_arr = sitk.GetArrayFromImage(med_img).astype(np.float32)  # (Slices, H, W)

    return med_img, filtered_arr


import numpy as np


def extract_roi_from_mask(ct_arr, mask_arr):


    assert ct_arr.shape == mask_arr.shape, "CT and mask shapes must match"

    mask_arr = (mask_arr > 0).astype(ct_arr.dtype)

    roi_ct = ct_arr * mask_arr

    return roi_ct, mask_arr


def Preprocessing(DB):
    if DB == "DB1":

        # 1) Get CT + mask file lists
        ct_filenames = glob("Dataset/Dataset1/subset0/subset0/*.mhd")
        ann_filenames = glob("Dataset/Dataset1/seg-lungs-LUNA16/seg-lungs-LUNA16/*.mhd")

        ct_filenames_base = {os.path.basename(fn).replace('.mhd', '') for fn in ct_filenames}
        ann_filenames_base = {os.path.basename(fn).replace('.mhd', '') for fn in ann_filenames}
        common_filenames = ct_filenames_base.intersection(ann_filenames_base)

        if not common_filenames:
            print("No matching filenames found between CT images and annotations.")
            return

        common_filenames = list(common_filenames)[:10]

        final_feat=[]
        labels_final =[]
        for common_filename in common_filenames:

            # 2) Match CT and annotation file
            ct_file = next(fn for fn in ct_filenames if common_filename in fn)
            ann_file = next(fn for fn in ann_filenames if common_filename in fn)

            print("\n====================================")
            print(f"Using CT file: {ct_file}")
            print(f"Using Mask file: {ann_file}")

            # 3) Load CT & Mask
            itk_ct, ct_arr = load_mhd_as_array(ct_file)
            _, mask_arr = load_mhd_as_array(ann_file)
            mask_arr = (mask_arr > 0).astype(np.uint8)

            # 4) Apply preprocessing filters (3D Gaussian + Median)
            _, filtered_ct_arr = preprocess_ct_image(itk_ct)

            # 5) ROI Extraction (3D Bounding Box)
            roi_ct, roi_mask = extract_roi_from_mask(filtered_ct_arr, mask_arr)

            unique_values = np.unique(roi_mask)
            label = 0 if (len(unique_values) == 1 and unique_values[0] == 0) else 1

            radiomics_feat = extract_radiomics_features(roi_ct,roi_mask)

            haralick_features = extract_haralick_features(roi_ct,roi_mask)

            zernike_feat = extract_zernike_features(roi_ct)

            transformer_resnet_features = get_transformer_resnet_features_volume(roi_ct)

            tamura_feat = extract_tamura_features(roi_ct)

            final_features = np.concatenate([radiomics_feat,haralick_features,zernike_feat,  tamura_feat, transformer_resnet_features]).astype(np.float32)

            final_feat.append(final_features)
            labels_final.append(label)

        feat = np.array(final_feat, dtype=np.float32)
        labels = np.array(labels_final, dtype=np.int64)
        os.makedirs("data_loader/DB1/",exist_ok=True)
        np.save("data_loader/DB1/features.npy",feat)
        np.save("data_loader/DB1/labels.npy",labels)

    if DB == "DB2":

        # 1) Get CT + mask file lists
        ct_filenames = glob("Dataset/Dataset2/subset0/subset0/*.mhd")
        ann_filenames = glob("Dataset/Dataset2/seg-lungs-LUNA16/seg-lungs-LUNA16/*.mhd")

        ct_filenames_base = {os.path.basename(fn).replace('.mhd', '') for fn in ct_filenames}
        ann_filenames_base = {os.path.basename(fn).replace('.mhd', '') for fn in ann_filenames}
        common_filenames = ct_filenames_base.intersection(ann_filenames_base)

        if not common_filenames:
            print("No matching filenames found between CT images and annotations.")
            return

        common_filenames = list(common_filenames)[:20]

        feat = []
        labels = []

        for common_filename in common_filenames:
            # 2) Match CT and annotation file
            ct_file = next(fn for fn in ct_filenames if common_filename in fn)
            ann_file = next(fn for fn in ann_filenames if common_filename in fn)

            print(f"Using CT file: {ct_file}")
            print(f"Using Annotation file: {ann_file}")

            # 3) Read as SimpleITK images
            itkimage = sitk.ReadImage(ct_file)  # CT
            itkannotation = sitk.ReadImage(ann_file)  # mask

            # 4) Filtering in SimpleITK space (3D)
            # After filtering:
            gauss_img = apply_gaussian_filter(itkimage, sigma=1.0)
            median_img = apply_median_filter(gauss_img, radius=1)

            # Cast mask to uint8 once
            itkannotation = sitk.Cast(itkannotation, sitk.sitkUInt8)

            # ROI in SimpleITK
            roi_img = ROI_Extraction(median_img, itkannotation)  # sitk.Image

            # Call radiomics with sitk images
            # radiomics_feat = Radiomics_Feature_Extractor_1(roi_img, itkannotation)

            # Only AFTER radiomics, convert to numpy for slice‑wise stuff
            roi_volume = sitk.GetArrayFromImage(roi_img)
            ann_scan = sitk.GetArrayFromImage(itkannotation)

            num_slices = roi_volume.shape[0]
            selected_indices = list(range(num_slices))

            # radiomics_feat = Radiomics_Feature_Extractor_1(roi_volume, ann_scan)

            for slice_index in selected_indices:
                slice_image = roi_volume[slice_index, :, :]  # ROI slice (CT)
                ann_slice = ann_scan[slice_index, :, :]  # mask slice

                # label: 0 if mask is all background, else 1
                unique_values = np.unique(ann_slice)
                label = 0 if (len(unique_values) == 1 and unique_values[0] == 0) else 1

                haralick_feat = Harlick_Features_1(slice_image)

                # Zernike (needs binary ROI mask)
                zernike_feat = zernike_features_from_roi(ann_slice)

                # Tamura
                tamura_feat = tamura_features(slice_image)

                slice_image = np.concatenate([tamura_feat, zernike_feat, haralick_feat])
                feat.append(slice_image)
                labels.append(label)

        featuress = np.array(feat)  # shape: (N_slices_total, H, W)
        labelss = np.array(labels)

        os.makedirs("data_loader/Dataset2/", exist_ok=True)
        np.save("data_loader/Dataset2/Features.npy", featuress)
        np.save("data_loader/Dataset2/Labels.npy", labelss)

        return featuress, labelss

    if DB=="DB3":
        import os
        import numpy as np
        import pydicom
        import xml.etree.ElementTree as ET
        from skimage.draw import polygon

        # --------------------------------------------------
        # PATHS
        # --------------------------------------------------
        DICOM_ROOT = "Dataset/Dataset3"
        XML_ROOT = "Dataset/Dataset3/LIDC-XML-only/tcia-lidc-xml"

        print("\n========== DATASET 3 (LIDC-IDRI) ==========")

        # --------------------------------------------------
        # 1) Collect ALL DICOM slices
        # --------------------------------------------------
        dcm_files = []
        for root, _, files in os.walk(DICOM_ROOT):
            for f in files:
                if f.lower().endswith(".dcm"):
                    dcm_files.append(os.path.join(root, f))

        print("Total DICOM slices:", len(dcm_files))
        dcm_files = dcm_files[:100]
        # --------------------------------------------------
        # 2) Parse XMLs ONCE → build SOP_UID → polygon list
        # --------------------------------------------------
        roi_dict = {}  # sop_uid -> list of polygons

        for root, _, files in os.walk(XML_ROOT):
            for f in files:
                if not f.endswith(".xml"):
                    continue

                xml_path = os.path.join(root, f)

                try:
                    tree = ET.parse(xml_path)
                    xml_root = tree.getroot()
                except:
                    continue

                # iterate over ROI elements ONLY
                for roi in xml_root.iter():
                    if not roi.tag.endswith("roi"):
                        continue

                    sop_uid = None
                    points = []

                    for child in roi:
                        # get SOP UID
                        if child.tag.endswith("imageSOP_UID") and child.text:
                            sop_uid = child.text.strip()

                        # get contour points
                        if child.tag.endswith("edgeMap"):
                            x = y = None
                            for e in child:
                                if e.tag.endswith("xCoord"):
                                    x = int(e.text)
                                if e.tag.endswith("yCoord"):
                                    y = int(e.text)
                            if x is not None and y is not None:
                                points.append((x, y))

                    if sop_uid and len(points) >= 3:
                        roi_dict.setdefault(sop_uid, []).append(points)

        print("Annotated slices (abnormal):", len(roi_dict))

        # --------------------------------------------------
        # 3) Mask creation function
        # --------------------------------------------------
        def create_mask_from_polygons(ct_shape, polygon_list):
            mask = np.zeros(ct_shape, dtype=np.uint8)

            for poly in polygon_list:
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                rr, cc = polygon(ys, xs, ct_shape)
                mask[rr, cc] = 1

            return mask

        # --------------------------------------------------
        # 4) Main loop → NORMAL / ABNORMAL
        # --------------------------------------------------
        labels_final = []
        final_feat =[]

        for dcm_path in dcm_files:
            try:
                ds = pydicom.dcmread(dcm_path)
                ct_img = ds.pixel_array.astype(np.float32)
                sop_uid = ds.SOPInstanceUID
            except:
                continue

            if sop_uid in roi_dict:
                label = 1  # abnormal
                mask = create_mask_from_polygons(ct_img.shape, roi_dict[sop_uid])
            else:
                label = 0  # normal
                mask = np.zeros_like(ct_img, dtype=np.uint8)

            radiomics_feat = extract_radiomics_features(ct_img, mask)

            haralick_features = extract_haralick_features(ct_img, mask)

            zernike_feat = extract_zernike_features(ct_img)

            transformer_resnet_features = get_transformer_resnet_features_volume(ct_img)

            tamura_feat = extract_tamura_features(ct_img)

            final_features = np.concatenate(
                [radiomics_feat, haralick_features, zernike_feat, tamura_feat, transformer_resnet_features]).astype(
                np.float32)

            final_feat.append(final_features)
            labels_final.append(label)

        feat = np.array(final_feat, dtype=np.float32)
        labels = np.array(labels_final, dtype=np.int64)
        os.makedirs("data_loader/DB3/", exist_ok=True)
        np.save("data_loader/DB3/features.npy", feat)
        np.save("data_loader/DB3/labels.npy", labels)