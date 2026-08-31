# %% [code] {"execution":{"iopub.status.busy":"2026-06-19T13:37:43.247361Z","iopub.execute_input":"2026-06-19T13:37:43.247696Z","iopub.status.idle":"2026-06-19T13:41:03.478506Z","shell.execute_reply.started":"2026-06-19T13:37:43.247668Z","shell.execute_reply":"2026-06-19T13:41:03.477555Z"},"jupyter":{"outputs_hidden":false}}
import os, glob, re
import numpy as np
import pandas as pd
import nibabel as nib
import pydicom
from scipy.ndimage import zoom
import matplotlib.pyplot as plt
# If SimpleITK is missing in Kaggle, run this once:
# !pip install SimpleITK -q

import SimpleITK as sitk
from scipy.ndimage import gaussian_filter, rotate, shift, zoom

TARGET_SHAPE = (64,64,64)

MRI_ROOT = "/kaggle/input/datasets/mnislamius/adnimripett/MRI"
PET_ROOT = "/kaggle/input/datasets/mnislamius/adnimripett/PET"


def extract_rid(path):
    m = re.search(r'\d{3}_S_\d{4}', path)
    return m.group(0) if m else None

def extract_visit_date(path):
    """
    Finds date from folder like:
    2006-02-21_10_04_18.0
    """
    m = re.search(r'\d{4}-\d{2}-\d{2}', path)
    return m.group(0) if m else None

def get_pet_visit_folder(dcm_path):
    """
    PET visit folder is the folder containing date-time.
    """
    parts = dcm_path.split(os.sep)
    for i, p in enumerate(parts):
        if re.match(r'\d{4}-\d{2}-\d{2}', p):
            return os.sep.join(parts[:i+1])
    return None

# ================= COLLECT MRI =================
def collect_mri():
    files = glob.glob(os.path.join(MRI_ROOT, "**", "*.nii*"), recursive=True)
    rows = []

    for f in files:
        rid = extract_rid(f)
        date = extract_visit_date(f)

        if rid and date:
            rows.append({
                "rid": rid,
                "mri_date": pd.to_datetime(date),
                "mri_path": f
            })

    return pd.DataFrame(rows).drop_duplicates(["rid", "mri_date"])

# ================= COLLECT PET =================
def collect_pet():
    dcm_files = glob.glob(os.path.join(PET_ROOT, "**", "*.dcm"), recursive=True)

    grouped = {}

    for f in dcm_files:
        rid = extract_rid(f)
        visit_folder = get_pet_visit_folder(f)

        if not rid or not visit_folder:
            continue

        date = extract_visit_date(visit_folder)
        if not date:
            continue

        key = (rid, pd.to_datetime(date), visit_folder)
        grouped.setdefault(key, []).append(f)

    rows = []
    for (rid, date, folder), files in grouped.items():
        rows.append({
            "rid": rid,
            "pet_date": date,
            "pet_folder": folder,
            "pet_paths": files
        })

    return pd.DataFrame(rows)

# ================= MATCH MRI AND PET VISITS =================
def build_dataset(max_gap_days=365):
    mri = collect_mri()
    pet = collect_pet()

    paired_rows = []

    for rid in sorted(set(mri["rid"]).intersection(set(pet["rid"]))):
        mri_g = mri[mri["rid"] == rid].sort_values("mri_date")
        pet_g = pet[pet["rid"] == rid].sort_values("pet_date")

        used_pet = set()

        for _, m in mri_g.iterrows():
            pet_g2 = pet_g.copy()
            pet_g2["gap"] = abs((pet_g2["pet_date"] - m["mri_date"]).dt.days)

            pet_g2 = pet_g2[pet_g2["gap"] <= max_gap_days]
            pet_g2 = pet_g2[~pet_g2.index.isin(used_pet)]

            if len(pet_g2) == 0:
                continue

            best = pet_g2.sort_values("gap").iloc[0]
            used_pet.add(best.name)

            paired_rows.append({
                "rid": rid,
                "visit_date": max(m["mri_date"], best["pet_date"]),
                "mri_date": m["mri_date"],
                "pet_date": best["pet_date"],
                "mri_path": m["mri_path"],
                "pet_paths": best["pet_paths"]
            })

    df = pd.DataFrame(paired_rows)
    df = df.sort_values(["rid", "visit_date"]).reset_index(drop=True)

    return df

df = build_dataset(max_gap_days=365)

print("Total paired visits:", len(df))
print(df.head())

# ================= PREPROCESSING CONFIG =================
TARGET_SHAPE = (64, 64, 64)
TARGET_SPACING = (2.0, 2.0, 2.0)   # mm spacing, keeps memory lower than 1mm
GAUSSIAN_SIGMA = 0.5


# ================= BASIC HELPERS =================
def sitk_to_numpy(img):
    """
    SimpleITK image shape: x, y, z
    NumPy output shape: z, y, x
    """
    return sitk.GetArrayFromImage(img).astype(np.float32)


def numpy_to_sitk(arr, reference_img=None):
    """
    NumPy input shape: z, y, x
    """
    img = sitk.GetImageFromArray(arr.astype(np.float32))

    if reference_img is not None:
        img.SetSpacing(reference_img.GetSpacing())
        img.SetOrigin(reference_img.GetOrigin())
        img.SetDirection(reference_img.GetDirection())

    return img


def robust_normalize_01(arr):
    """
    Intensity normalization to [0, 1].
    Better here because your decoders use Sigmoid().
    """
    arr = arr.astype(np.float32)

    mask = arr > 0

    if np.sum(mask) > 10:
        vals = arr[mask]
    else:
        vals = arr.reshape(-1)

    p1, p99 = np.percentile(vals, [1, 99])

    arr = np.clip(arr, p1, p99)
    arr = (arr - p1) / (p99 - p1 + 1e-8)

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0, 1)

    return arr.astype(np.float32)


def center_crop_or_pad(arr, target_shape=TARGET_SHAPE):
    """
    Crops or pads a 3D volume to target shape.
    Input/output shape: z, y, x
    """
    result = np.zeros(target_shape, dtype=np.float32)

    src_shape = arr.shape

    src_start = [
        max((src_shape[i] - target_shape[i]) // 2, 0)
        for i in range(3)
    ]

    src_end = [
        src_start[i] + min(src_shape[i], target_shape[i])
        for i in range(3)
    ]

    dst_start = [
        max((target_shape[i] - src_shape[i]) // 2, 0)
        for i in range(3)
    ]

    dst_end = [
        dst_start[i] + min(src_shape[i], target_shape[i])
        for i in range(3)
    ]

    result[
        dst_start[0]:dst_end[0],
        dst_start[1]:dst_end[1],
        dst_start[2]:dst_end[2]
    ] = arr[
        src_start[0]:src_end[0],
        src_start[1]:src_end[1],
        src_start[2]:src_end[2]
    ]

    return result


# ================= MRI LOADING =================
def read_mri_sitk(path):
    img = sitk.ReadImage(path)
    img = sitk.Cast(img, sitk.sitkFloat32)
    return img


# ================= PET DICOM LOADING =================
def read_pet_dicom_sitk(paths):
    """
    Reads PET DICOM slices and returns SimpleITK image.
    Uses pydicom manually because your PET paths are already grouped.
    """
    dicoms = []

    for f in paths:
        try:
            d = pydicom.dcmread(f)
            dicoms.append(d)
        except Exception:
            continue

    if len(dicoms) == 0:
        return None

    def sort_key(d):
        if hasattr(d, "InstanceNumber"):
            return int(d.InstanceNumber)
        elif hasattr(d, "SliceLocation"):
            return float(d.SliceLocation)
        else:
            return 0

    dicoms.sort(key=sort_key)

    slices = []

    for d in dicoms:
        arr = d.pixel_array.astype(np.float32)

        slope = float(getattr(d, "RescaleSlope", 1.0))
        intercept = float(getattr(d, "RescaleIntercept", 0.0))

        arr = arr * slope + intercept
        slices.append(arr)

    vol = np.stack(slices, axis=0)  # z, y, x

    img = sitk.GetImageFromArray(vol.astype(np.float32))

    # set spacing if available
    try:
        px_spacing = dicoms[0].PixelSpacing
        sx = float(px_spacing[1])
        sy = float(px_spacing[0])

        if hasattr(dicoms[0], "SpacingBetweenSlices"):
            sz = float(dicoms[0].SpacingBetweenSlices)
        elif hasattr(dicoms[0], "SliceThickness"):
            sz = float(dicoms[0].SliceThickness)
        else:
            sz = 1.0

        img.SetSpacing((sx, sy, sz))
    except Exception:
        img.SetSpacing((1.0, 1.0, 1.0))

    return img


# ================= SKULL STRIPPING =================
def skull_strip_mri(img):
    """
    Simple Otsu-based skull stripping.
    For publication-level work, HD-BET/SynthStrip/FSL BET is better.
    """
    try:
        img_norm = sitk.RescaleIntensity(img, 0, 1)

        mask = sitk.OtsuThreshold(img_norm, 0, 1, 200)

        cc = sitk.ConnectedComponent(mask)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(cc)

        labels = list(stats.GetLabels())

        if len(labels) > 0:
            largest_label = max(labels, key=lambda l: stats.GetPhysicalSize(l))

            mask = sitk.BinaryThreshold(
                cc,
                lowerThreshold=largest_label,
                upperThreshold=largest_label,
                insideValue=1,
                outsideValue=0
            )

        mask = sitk.BinaryMorphologicalClosing(mask, [3, 3, 3])
        mask = sitk.BinaryFillhole(mask)

        stripped = sitk.Mask(img, mask)

        return stripped, mask

    except Exception as e:
        print("Skull stripping failed:", e)

        arr = sitk_to_numpy(img)
        mask_arr = (arr > np.percentile(arr, 20)).astype(np.uint8)

        mask = numpy_to_sitk(mask_arr, reference_img=img)
        stripped = sitk.Mask(img, mask)

        return stripped, mask


# ================= RESAMPLING =================
def resample_to_spacing(img, new_spacing=TARGET_SPACING, interpolator=sitk.sitkLinear):
    """
    Physical resampling before resizing.
    """
    original_spacing = img.GetSpacing()
    original_size = img.GetSize()

    new_size = [
        int(round(original_size[i] * original_spacing[i] / new_spacing[i]))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(0)

    return resampler.Execute(img)


# ================= SPATIAL REGISTRATION =================
def register_pet_to_mri(pet_img, mri_img):
    """
    Registers PET image to MRI space using affine registration.
    """
    try:
        initial_transform = sitk.CenteredTransformInitializer(
            mri_img,
            pet_img,
            sitk.AffineTransform(3),
            sitk.CenteredTransformInitializerFilter.GEOMETRY
        )

        registration = sitk.ImageRegistrationMethod()

        registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        registration.SetMetricSamplingStrategy(registration.RANDOM)
        registration.SetMetricSamplingPercentage(0.01)

        registration.SetInterpolator(sitk.sitkLinear)

        registration.SetOptimizerAsGradientDescent(
            learningRate=1.0,
            numberOfIterations=80,
            convergenceMinimumValue=1e-6,
            convergenceWindowSize=10
        )

        registration.SetOptimizerScalesFromPhysicalShift()

        registration.SetShrinkFactorsPerLevel([4, 2, 1])
        registration.SetSmoothingSigmasPerLevel([2, 1, 0])
        registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

        registration.SetInitialTransform(initial_transform, inPlace=False)

        final_transform = registration.Execute(mri_img, pet_img)

        pet_registered = sitk.Resample(
            pet_img,
            mri_img,
            final_transform,
            sitk.sitkLinear,
            0.0,
            pet_img.GetPixelID()
        )

        return pet_registered

    except Exception as e:
        print("PET-to-MRI registration failed. Using simple resampling only:", e)

        pet_resampled = sitk.Resample(
            pet_img,
            mri_img,
            sitk.Transform(),
            sitk.sitkLinear,
            0.0,
            pet_img.GetPixelID()
        )

        return pet_resampled


# ================= FINAL MRI-PET PREPROCESSING =================
def preprocess_mri_pet_pair(mri_path, pet_paths):
    """
    Full preprocessing:
    1. MRI loading
    2. PET loading
    3. MRI skull stripping
    4. PET-to-MRI spatial registration
    5. MRI brain mask applied to both MRI and PET
    6. Physical resampling
    7. Resize/crop/pad to TARGET_SHAPE
    8. Intensity normalization
    9. Gaussian smoothing
    """

    try:
        # ---------- MRI ----------
        mri_img = read_mri_sitk(mri_path)

        # skull stripping
        mri_img, brain_mask = skull_strip_mri(mri_img)

        # ---------- PET ----------
        pet_img = read_pet_dicom_sitk(pet_paths)

        if pet_img is None:
            raise ValueError("No valid PET DICOM files found.")

        # spatial registration: PET -> MRI
        pet_img = register_pet_to_mri(pet_img, mri_img)

        # apply MRI brain mask to PET also
        pet_img = sitk.Mask(pet_img, brain_mask)

        # ---------- resampling ----------
        mri_img = resample_to_spacing(
            mri_img,
            TARGET_SPACING,
            interpolator=sitk.sitkLinear
        )

        pet_img = resample_to_spacing(
            pet_img,
            TARGET_SPACING,
            interpolator=sitk.sitkLinear
        )

        # ---------- to numpy ----------
        mri_arr = sitk_to_numpy(mri_img)
        pet_arr = sitk_to_numpy(pet_img)

        # ---------- resize / crop / pad ----------
        mri_arr = center_crop_or_pad(mri_arr, TARGET_SHAPE)
        pet_arr = center_crop_or_pad(pet_arr, TARGET_SHAPE)

        # ---------- intensity normalization ----------
        mri_arr = robust_normalize_01(mri_arr)
        pet_arr = robust_normalize_01(pet_arr)

        # ---------- gaussian smoothing ----------
        mri_arr = gaussian_filter(mri_arr, sigma=GAUSSIAN_SIGMA)
        pet_arr = gaussian_filter(pet_arr, sigma=GAUSSIAN_SIGMA)

        mri_arr = np.clip(mri_arr, 0, 1).astype(np.float32)
        pet_arr = np.clip(pet_arr, 0, 1).astype(np.float32)

        return mri_arr, pet_arr

    except Exception as e:
        print("MRI-PET preprocessing error:", e)

        return (
            np.zeros(TARGET_SHAPE, dtype=np.float32),
            np.zeros(TARGET_SHAPE, dtype=np.float32)
        )


def preprocess_mri(path):
    """
    Kept for compatibility with old visualization code.
    Uses MRI-only preprocessing.
    """
    try:
        img = read_mri_sitk(path)
        img, _ = skull_strip_mri(img)
        img = resample_to_spacing(img, TARGET_SPACING)

        arr = sitk_to_numpy(img)
        arr = center_crop_or_pad(arr, TARGET_SHAPE)
        arr = robust_normalize_01(arr)
        arr = gaussian_filter(arr, sigma=GAUSSIAN_SIGMA)

        return np.clip(arr, 0, 1).astype(np.float32)

    except Exception as e:
        print("MRI error:", e)
        return np.zeros(TARGET_SHAPE, np.float32)


def preprocess_pet(paths):
    """
    Kept for compatibility with old visualization code.
    PET-only version without MRI registration.
    Main dataset should use preprocess_mri_pet_pair().
    """
    try:
        img = read_pet_dicom_sitk(paths)

        if img is None:
            return np.zeros(TARGET_SHAPE, np.float32)

        img = resample_to_spacing(img, TARGET_SPACING)

        arr = sitk_to_numpy(img)
        arr = center_crop_or_pad(arr, TARGET_SHAPE)
        arr = robust_normalize_01(arr)
        arr = gaussian_filter(arr, sigma=GAUSSIAN_SIGMA)

        return np.clip(arr, 0, 1).astype(np.float32)

    except Exception as e:
        print("PET error:", e)
        return np.zeros(TARGET_SHAPE, np.float32)






# ================= BUILD TEMPORAL SEQUENCES =================
def build_sequences(df, max_visits=4):
    sequences = []

    for rid, group in df.groupby("rid"):
        group = group.sort_values("visit_date")

        visits = group.to_dict("records")

        # take latest 4 visits
        visits = visits[-max_visits:]

        # pad missing old visits at beginning
        while len(visits) < max_visits:
            visits.insert(0, None)

        sequences.append({
            "rid": rid,
            "visits": visits
        })

    return sequences

sequences = build_sequences(df)

print("Total patients:", len(sequences))

# ================= VISUALIZATION =================
def visualize(seq):
    fig, ax = plt.subplots(2, 4, figsize=(16, 6))
    labels = ["t24", "t18", "t12", "t0"]

    print("Patient:", seq["rid"])

    for i, visit in enumerate(seq["visits"]):

        if visit is None:
            ax[0, i].set_title(f"{labels[i]} MRI missing")
            ax[1, i].set_title(f"{labels[i]} PET missing")
            ax[0, i].axis("off")
            ax[1, i].axis("off")
            continue

        mri = preprocess_mri(visit["mri_path"])
        pet = preprocess_pet(visit["pet_paths"])

        ax[0, i].imshow(mri[:, :, 32], cmap="gray")
        ax[1, i].imshow(pet[:, :, 32], cmap="gray")

        ax[0, i].set_title(
            f"{labels[i]} MRI\n{visit['mri_date'].date()}"
        )
        ax[1, i].set_title(
            f"{labels[i]} PET\n{visit['pet_date'].date()}"
        )

        ax[0, i].axis("off")
        ax[1, i].axis("off")

        print(
            labels[i],
            "MRI:", visit["mri_date"].date(),
            "| PET:", visit["pet_date"].date()
        )

    plt.tight_layout()
    plt.show()

visualize(sequences[10])

# %% [code] {"execution":{"iopub.status.busy":"2026-06-19T13:41:03.480330Z","iopub.execute_input":"2026-06-19T13:41:03.480617Z","iopub.status.idle":"2026-06-19T13:41:45.287861Z","shell.execute_reply.started":"2026-06-19T13:41:03.480594Z","shell.execute_reply":"2026-06-19T13:41:45.286402Z"},"jupyter":{"outputs_hidden":false}}
# Build paired MRI-PET visits
df = build_dataset(max_gap_days=365)

print("Total paired visits before filtering:", len(df))
print("Patients before filtering:", df["rid"].nunique())

# Keep only patients with at least 4 paired visits
valid_rids = (
    df.groupby("rid")
      .size()
      .loc[lambda x: x >= 4]
      .index
)

df_4visits = df[df["rid"].isin(valid_rids)].copy()

print("Total paired visits after filtering:", len(df_4visits))
print("Patients with 4 MRI-PET visits:", df_4visits["rid"].nunique())

# Now build sequences without missing visits
def build_complete_sequences(df, max_visits=4):
    sequences = []

    for rid, group in df.groupby("rid"):
        group = group.sort_values("visit_date")

        # take latest 4 paired visits only
        visits = group.to_dict("records")[-max_visits:]

        # no missing allowed
        if len(visits) == max_visits:
            sequences.append({
                "rid": rid,
                "visits": visits
            })

    return sequences

sequences_4visits = build_complete_sequences(df_4visits, max_visits=4)

print("Final patients:", len(sequences_4visits))

# %% [code] {"execution":{"iopub.status.busy":"2026-06-19T13:41:45.289177Z","iopub.execute_input":"2026-06-19T13:41:45.289564Z","iopub.status.idle":"2026-06-19T13:41:45.301020Z","shell.execute_reply.started":"2026-06-19T13:41:45.289534Z","shell.execute_reply":"2026-06-19T13:41:45.300032Z"},"jupyter":{"outputs_hidden":false}}
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
import pydicom
import SimpleITK as sitk


# ================= DISPLAY HELPERS =================
def normalize_for_display(arr):
    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr)

    if arr.max() == arr.min():
        return np.zeros_like(arr)

    p1, p99 = np.percentile(arr, [1, 99])
    arr = np.clip(arr, p1, p99)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return arr


def load_raw_mri_for_display(path):
    """
    Raw MRI using nibabel only for visualization.
    Output shape: x,y,z or similar depending on file.
    """
    img = nib.load(path).get_fdata().astype(np.float32)
    img = normalize_for_display(img)
    return img


def load_raw_pet_for_display(paths):
    """
    Raw PET stacked from DICOM slices.
    Output shape: z,y,x
    """
    dicoms = []

    for f in paths:
        try:
            d = pydicom.dcmread(f)
            dicoms.append(d)
        except:
            continue

    if len(dicoms) == 0:
        return np.zeros((64, 64, 64), dtype=np.float32)

    def sort_key(d):
        if hasattr(d, "InstanceNumber"):
            return int(d.InstanceNumber)
        elif hasattr(d, "SliceLocation"):
            return float(d.SliceLocation)
        else:
            return 0

    dicoms.sort(key=sort_key)

    slices = []
    for d in dicoms:
        arr = d.pixel_array.astype(np.float32)
        slope = float(getattr(d, "RescaleSlope", 1.0))
        intercept = float(getattr(d, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        slices.append(arr)

    vol = np.stack(slices, axis=0)  # z,y,x
    vol = normalize_for_display(vol)
    return vol


def get_middle_slice(arr):
    """
    Returns a middle slice for display.
    Handles both x,y,z and z,y,x style volumes.
    """
    if arr.ndim != 3:
        return arr

    # use last axis as slice axis for MRI-like x,y,z
    # but if z,y,x style, this is still okay for display
    return arr[:, :, arr.shape[2] // 2]

# %% [code] {"execution":{"iopub.status.busy":"2026-06-19T13:41:45.301996Z","iopub.execute_input":"2026-06-19T13:41:45.302302Z","iopub.status.idle":"2026-06-19T13:41:45.321255Z","shell.execute_reply.started":"2026-06-19T13:41:45.302254Z","shell.execute_reply":"2026-06-19T13:41:45.320473Z"},"jupyter":{"outputs_hidden":false}}
def visualize_before_after_visit(mri_path, pet_paths, visit_name="t0"):
    """
    Shows:
    Raw MRI | Processed MRI
    Raw PET | Processed PET
    """

    # -------- raw --------
    raw_mri = load_raw_mri_for_display(mri_path)
    raw_pet = load_raw_pet_for_display(pet_paths)

    # raw display slices
    raw_mri_slice = get_middle_slice(raw_mri)
    raw_pet_slice = get_middle_slice(raw_pet)

    # -------- processed --------
    proc_mri, proc_pet = preprocess_mri_pet_pair(mri_path, pet_paths)

    proc_mri_slice = proc_mri[:, :, proc_mri.shape[2] // 2]
    proc_pet_slice = proc_pet[:, :, proc_pet.shape[2] // 2]

    # -------- plot --------
    fig, ax = plt.subplots(2, 2, figsize=(10, 10))

    ax[0, 0].imshow(raw_mri_slice, cmap="gray")
    ax[0, 0].set_title(f"{visit_name} MRI - BEFORE")
    ax[0, 0].axis("off")

    ax[0, 1].imshow(proc_mri_slice, cmap="gray")
    ax[0, 1].set_title(f"{visit_name} MRI - AFTER")
    ax[0, 1].axis("off")

    ax[1, 0].imshow(raw_pet_slice, cmap="hot")
    ax[1, 0].set_title(f"{visit_name} PET - BEFORE")
    ax[1, 0].axis("off")

    ax[1, 1].imshow(proc_pet_slice, cmap="hot")
    ax[1, 1].set_title(f"{visit_name} PET - AFTER")
    ax[1, 1].axis("off")

    plt.tight_layout()
    plt.show()

# %% [code] {"execution":{"iopub.status.busy":"2026-06-19T13:41:45.323969Z","iopub.execute_input":"2026-06-19T13:41:45.324307Z","execution_failed":"2026-06-19T14:31:58.808Z"},"jupyter":{"outputs_hidden":false}}
def extract_group_from_path(path):
    if "/PMCI/" in path:
        return "PMCI"
    elif "/SMCI/" in path:
        return "SMCI"
    else:
        return "Unknown"


def sequences_to_dataframe(sequences):
    rows = []
    labels = ["t24", "t18", "t12", "t0"]

    for seq in sequences:
        row = {"rid": seq["rid"]}

        first_valid_visit = seq["visits"][0]
        row["group"] = extract_group_from_path(first_valid_visit["mri_path"])

        for label, visit in zip(labels, seq["visits"]):
            row[f"{label}_mri_path"] = visit["mri_path"]
            row[f"{label}_pet_paths"] = visit["pet_paths"]
            row[f"{label}_mri_date"] = visit["mri_date"]
            row[f"{label}_pet_date"] = visit["pet_date"]
            row[f"{label}_pet_slices"] = len(visit["pet_paths"])

        rows.append(row)

    return pd.DataFrame(rows)


paired_df = sequences_to_dataframe(sequences_4visits)



def extract_group_from_path(path):
    path = str(path)

    if "/PMCI/" in path:
        return "PMCI"
    elif "/SMCI/" in path:
        return "SMCI"
    else:
        return "Unknown"


paired_df["group"] = paired_df["t0_mri_path"].apply(extract_group_from_path)

print(paired_df["group"].value_counts())
print(paired_df.columns)


print(paired_df.shape)
paired_df.head()


PREPROC_DIR = "/kaggle/working/preprocessed_mri_pet"
os.makedirs(PREPROC_DIR, exist_ok=True)

def save_preprocessed_dataset(paired_df):
    rows = []

    for idx, row in paired_df.iterrows():
        new_row = {
            "rid": row["rid"],
            "group": row["group"]
        }

        print(f"Preprocessing patient {idx+1}/{len(paired_df)}: {row['rid']}")

        for tp in ["t24", "t18", "t12", "t0"]:
            mri_path = row[f"{tp}_mri_path"]
            pet_paths = row[f"{tp}_pet_paths"]

            mri, pet = preprocess_mri_pet_pair(mri_path, pet_paths)

            mri_save_path = os.path.join(PREPROC_DIR, f"{row['rid']}_{tp}_mri.npy")
            pet_save_path = os.path.join(PREPROC_DIR, f"{row['rid']}_{tp}_pet.npy")

            np.save(mri_save_path, mri.astype(np.float32))
            np.save(pet_save_path, pet.astype(np.float32))

            new_row[f"{tp}_mri_npy"] = mri_save_path
            new_row[f"{tp}_pet_npy"] = pet_save_path

        rows.append(new_row)

    cached_df = pd.DataFrame(rows)
    cached_df.to_csv(os.path.join(PREPROC_DIR, "cached_paired_df.csv"), index=False)

    return cached_df


cached_df = save_preprocessed_dataset(paired_df)
print(cached_df.head())

# %% [code] {"execution":{"execution_failed":"2026-06-19T14:31:58.808Z"},"jupyter":{"outputs_hidden":false}}
sample_patient = paired_df.iloc[0]

for tp in ["t24", "t18", "t12", "t0"]:
    visualize_before_after_visit(
        sample_patient[f"{tp}_mri_path"],
        sample_patient[f"{tp}_pet_paths"],
        visit_name=tp
    )

# %% [code] {"jupyter":{"outputs_hidden":false}}


# %% [code] {"execution":{"execution_failed":"2026-06-19T14:31:58.809Z"},"jupyter":{"outputs_hidden":false}}
# ============================================================
# SSL-TRANSFERRED TEMPORAL VAE GENERATOR
# Input: t24,t18,t12 MRI/PET
# Output: predicted t0 MRI/PET
# ============================================================

import os, glob, re, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import pydicom
from scipy.ndimage import zoom, rotate
import matplotlib.pyplot as plt
ENC_CHANNELS = 32



class SSLTemporalResidualVAEGenerator(nn.Module):
    def __init__(self, ssl_mri_encoder, ssl_pet_encoder, delta_scale=0.25):
        super().__init__()

        self.mri_encoder = ssl_mri_encoder
        self.pet_encoder = ssl_pet_encoder

        self.delta_scale = delta_scale

        feature_dim = ENC_CHANNELS * 8 * 8 * 8

        self.mri_temporal_weights = nn.Parameter(torch.ones(3))
        self.pet_temporal_weights = nn.Parameter(torch.ones(3))

        self.fc_mu_mri = nn.Linear(feature_dim, Z_DIM)
        self.fc_logvar_mri = nn.Linear(feature_dim, Z_DIM)

        self.fc_mu_pet = nn.Linear(feature_dim, Z_DIM)
        self.fc_logvar_pet = nn.Linear(feature_dim, Z_DIM)

        # Decode feature map directly, not latent vector
        self.decoder_mri = SmoothDeltaDecoder3D(ENC_CHANNELS)
        self.decoder_pet = SmoothDeltaDecoder3D(ENC_CHANNELS)

    def set_encoder_trainable(self, trainable=True):
        for p in self.mri_encoder.parameters():
            p.requires_grad = trainable

        for p in self.pet_encoder.parameters():
            p.requires_grad = trainable

    def encode_past_temporal_features(self, encoder, seq, temporal_weights):
        B, T, C, D, H, W = seq[:, :3].shape

        x = seq[:, :3].reshape(B * 3, C, D, H, W)

        feat_flat = encoder(x)

        _, C2, D2, H2, W2 = feat_flat.shape

        feat = feat_flat.view(B, 3, C2, D2, H2, W2)

        weights = F.softmax(temporal_weights, dim=0)
        weights = weights.view(1, 3, 1, 1, 1, 1)

        feat = (feat * weights).sum(dim=1)

        return feat

    def forward(self, mri_seq, pet_seq):
        fm_mri = self.encode_past_temporal_features(
            self.mri_encoder,
            mri_seq,
            self.mri_temporal_weights
        )

        fm_pet = self.encode_past_temporal_features(
            self.pet_encoder,
            pet_seq,
            self.pet_temporal_weights
        )

        # KL regularization only
        mri_flat = fm_mri.flatten(start_dim=1)
        mu_mri = self.fc_mu_mri(mri_flat)
        logvar_mri = torch.clamp(self.fc_logvar_mri(mri_flat), min=-6.0, max=2.0)

        pet_flat = fm_pet.flatten(start_dim=1)
        mu_pet = self.fc_mu_pet(pet_flat)
        logvar_pet = torch.clamp(self.fc_logvar_pet(pet_flat), min=-6.0, max=2.0)

        # Latest past image = t12
        base_mri = mri_seq[:, 2]
        base_pet = pet_seq[:, 2]

        # Predict future change
        delta_mri = self.decoder_mri(fm_mri)
        delta_pet = self.decoder_pet(fm_pet)

        pred_mri_t0 = torch.clamp(base_mri + self.delta_scale * delta_mri, 0, 1)
        pred_pet_t0 = torch.clamp(base_pet + self.delta_scale * delta_pet, 0, 1)

        return pred_mri_t0, pred_pet_t0, mu_mri, logvar_mri, mu_pet, logvar_pet

# %% [code] {"execution":{"execution_failed":"2026-06-19T14:31:58.809Z"},"jupyter":{"outputs_hidden":false}}
class SmoothFeatureMapDecoder3D(nn.Module):
    def __init__(self, in_channels=ENC_CHANNELS):
        super().__init__()

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.InstanceNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.InstanceNorm3d(16),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(16, 8, kernel_size=3, padding=1),
            nn.InstanceNorm3d(8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(8, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(x)

# %% [code] {"jupyter":{"outputs_hidden":false}}
class SmoothDeltaDecoder3D(nn.Module):
    def __init__(self, in_channels=ENC_CHANNELS):
        super().__init__()

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.InstanceNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.InstanceNorm3d(16),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(16, 8, kernel_size=3, padding=1),
            nn.InstanceNorm3d(8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(8, 1, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.decoder(x)

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# LOSSES
# ============================================================




def gradient_loss_3d(pred, target):
    dx_pred = torch.abs(pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :])
    dx_true = torch.abs(target[:, :, 1:, :, :] - target[:, :, :-1, :, :])

    dy_pred = torch.abs(pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :])
    dy_true = torch.abs(target[:, :, :, 1:, :] - target[:, :, :, :-1, :])

    dz_pred = torch.abs(pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1])
    dz_true = torch.abs(target[:, :, :, :, 1:] - target[:, :, :, :, :-1])

    return (
        F.l1_loss(dx_pred, dx_true)
        + F.l1_loss(dy_pred, dy_true)
        + F.l1_loss(dz_pred, dz_true)
    )


def kld_loss_function(mu, logvar):
    return -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )


def ssl_feature_loss(teacher_encoder, pred, target):
    """
    Frozen SSL teacher checks whether generated t0 and real t0
    are close in learned brain-feature space.
    """

    pred_feat = teacher_encoder(pred)

    with torch.no_grad():
        target_feat = teacher_encoder(target)

    return F.l1_loss(pred_feat, target_feat)


def generator_reconstruction_loss(
    pred_mri,
    pred_pet,
    real_mri,
    real_pet,
    mu_mri,
    logvar_mri,
    mu_pet,
    logvar_pet,
    ssl_mri_teacher,
    ssl_pet_teacher,
    base_mri=None,
    base_pet=None
):
    # -------------------------
    # Pixel loss
    # -------------------------
    mri_l1 = F.l1_loss(pred_mri, real_mri)
    pet_l1 = F.l1_loss(pred_pet, real_pet)

    mri_mse = F.mse_loss(pred_mri, real_mri)
    pet_mse = F.mse_loss(pred_pet, real_pet)

    pixel_loss = (
        mri_l1
        + pet_l1
        + 0.5 * (mri_mse + pet_mse)
    )

    # -------------------------
    # Gradient/structure loss
    # -------------------------
    grad_loss = (
        gradient_loss_3d(pred_mri, real_mri)
        + gradient_loss_3d(pred_pet, real_pet)
    )

    # -------------------------
    # SSL feature loss
    # -------------------------
    feature_loss = (
        ssl_feature_loss(ssl_mri_teacher, pred_mri, real_mri)
        + ssl_feature_loss(ssl_pet_teacher, pred_pet, real_pet)
    )

    # -------------------------
    # KL loss
    # -------------------------
    kld_loss = (
        kld_loss_function(mu_mri, logvar_mri)
        + kld_loss_function(mu_pet, logvar_pet)
    )

    # -------------------------
    # Delta loss
    # Forces model to learn t12 -> t0 change
    # -------------------------
    if base_mri is not None and base_pet is not None:
        real_delta_mri = real_mri - base_mri
        real_delta_pet = real_pet - base_pet

        pred_delta_mri = pred_mri - base_mri
        pred_delta_pet = pred_pet - base_pet

        delta_loss = (
            F.l1_loss(pred_delta_mri, real_delta_mri)
            + F.l1_loss(pred_delta_pet, real_delta_pet)
        )
    else:
        delta_loss = torch.tensor(0.0, device=pred_mri.device)

    total = (
        LAMBDA_PIXEL * pixel_loss
        + LAMBDA_GRAD * grad_loss
        + LAMBDA_SSL_FEATURE * feature_loss
        + LAMBDA_DELTA * delta_loss
        + BETA_KL_FUTURE * kld_loss
    )

    return total, pixel_loss, grad_loss, feature_loss, kld_loss

# %% [code] {"jupyter":{"outputs_hidden":false}}
def train_future_t0_predictor(model, train_dataset, val_dataset=None, epochs=80):
    optimizer = Adam(model.parameters(), lr=LR)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0
        )

    model.train()

    for epoch in range(epochs):
        model.train()

        epoch_total = 0
        epoch_rec = 0
        epoch_kld = 0
        epoch_mri_rec = 0
        epoch_pet_rec = 0

        for mri_seq, pet_seq, labels in train_loader:
            mri_seq = mri_seq.to(device)
            pet_seq = pet_seq.to(device)

            # Real future t0 targets
            real_mri_t0 = mri_seq[:, -1]
            real_pet_t0 = pet_seq[:, -1]

            pred_mri_t0, pred_pet_t0, mu_mri, logvar_mri, mu_pet, logvar_pet = model(
                mri_seq,
                pet_seq
            )

            loss, rec_loss, kld_loss, mri_rec_loss, pet_rec_loss = future_prediction_loss(
                pred_mri_t0,
                pred_pet_t0,
                real_mri_t0,
                real_pet_t0,
                mu_mri,
                logvar_mri,
                mu_pet,
                logvar_pet,
                beta_kl=BETA_KL
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = mri_seq.size(0)

            epoch_total += loss.item() * bs
            epoch_rec += rec_loss.item() * bs
            epoch_kld += kld_loss.item() * bs
            epoch_mri_rec += mri_rec_loss.item() * bs
            epoch_pet_rec += pet_rec_loss.item() * bs

            del (
                mri_seq,
                pet_seq,
                real_mri_t0,
                real_pet_t0,
                pred_mri_t0,
                pred_pet_t0,
                mu_mri,
                logvar_mri,
                mu_pet,
                logvar_pet,
                loss
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        n = len(train_dataset)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Total: {epoch_total/n:.4f} | "
            f"Rec: {epoch_rec/n:.4f} | "
            f"KLD: {epoch_kld/n:.4f} | "
            f"MRI Rec: {epoch_mri_rec/n:.4f} | "
            f"PET Rec: {epoch_pet_rec/n:.4f}"
        )

        if val_dataset is not None:
            val_metrics = evaluate_future_t0_predictor(model, val_loader)
            print(
                f"Validation | "
                f"Total: {val_metrics['total_loss']:.4f} | "
                f"Rec: {val_metrics['rec_loss']:.4f} | "
                f"MRI Rec: {val_metrics['mri_rec_loss']:.4f} | "
                f"PET Rec: {val_metrics['pet_rec_loss']:.4f}"
            )

    return model

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# SSL + TEMPORAL VAE-GAN TRAINING
# ============================================================

def evaluate_generator(
    generator,
    val_dataset,
    ssl_mri_teacher,
    ssl_pet_teacher
):
    generator.eval()

    loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    total_sum = 0
    pixel_sum = 0
    feature_sum = 0
    n = 0

    with torch.no_grad():
        for mri_seq, pet_seq, label in loader:
            mri_seq = mri_seq.to(device)
            pet_seq = pet_seq.to(device)

            real_mri_t0 = mri_seq[:, -1]
            real_pet_t0 = pet_seq[:, -1]

            pred_mri_t0, pred_pet_t0, mu_mri, logvar_mri, mu_pet, logvar_pet = generator(
                mri_seq,
                pet_seq
            )

            base_mri_t12 = mri_seq[:, 2]
            base_pet_t12 = pet_seq[:, 2]
            
            loss, pixel_loss, grad_loss, feature_loss, kld_loss = generator_reconstruction_loss(
                pred_mri_t0,
                pred_pet_t0,
                real_mri_t0,
                real_pet_t0,
                mu_mri,
                logvar_mri,
                mu_pet,
                logvar_pet,
                ssl_mri_teacher,
                ssl_pet_teacher,
                base_mri=base_mri_t12,
                base_pet=base_pet_t12
            )

            total_sum += loss.item()
            pixel_sum += pixel_loss.item()
            feature_sum += feature_loss.item()
            n += 1

    return {
        "total_loss": total_sum / n,
        "pixel_loss": pixel_sum / n,
        "feature_loss": feature_sum / n
    }


def build_generator_optimizer(generator, encoder_lr=1e-5, new_lr=1e-4):
    encoder_params = (
        list(generator.mri_encoder.parameters())
        + list(generator.pet_encoder.parameters())
    )

    encoder_ids = set(id(p) for p in encoder_params)

    new_params = [
        p for p in generator.parameters()
        if id(p) not in encoder_ids and p.requires_grad
    ]

    trainable_encoder_params = [
        p for p in encoder_params
        if p.requires_grad
    ]

    param_groups = []

    if len(trainable_encoder_params) > 0:
        param_groups.append({
            "params": trainable_encoder_params,
            "lr": encoder_lr
        })

    param_groups.append({
        "params": new_params,
        "lr": new_lr
    })

    return torch.optim.AdamW(param_groups, weight_decay=1e-4)


def train_ssl_temporal_vaegan(
    generator,
    d_mri,
    d_pet,
    train_dataset,
    val_dataset,
    ssl_mri_teacher,
    ssl_pet_teacher,
    epochs=120,
    freeze_epochs=999,
    gan_start_epoch=50
):
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    bce_logits = nn.BCEWithLogitsLoss()

    # Phase 1: freeze SSL encoders
    generator.set_encoder_trainable(False)

    optimizer_G = build_generator_optimizer(
        generator,
        encoder_lr=0.0,
        new_lr=1e-4
    )

    optimizer_D_mri = torch.optim.AdamW(
        d_mri.parameters(),
        lr=LR_D,
        weight_decay=1e-4
    )

    optimizer_D_pet = torch.optim.AdamW(
        d_pet.parameters(),
        lr=LR_D,
        weight_decay=1e-4
    )

    SAVE_DIR = "/kaggle/working/ssl_temporal_vaegan_t0_outputs"
    os.makedirs(SAVE_DIR, exist_ok=True)

    best_path = os.path.join(SAVE_DIR, "best_ssl_temporal_vaegan_t0.pth")
    best_val_loss = float("inf")

    for epoch in range(epochs):
        
        use_gan = (epoch + 1) >= gan_start_epoch
        if epoch == freeze_epochs:
            print("\nUnfreezing SSL encoders for slow fine-tuning...\n")

            generator.set_encoder_trainable(True)

            optimizer_G = build_generator_optimizer(
                generator,
                encoder_lr=1e-5,
                new_lr=1e-4
            )

        generator.train()
        d_mri.train()
        d_pet.train()

        epoch_g = 0
        epoch_d = 0
        epoch_pixel = 0
        epoch_feature = 0
        epoch_adv = 0
        n = 0

        for mri_seq, pet_seq, label in train_loader:
            mri_seq = mri_seq.to(device)
            pet_seq = pet_seq.to(device)

            real_mri_t0 = mri_seq[:, -1]
            real_pet_t0 = pet_seq[:, -1]

            # =====================================================
            # 1. Generate predicted t0 images
            # =====================================================
            pred_mri_t0, pred_pet_t0, mu_mri, logvar_mri, mu_pet, logvar_pet = generator(
                mri_seq,
                pet_seq
            )

            # =====================================================
            # 2. Train discriminators
            # =====================================================
            set_requires_grad(d_mri, True)
            set_requires_grad(d_pet, True)

            optimizer_D_mri.zero_grad()
            optimizer_D_pet.zero_grad()

            # MRI discriminator
            real_mri_logits = d_mri(real_mri_t0)
            fake_mri_logits = d_mri(pred_mri_t0.detach())

            real_mri_targets = torch.full_like(real_mri_logits, 0.9)
            fake_mri_targets = torch.zeros_like(fake_mri_logits)

            d_mri_loss = 0.5 * (
                bce_logits(real_mri_logits, real_mri_targets)
                + bce_logits(fake_mri_logits, fake_mri_targets)
            )

            # PET discriminator
            real_pet_logits = d_pet(real_pet_t0)
            fake_pet_logits = d_pet(pred_pet_t0.detach())

            real_pet_targets = torch.full_like(real_pet_logits, 0.9)
            fake_pet_targets = torch.zeros_like(fake_pet_logits)

            d_pet_loss = 0.5 * (
                bce_logits(real_pet_logits, real_pet_targets)
                + bce_logits(fake_pet_logits, fake_pet_targets)
            )

            d_loss = d_mri_loss + d_pet_loss

            d_loss.backward()
            optimizer_D_mri.step()
            optimizer_D_pet.step()

            # =====================================================
            # 3. Train generator/decoder
            # =====================================================
            set_requires_grad(d_mri, False)
            set_requires_grad(d_pet, False)

            optimizer_G.zero_grad()

            pred_mri_t0, pred_pet_t0, mu_mri, logvar_mri, mu_pet, logvar_pet = generator(
                mri_seq,
                pet_seq
            )

            base_mri_t12 = mri_seq[:, 2]
            base_pet_t12 = pet_seq[:, 2]
            
            rec_loss, pixel_loss, grad_loss, feature_loss, kld_loss = generator_reconstruction_loss(
                pred_mri_t0,
                pred_pet_t0,
                real_mri_t0,
                real_pet_t0,
                mu_mri,
                logvar_mri,
                mu_pet,
                logvar_pet,
                ssl_mri_teacher,
                ssl_pet_teacher,
                base_mri=base_mri_t12,
                base_pet=base_pet_t12
            )

            fake_mri_logits_for_g = d_mri(pred_mri_t0)
            fake_pet_logits_for_g = d_pet(pred_pet_t0)

            adv_mri_loss = bce_logits(
                fake_mri_logits_for_g,
                torch.ones_like(fake_mri_logits_for_g)
            )

            adv_pet_loss = bce_logits(
                fake_pet_logits_for_g,
                torch.ones_like(fake_pet_logits_for_g)
            )

            adv_loss = adv_mri_loss + adv_pet_loss

            g_loss = rec_loss + LAMBDA_ADV * adv_loss
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
            optimizer_G.step()

            epoch_g += g_loss.item()
            epoch_d += d_loss.item()
            epoch_pixel += pixel_loss.item()
            epoch_feature += feature_loss.item()
            epoch_adv += adv_loss.item()
            n += 1

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        val_metrics = evaluate_generator(
            generator,
            val_dataset,
            ssl_mri_teacher,
            ssl_pet_teacher
        )

        val_loss = val_metrics["total_loss"]

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"G: {epoch_g/n:.4f} | "
            f"D: {epoch_d/n:.4f} | "
            f"Pixel: {epoch_pixel/n:.4f} | "
            f"SSLFeat: {epoch_feature/n:.4f} | "
            f"Adv: {epoch_adv/n:.4f} | "
            f"Val: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "generator_state_dict": generator.state_dict(),
                "d_mri_state_dict": d_mri.state_dict(),
                "d_pet_state_dict": d_pet.state_dict(),
                "best_val_loss": best_val_loss,
                "epoch": epoch + 1,
                "config": {
                    "ENC_CHANNELS": ENC_CHANNELS,
                    "Z_DIM": Z_DIM,
                    "BETA_KL_FUTURE": BETA_KL_FUTURE,
                    "LAMBDA_PIXEL": LAMBDA_PIXEL,
                    "LAMBDA_GRAD": LAMBDA_GRAD,
                    "LAMBDA_SSL_FEATURE": LAMBDA_SSL_FEATURE,
                    "LAMBDA_ADV": LAMBDA_ADV,
                    "SEED": SEED
                }
            }, best_path)

            print(f"Best model saved | Epoch {epoch+1} | Val Loss: {best_val_loss:.4f}")

    return generator, d_mri, d_pet, best_path

# %% [code] {"jupyter":{"outputs_hidden":false}}
!pip install pytorch-msssim -q
from pytorch_msssim import ssim
import os, glob, re, random
import numpy as np
import pandas as pd
import torch
import tensorflow as tf
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import pydicom
from scipy.ndimage import zoom, rotate
import matplotlib.pyplot as plt                                                                                       
import torch

from torch.nn.utils import spectral_norm

# ================= CONFIG =================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_SHAPE = (64,64,64)
BATCH_SIZE = 1
SSL_EPOCHS = 50
VAE_EPOCHS = 80
LATENT_DIM = 256
Z_DIM = 128
ALPHA_TEMP = 0.5
ENC_CHANNELS = 32
LR = 1e-4
LAMBDA_REC = 0.5
BETA_KL = 0.001
LAMBDA_CLS = 3.0
LAMBDA_ADV = 0.001      # adversarial loss weight
LR_D = 1e-4            # discriminator learning rate

LAMBDA_PIXEL = 1.0
LAMBDA_SSIM = 0.20


LAMBDA_ADV = 0.0003
LAMBDA_SSL_FEATURE = 0.03
LAMBDA_GRAD = 0.05
BETA_KL_FUTURE = 1e-7
LAMBDA_DELTA = 0.30


class CachedTemporalMultiDataset4(Dataset):
    def __init__(self, df, augment=False, modality="both"):
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.modality = modality

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        mris = []
        pets = []

        for tp in ["t24", "t18", "t12", "t0"]:
            mri = np.load(row[f"{tp}_mri_npy"]).astype(np.float32)
            pet = np.load(row[f"{tp}_pet_npy"]).astype(np.float32)

            if self.augment:
                if self.modality == "both":
                    mri, pet = random_geometric_augment_pair(mri, pet)
                elif self.modality == "mri":
                    mri = random_geometric_augment_single(mri)
                elif self.modality == "pet":
                    pet = random_geometric_augment_single(pet)

            if self.modality in ["both", "mri"]:
                mris.append(np.expand_dims(mri, axis=0))

            if self.modality in ["both", "pet"]:
                pets.append(np.expand_dims(pet, axis=0))

        if self.modality == "mri":
            return torch.tensor(np.stack(mris, axis=0)).float()

        if self.modality == "pet":
            return torch.tensor(np.stack(pets, axis=0)).float()

        label = 1 if row["group"] == "PMCI" else 0
        label = torch.tensor(label, dtype=torch.float32)

        return (
            torch.tensor(np.stack(mris, axis=0)).float(),
            torch.tensor(np.stack(pets, axis=0)).float(),
            label
        )

# %% [code] {"jupyter":{"outputs_hidden":false}}
def random_intensity_augment(x):
    """
    Intensity-only augmentation.
    Safe to apply separately to MRI/PET.
    """
    x = x.astype(np.float32)

    if random.random() < 0.3:
        x = x * random.uniform(0.9, 1.1)

    if random.random() < 0.3:
        x = x + np.random.normal(0, 0.02, x.shape).astype(np.float32)

    if random.random() < 0.2:
        x = gaussian_filter(x, sigma=random.uniform(0.3, 0.8))

    return np.clip(x, 0, 1).astype(np.float32)


def random_geometric_augment_single(x):
    """
    Rotation, translation, scaling for one volume.
    Used for SSL single-modality views.
    """
    x = x.astype(np.float32)

    # # flip
    # if random.random() < 0.5:
    #     x = np.flip(x, axis=0).copy()

    # if random.random() < 0.5:
    #     x = np.flip(x, axis=1).copy()

    # rotation
    if random.random() < 0.4:
        angle = random.uniform(-5, 5)
        x = rotate(
            x,
            angle,
            axes=(1, 2),
            reshape=False,
            order=1,
            mode="nearest"
        )

    # translation
    if random.random() < 0.4:
        shifts = [
            random.uniform(-2, 2),
            random.uniform(-2, 2),
            random.uniform(-2, 2)
        ]

        x = shift(
            x,
            shift=shifts,
            order=1,
            mode="nearest"
        )

    # scaling
    if random.random() < 0.4:
        scale = random.uniform(0.95, 1.05)

        scaled = zoom(
            x,
            zoom=(scale, scale, scale),
            order=1
        )

        x = center_crop_or_pad(scaled, TARGET_SHAPE)

    x = random_intensity_augment(x)

    return np.clip(x, 0, 1).astype(np.float32)


def random_geometric_augment_pair(mri, pet):
    """
    Same geometric transform for MRI and PET.
    Important: this keeps MRI-PET spatial alignment.
    """
    mri = mri.astype(np.float32)
    pet = pet.astype(np.float32)

    # # same flip
    # if random.random() < 0.5:
    #     mri = np.flip(mri, axis=0).copy()
    #     pet = np.flip(pet, axis=0).copy()

    # if random.random() < 0.5:
    #     mri = np.flip(mri, axis=1).copy()
    #     pet = np.flip(pet, axis=1).copy()

    # same rotation
    if random.random() < 0.4:
        angle = random.uniform(-10, 10)

        mri = rotate(
            mri,
            angle,
            axes=(1, 2),
            reshape=False,
            order=1,
            mode="nearest"
        )

        pet = rotate(
            pet,
            angle,
            axes=(1, 2),
            reshape=False,
            order=1,
            mode="nearest"
        )

    # same translation
    if random.random() < 0.4:
        shifts = [
            random.uniform(-4, 4),
            random.uniform(-4, 4),
            random.uniform(-4, 4)
        ]

        mri = shift(mri, shift=shifts, order=1, mode="nearest")
        pet = shift(pet, shift=shifts, order=1, mode="nearest")

    # same scaling
    if random.random() < 0.4:
        scale = random.uniform(0.9, 1.1)

        mri = zoom(mri, zoom=(scale, scale, scale), order=1)
        pet = zoom(pet, zoom=(scale, scale, scale), order=1)

        mri = center_crop_or_pad(mri, TARGET_SHAPE)
        pet = center_crop_or_pad(pet, TARGET_SHAPE)

    # intensity augmentation separately
    mri = random_intensity_augment(mri)
    pet = random_intensity_augment(pet)

    return (
        np.clip(mri, 0, 1).astype(np.float32),
        np.clip(pet, 0, 1).astype(np.float32)
    )


# keep old function name for compatibility
def random_augment(x):
    return random_geometric_augment_single(x)

# %% [code] {"jupyter":{"outputs_hidden":false}}
class MRIEncoderBackbone(nn.Module):
    def __init__(self,out_channels=32):
        super().__init__()
        self.conv=nn.Sequential(
            nn.Conv3d(1,16,3,padding=1),nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16,32,3,padding=1),nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32,out_channels,3,padding=1),nn.ReLU(),
            nn.MaxPool3d(2)
        )
    def forward(self,x): return self.conv(x)

class PETEncoderBackbone(nn.Module):
    def __init__(self,out_channels=32):
        super().__init__()
        self.conv=nn.Sequential(
            nn.Conv3d(1,16,3,padding=1),nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16,32,3,padding=1),nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32,out_channels,3,padding=1),nn.ReLU(),
            nn.MaxPool3d(2)
        )
    def forward(self,x): return self.conv(x)


class DecoderMRI(nn.Module):
    def __init__(self, z_dim=Z_DIM, base_channels=ENC_CHANNELS):
        super().__init__()
        self.base_channels = base_channels
        self.fc = nn.Linear(z_dim, base_channels*8*8*8)  # matches last encoder feature map
        self.deconv = nn.Sequential(
            nn.ConvTranspose3d(base_channels,16,4,2,1), nn.ReLU(),  # 8->16
            nn.ConvTranspose3d(16,8,4,2,1), nn.ReLU(),              # 16->32
            nn.ConvTranspose3d(8,1,4,2,1), nn.Sigmoid()             # 32->64
        )
    def forward(self, z):
        x = self.fc(z).view(-1,self.base_channels,8,8,8)
        return self.deconv(x)



class DecoderPET(nn.Module):
    def __init__(self, z_dim=Z_DIM, base_channels=ENC_CHANNELS):
        super().__init__()
        self.base_channels = base_channels
        self.fc = nn.Linear(z_dim, base_channels * 8 * 8 * 8)

        self.deconv = nn.Sequential(
            nn.ConvTranspose3d(base_channels, 16, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose3d(16, 8, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose3d(8, 1, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        x = self.fc(z).view(-1, self.base_channels, 8, 8, 8)
        return self.deconv(x)

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# DISCRIMINATORS
# D_MRI: real t0 MRI vs predicted t0 MRI
# D_PET: real t0 PET vs predicted t0 PET
# ============================================================

class Discriminator3D(nn.Module):
    def __init__(self, in_channels=1, base_channels=16):
        super().__init__()

        self.net = nn.Sequential(
            spectral_norm(nn.Conv3d(in_channels, base_channels, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv3d(base_channels, base_channels * 2, 4, 2, 1)),
            nn.InstanceNorm3d(base_channels * 2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv3d(base_channels * 2, base_channels * 4, 4, 2, 1)),
            nn.InstanceNorm3d(base_channels * 4, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv3d(base_channels * 4, base_channels * 8, 4, 2, 1)),
            nn.InstanceNorm3d(base_channels * 8, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            spectral_norm(nn.Linear(base_channels * 8, 1))
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def set_requires_grad(model, flag=True):
    for p in model.parameters():
        p.requires_grad = flag

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# TEMPORAL SSL DATASET
# Uses t24, t18, t12, t0 for SSL encoder pretraining
# MRI and PET encoders will be pretrained separately
# ============================================================

class TemporalSSLSequenceDataset(Dataset):
    def __init__(self, df, modality="mri"):
        self.df = df.reset_index(drop=True)
        self.modality = modality
        self.timepoints = ["t24", "t18", "t12", "t0"]

    def __len__(self):
        return len(self.df)

    def same_temporal_augment(self, vols):
        """
        Applies same geometric transform to all 4 timepoints
        so temporal order is not destroyed.
        Intensity augmentation is applied separately.
        """
        vols = [v.astype(np.float32) for v in vols]

        # same rotation
        if random.random() < 0.4:
            angle = random.uniform(-5, 5)
            vols = [
                rotate(v, angle, axes=(1, 2), reshape=False, order=1, mode="nearest")
                for v in vols
            ]

        # same translation
        if random.random() < 0.4:
            shifts = [
                random.uniform(-2, 2),
                random.uniform(-2, 2),
                random.uniform(-2, 2)
            ]
            vols = [
                shift(v, shift=shifts, order=1, mode="nearest")
                for v in vols
            ]

        # same scaling
        if random.random() < 0.4:
            scale = random.uniform(0.95, 1.05)
            new_vols = []

            for v in vols:
                v_scaled = zoom(v, zoom=(scale, scale, scale), order=1)
                v_scaled = center_crop_or_pad(v_scaled, TARGET_SHAPE)
                new_vols.append(v_scaled)

            vols = new_vols

        # separate intensity augmentation
        vols = [random_intensity_augment(v) for v in vols]

        return np.stack(vols, axis=0).astype(np.float32)  # [4, 64, 64, 64]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        vols = []

        for tp in self.timepoints:
            path = row[f"{tp}_{self.modality}_npy"]
            vol = np.load(path).astype(np.float32)
            vols.append(vol)

        # two SSL views of same 4-timepoint sequence
        seq1 = self.same_temporal_augment(vols)
        seq2 = self.same_temporal_augment(vols)

        # [4, 1, 64, 64, 64]
        seq1 = torch.tensor(seq1[:, None, :, :, :]).float()
        seq2 = torch.tensor(seq2[:, None, :, :, :]).float()

        return seq1, seq2

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# SSL HEADS
# SimSiam learns brain pattern without labels.
# Temporal predictor forces t24,t18,t12 features to predict t0 feature.
# ============================================================

class SimSiamHead(nn.Module):
    def __init__(self, in_dim=ENC_CHANNELS, proj_dim=128, hidden_dim=256):
        super().__init__()

        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, proj_dim)
        )

        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, proj_dim)
        )

    def forward(self, h):
        z = self.projector(h)
        p = self.predictor(z)
        return p, z.detach()


class TemporalFeaturePredictor(nn.Module):
    """
    Learns:
    t24 feature + t18 feature + t12 feature -> t0 feature
    Used only during SSL pretraining.
    """
    def __init__(self, in_dim=ENC_CHANNELS * 3, hidden_dim=128, out_dim=ENC_CHANNELS):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)


def negative_cosine_similarity(p, z):
    p = F.normalize(p, dim=1)
    z = F.normalize(z, dim=1)
    return -(p * z).sum(dim=1).mean()


def global_pool_3d(feat):
    """
    feat: [B, C, 8, 8, 8]
    return: [B, C]
    """
    return F.adaptive_avg_pool3d(feat, output_size=1).flatten(start_dim=1)

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ============================================================
# TEMPORAL SSL PRETRAINING
# Pretrains MRI encoder and PET encoder separately.
# ============================================================

SSL_BATCH_SIZE = 2
SSL_PRETRAIN_EPOCHS = 100
SSL_LR = 3e-4
LAMBDA_SSL_TEMPORAL = 0.5


def pretrain_temporal_encoder_ssl(
    train_df,
    encoder,
    modality="mri",
    epochs=SSL_PRETRAIN_EPOCHS
):
    dataset = TemporalSSLSequenceDataset(
        train_df,
        modality=modality
    )

    loader = DataLoader(
        dataset,
        batch_size=SSL_BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=0
    )

    encoder = encoder.to(device)

    ssl_head = SimSiamHead(
        in_dim=ENC_CHANNELS,
        proj_dim=128,
        hidden_dim=256
    ).to(device)

    temporal_predictor = TemporalFeaturePredictor(
        in_dim=ENC_CHANNELS * 3,
        hidden_dim=128,
        out_dim=ENC_CHANNELS
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters())
        + list(ssl_head.parameters())
        + list(temporal_predictor.parameters()),
        lr=SSL_LR,
        weight_decay=1e-4
    )

    encoder.train()
    ssl_head.train()
    temporal_predictor.train()

    for epoch in range(epochs):
        total_loss = 0
        total_view_loss = 0
        total_temporal_loss = 0
        n = 0

        for seq1, seq2 in loader:
            seq1 = seq1.to(device)  # [B, 4, 1, 64, 64, 64]
            seq2 = seq2.to(device)

            B, T, C, D, H, W = seq1.shape

            # Flatten temporal dimension
            x1 = seq1.reshape(B * T, C, D, H, W)
            x2 = seq2.reshape(B * T, C, D, H, W)

            # Encoder features
            feat1 = encoder(x1)  # [B*T, C, 8, 8, 8]
            feat2 = encoder(x2)

            # Pooled features for SSL
            h1 = global_pool_3d(feat1)  # [B*T, ENC_CHANNELS]
            h2 = global_pool_3d(feat2)

            # SimSiam view loss
            p1, z1 = ssl_head(h1)
            p2, z2 = ssl_head(h2)

            view_loss = 0.5 * (
                negative_cosine_similarity(p1, z2)
                + negative_cosine_similarity(p2, z1)
            )

            # Restore temporal shape: [B, 4, C]
            h1_seq = h1.view(B, T, ENC_CHANNELS)
            h2_seq = h2.view(B, T, ENC_CHANNELS)

            # Temporal SSL:
            # predict t0 feature from t24,t18,t12 features
            past1 = h1_seq[:, :3, :].reshape(B, ENC_CHANNELS * 3)
            past2 = h2_seq[:, :3, :].reshape(B, ENC_CHANNELS * 3)

            pred_t0_1 = temporal_predictor(past1)
            pred_t0_2 = temporal_predictor(past2)

            target_t0_1 = h1_seq[:, 3, :].detach()
            target_t0_2 = h2_seq[:, 3, :].detach()

            temporal_loss = 0.5 * (
                F.mse_loss(pred_t0_1, target_t0_2)
                + F.mse_loss(pred_t0_2, target_t0_1)
            )

            loss = view_loss + LAMBDA_SSL_TEMPORAL * temporal_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_view_loss += view_loss.item()
            total_temporal_loss += temporal_loss.item()
            n += 1

        print(
            f"SSL {modality.upper()} Epoch {epoch+1}/{epochs} | "
            f"Total: {total_loss/n:.4f} | "
            f"View: {total_view_loss/n:.4f} | "
            f"Temporal: {total_temporal_loss/n:.4f}"
        )

    return encoder

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ==================== END-TO-END BRAINFUSEGAN PIPELINE ====================
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam
import os
import json
import shutil
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ============================================================
# FINAL RUN: SSL ENCODERS -> TEMPORAL VAE-GAN t0 GENERATION
# ============================================================

import copy
from sklearn.model_selection import train_test_split

df = cached_df.reset_index(drop=True).copy()

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["group"],
    random_state=SEED,
    shuffle=True
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print("Train patients:", len(train_df))
print(train_df["group"].value_counts())

print("Validation patients:", len(val_df))
print(val_df["group"].value_counts())

# ============================================================
# Step 1: SSL pretrain MRI encoder and PET encoder separately
# ============================================================

ssl_mri_encoder = pretrain_temporal_encoder_ssl(
    train_df=train_df,
    encoder=MRIEncoderBackbone(ENC_CHANNELS),
    modality="mri",
    epochs=SSL_PRETRAIN_EPOCHS
)

ssl_pet_encoder = pretrain_temporal_encoder_ssl(
    train_df=train_df,
    encoder=PETEncoderBackbone(ENC_CHANNELS),
    modality="pet",
    epochs=SSL_PRETRAIN_EPOCHS
)

# ============================================================
# Step 2: Create frozen SSL t36eachers for feature loss
# ============================================================

ssl_mri_teacher = copy.deepcopy(ssl_mri_encoder).to(device)
ssl_pet_teacher = copy.deepcopy(ssl_pet_encoder).to(device)

ssl_mri_teacher.eval()
ssl_pet_teacher.eval()

for p in ssl_mri_teacher.parameters():
    p.requires_grad = False

for p in ssl_pet_teacher.parameters():
    p.requires_grad = False

# ============================================================
# Step 3: Future t0 generation dataset
# Important: augment=False here.
# SSL already used augmentation.
# ============================================================

train_dataset = CachedTemporalMultiDataset4(
    train_df,
    augment=False,
    modality="both"
)

val_dataset = CachedTemporalMultiDataset4(
    val_df,
    augment=False,
    modality="both"
)

# ============================================================
# Step 4: Generator + Discriminators
# ============================================================

generator = SSLTemporalResidualVAEGenerator(
    ssl_mri_encoder=ssl_mri_encoder,
    ssl_pet_encoder=ssl_pet_encoder,
    delta_scale=0.25
).to(device)

d_mri = Discriminator3D(in_channels=1, base_channels=16).to(device)
d_pet = Discriminator3D(in_channels=1, base_channels=16).to(device)

# ============================================================
# Step 5: Train SSL + Temporal VAE-GAN
# ============================================================

trained_generator, trained_d_mri, trained_d_pet, best_model_path = train_ssl_temporal_vaegan(
    generator=generator,
    d_mri=d_mri,
    d_pet=d_pet,
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    ssl_mri_teacher=ssl_mri_teacher,
    ssl_pet_teacher=ssl_pet_teacher,
    epochs=120,
    freeze_epochs=999,
    gan_start_epoch=80
)

print("Best SSL Temporal VAE-GAN model:", best_model_path)

# %% [code] {"jupyter":{"outputs_hidden":false}}
checkpoint = torch.load(best_model_path, map_location=device)

trained_generator.load_state_dict(checkpoint["generator_state_dict"])
trained_generator.eval()

print("Loaded best generator")
print("Best epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["best_val_loss"])

# %% [code] {"jupyter":{"outputs_hidden":false}}
def visualize_future_prediction(model, df, index=0):
    model.eval()

    row = df.iloc[index]

    dataset = CachedTemporalMultiDataset4(
        df.iloc[[index]].reset_index(drop=True),
        augment=False,
        modality="both"
    )

    mri_seq, pet_seq, label = dataset[0]

    mri_seq = mri_seq.unsqueeze(0).to(device)
    pet_seq = pet_seq.unsqueeze(0).to(device)

    with torch.no_grad():
        pred_mri_t0, pred_pet_t0, _, _, _, _ = model(mri_seq, pet_seq)

    real_mri_t0 = mri_seq[:, -1].detach().cpu().numpy()[0, 0]
    real_pet_t0 = pet_seq[:, -1].detach().cpu().numpy()[0, 0]

    pred_mri_t0 = pred_mri_t0.detach().cpu().numpy()[0, 0]
    pred_pet_t0 = pred_pet_t0.detach().cpu().numpy()[0, 0]

    slice_idx = real_mri_t0.shape[2] // 2

    fig, ax = plt.subplots(2, 2, figsize=(10, 10))

    ax[0, 0].imshow(real_mri_t0[:, :, slice_idx], cmap="gray", vmin=0, vmax=1)
    ax[0, 1].imshow(pred_mri_t0[:, :, slice_idx], cmap="gray", vmin=0, vmax=1)
    
    ax[1, 0].imshow(real_pet_t0[:, :, slice_idx], cmap="hot", vmin=0, vmax=1)
    ax[1, 1].imshow(pred_pet_t0[:, :, slice_idx], cmap="hot", vmin=0, vmax=1)

    plt.suptitle(f"Patient: {row['rid']} | Group: {row['group']}")
    plt.tight_layout()
    plt.show()

# %% [code] {"jupyter":{"outputs_hidden":false}}
visualize_future_prediction(
    trained_generator,
    val_df,
    index=0
)

# %% [code] {"jupyter":{"outputs_hidden":false}}
def compare_prediction_with_t12_baseline(model, df, index=0):
    model.eval()

    dataset = CachedTemporalMultiDataset4(
        df.iloc[[index]].reset_index(drop=True),
        augment=False,
        modality="both"
    )

    mri_seq, pet_seq, label = dataset[0]

    mri_seq = mri_seq.unsqueeze(0).to(device)
    pet_seq = pet_seq.unsqueeze(0).to(device)

    with torch.no_grad():
        pred_mri_t0, pred_pet_t0, _, _, _, _ = model(mri_seq, pet_seq)

    real_mri_t0 = mri_seq[:, -1]
    real_pet_t0 = pet_seq[:, -1]

    t12_mri = mri_seq[:, 2]
    t12_pet = pet_seq[:, 2]

    pred_mri_mae = F.l1_loss(pred_mri_t0, real_mri_t0).item()
    pred_pet_mae = F.l1_loss(pred_pet_t0, real_pet_t0).item()

    base_mri_mae = F.l1_loss(t12_mri, real_mri_t0).item()
    base_pet_mae = F.l1_loss(t12_pet, real_pet_t0).item()

    print("MRI t12 baseline MAE:", base_mri_mae)
    print("MRI predicted t0 MAE:", pred_mri_mae)

    print("PET t12 baseline MAE:", base_pet_mae)
    print("PET predicted t0 MAE:", pred_pet_mae)

    if pred_mri_mae < base_mri_mae:
        print("MRI prediction is better than t12 baseline")
    else:
        print("MRI prediction is NOT better than t12 baseline")

    if pred_pet_mae < base_pet_mae:
        print("PET prediction is better than t12 baseline")
    else:
        print("PET prediction is NOT better than t12 baseline")

# %% [code] {"jupyter":{"outputs_hidden":false}}
compare_prediction_with_t12_baseline(
    trained_generator,
    val_df,
    index=0
)

# %% [code] {"jupyter":{"outputs_hidden":false}}
def visualize_t12_vs_pred_vs_real(model, df, index=0):
    model.eval()

    dataset = CachedTemporalMultiDataset4(
        df.iloc[[index]].reset_index(drop=True),
        augment=False,
        modality="both"
    )

    mri_seq, pet_seq, label = dataset[0]

    mri_seq = mri_seq.unsqueeze(0).to(device)
    pet_seq = pet_seq.unsqueeze(0).to(device)

    with torch.no_grad():
        pred_mri_t0, pred_pet_t0, _, _, _, _ = model(mri_seq, pet_seq)

    t12_mri = mri_seq[:, 2].detach().cpu().numpy()[0, 0]
    real_mri = mri_seq[:, -1].detach().cpu().numpy()[0, 0]
    pred_mri = pred_mri_t0.detach().cpu().numpy()[0, 0]

    t12_pet = pet_seq[:, 2].detach().cpu().numpy()[0, 0]
    real_pet = pet_seq[:, -1].detach().cpu().numpy()[0, 0]
    pred_pet = pred_pet_t0.detach().cpu().numpy()[0, 0]

    slice_idx = real_mri.shape[2] // 2

    fig, ax = plt.subplots(2, 3, figsize=(14, 9))

    ax[0, 0].imshow(t12_mri[:, :, slice_idx], cmap="gray", vmin=0, vmax=1)
    ax[0, 0].set_title("Input t12 MRI")

    ax[0, 1].imshow(pred_mri[:, :, slice_idx], cmap="gray", vmin=0, vmax=1)
    ax[0, 1].set_title("Predicted t0 MRI")

    ax[0, 2].imshow(real_mri[:, :, slice_idx], cmap="gray", vmin=0, vmax=1)
    ax[0, 2].set_title("Real t0 MRI")

    ax[1, 0].imshow(t12_pet[:, :, slice_idx], cmap="hot", vmin=0, vmax=1)
    ax[1, 0].set_title("Input t12 PET")

    ax[1, 1].imshow(pred_pet[:, :, slice_idx], cmap="hot", vmin=0, vmax=1)
    ax[1, 1].set_title("Predicted t0 PET")

    ax[1, 2].imshow(real_pet[:, :, slice_idx], cmap="hot", vmin=0, vmax=1)
    ax[1, 2].set_title("Real t0 PET")

    for a in ax.ravel():
        a.axis("off")

    plt.tight_layout()
    plt.show()

# %% [code] {"jupyter":{"outputs_hidden":false}}
visualize_t12_vs_pred_vs_real(
    trained_generator,
    val_df,
    index=0
)

# %% [code] {"jupyter":{"outputs_hidden":false}}
