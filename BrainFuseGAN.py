
!pip install -q SimpleITK nibabel pydicom scikit-learn tqdm



import os
import sys

_CANDIDATE_PROJECT_PATHS = [
    "/kaggle/input/datasets/gemini1122/adniganfusion/adni-gan-fusion",
    "/kaggle/input/datasets/gemini1122/adniganfusion",
]

PROJECT_ROOT = None
for _p in _CANDIDATE_PROJECT_PATHS:
    if os.path.isdir(_p) and os.path.isfile(os.path.join(_p, "config.py")):
        PROJECT_ROOT = _p
        break

if PROJECT_ROOT is None:
    print(
        "Could not find the adni-gan-fusion project code at any of:\n  "
        + "\n  ".join(_CANDIDATE_PROJECT_PATHS)
        + "\n\nFix: upload the project as a Kaggle Dataset (zip the repo, add it as "
        "Input, it will land under /kaggle/input/<dataset-name>/...), OR clone/copy it "
        "into /kaggle/working/adni-gan-fusion, then re-run this cell. Update "
        "_CANDIDATE_PROJECT_PATHS above if your dataset/folder name differs."
    )
else:
    sys.path.insert(0, PROJECT_ROOT)
    print(f"Using project code at: {PROJECT_ROOT}")

    from config import config
    from data.preprocessing import preprocess_mri_pet_pair, preprocess_patient
    from data.dataset import ADNILongitudinalDataset, make_stratified_kfold_splits
    print("Imports OK.")


# %% [markdown]
# ## Step 1 -- discover & pair MRI/PET visits
# 

import glob
import re

import numpy as np
import pandas as pd

MRI_ROOT = "/kaggle/input/datasets/mnislamius/adnimripett/MRI"
PET_ROOT = "/kaggle/input/datasets/mnislamius/adnimripett/PET"


def extract_rid(path):
    m = re.search(r'\d{3}_S_\d{4}', path)
    return m.group(0) if m else None


def extract_visit_date(path):
    m = re.search(r'\d{4}-\d{2}-\d{2}', path)
    return m.group(0) if m else None


def get_pet_visit_folder(dcm_path):
    parts = dcm_path.split(os.sep)
    for i, p in enumerate(parts):
        if re.match(r'\d{4}-\d{2}-\d{2}', p):
            return os.sep.join(parts[:i + 1])
    return None


def collect_mri():
    files = glob.glob(os.path.join(MRI_ROOT, "**", "*.nii*"), recursive=True)
    rows = []
    for f in files:
        rid = extract_rid(f)
        date = extract_visit_date(f)
        if rid and date:
            rows.append({"rid": rid, "mri_date": pd.to_datetime(date), "mri_path": f})
    return pd.DataFrame(rows).drop_duplicates(["rid", "mri_date"])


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
        rows.append({"rid": rid, "pet_date": date, "pet_folder": folder, "pet_paths": files})
    return pd.DataFrame(rows)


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
                "rid": rid, "visit_date": max(m["mri_date"], best["pet_date"]),
                "mri_date": m["mri_date"], "pet_date": best["pet_date"],
                "mri_path": m["mri_path"], "pet_paths": best["pet_paths"]
            })
    df = pd.DataFrame(paired_rows)
    df = df.sort_values(["rid", "visit_date"]).reset_index(drop=True)
    return df


df = build_dataset(max_gap_days=365)
print(f"Paired MRI/PET visits: {len(df)} rows, {df['rid'].nunique() if len(df) else 0} unique patients")
df.head()
 


def build_complete_sequences(df, max_visits=4):
    sequences = []
    for rid, group in df.groupby("rid"):
        group = group.sort_values("visit_date")
        visits = group.to_dict("records")[-max_visits:]
        if len(visits) == max_visits:
            sequences.append({"rid": rid, "visits": visits})
    return sequences


def extract_group_from_path(path):
    path = str(path)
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
        rows.append(row)
    return pd.DataFrame(rows)


sequences = build_complete_sequences(df, max_visits=4)
seq_df = sequences_to_dataframe(sequences)
print(f"Patients with 4 complete paired visits: {len(seq_df)}")



n_before = len(seq_df)
unknown_mask = seq_df["group"] == "Unknown"
n_unknown = int(unknown_mask.sum())
seq_df = seq_df[~unknown_mask].reset_index(drop=True)
print(f"Dropped {n_unknown}/{n_before} rows with group=='Unknown'.")
if n_unknown == n_before and n_before > 0:
    print("WARNING: ALL rows were 'Unknown' -- check that your folder structure "
          "actually contains '/PMCI/' or '/SMCI/' in the MRI path (extract_group_from_path "
          "looks for those literal substrings). Adjust extract_group_from_path if your "
          "layout differs.")
print(seq_df["group"].value_counts())

# --- Real per-patient month offsets (same formula preprocess_patient uses) ---
offset_rows = []
for _, row in seq_df.iterrows():
    t0_date = row["t0_mri_date"]
    offset_rows.append({
        "rid": row["rid"],
        "offset_t24": (t0_date - row["t24_mri_date"]).days / 30.4368,
        "offset_t18": (t0_date - row["t18_mri_date"]).days / 30.4368,
        "offset_t12": (t0_date - row["t12_mri_date"]).days / 30.4368,
    })
offsets_df = pd.DataFrame(offset_rows)
print("\nReal month-offset summary (nominal schedule: 24 / 18 / 12 months before t0):")
print(offsets_df[["offset_t24", "offset_t18", "offset_t12"]].agg(["mean", "std", "min", "max"]))


# %% [markdown]
# ## Step 3 -- run preprocessing (resumable, cached)
 


from tqdm.auto import tqdm

OUT_DIR = "/kaggle/working/preprocessed"
os.makedirs(OUT_DIR, exist_ok=True)

n_success, n_skip, n_fail = 0, 0, 0
successful_rids, successful_labels = [], []
label_map = {"PMCI": 1, "SMCI": 0}

for _, row in tqdm(seq_df.iterrows(), total=len(seq_df), desc="preprocessing patients"):
    record = row.to_dict()
    out_path_before = os.path.join(OUT_DIR, f"{record['rid']}.npz")
    was_cached = os.path.exists(out_path_before)

    out_path = preprocess_patient(record, out_dir=OUT_DIR, force=False)

    if out_path is None:
        n_fail += 1
    elif was_cached:
        n_skip += 1
        successful_rids.append(record["rid"])
        successful_labels.append(label_map[record["group"]])
    else:
        n_success += 1
        successful_rids.append(record["rid"])
        successful_labels.append(label_map[record["group"]])

print(f"Preprocessing done: {n_success} newly processed, {n_skip} skipped (cached), "
      f"{n_fail} failed. Total usable: {len(successful_rids)}/{len(seq_df)}")


# %% [markdown]
# ## Step 4 -- visual QC

import matplotlib.pyplot as plt

TIMEPOINTS_QC = ["t-24", "t-18", "t-12", "t0"]

qc_rids = successful_rids[:3] if len(successful_rids) >= 3 else successful_rids
for rid in qc_rids:
    npz_path = os.path.join(OUT_DIR, f"{rid}.npz")
    npz = np.load(npz_path)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(f"rid={rid}  label={int(npz['label'])}  "
                 f"time_offsets={npz['time_offsets'] if 'time_offsets' in npz.files else 'N/A'}")
    for col, tp in enumerate(TIMEPOINTS_QC):
        mri_vol = npz[f"mri_{tp}"]
        pet_vol = npz[f"pet_{tp}"]
        mid = mri_vol.shape[0] // 2
        axes[0, col].imshow(mri_vol[mid], cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(f"MRI {tp}")
        axes[0, col].axis("off")
        axes[1, col].imshow(pet_vol[mid], cmap="hot", vmin=0, vmax=1)
        axes[1, col].set_title(f"PET {tp}")
        axes[1, col].axis("off")
    plt.tight_layout()
    plt.show()


# %% [markdown]
# ## Step 5 -- stratified 5-fold split


fold_splits = make_stratified_kfold_splits(successful_labels, config.N_FOLDS, config.SEED)

FOLD_SPLIT_PATH = "/kaggle/working/preprocessed/fold_splits.npy"
np.save(FOLD_SPLIT_PATH, np.array(fold_splits, dtype=object), allow_pickle=True)
print(f"Saved {len(fold_splits)} fold splits to {FOLD_SPLIT_PATH}")
for i, (train_idx, val_idx) in enumerate(fold_splits):
    print(f"  fold {i}: train={len(train_idx)} val={len(val_idx)}")


# %% [markdown]
# ## Step 6 -- self-test on dummy data before burning GPU time


h.join(PROJECT_ROOT, "tests", "test_shapes.py")
cmd = f"cd {PROJECT_ROOT} && python3 {test_script}"
print(cmd)
!{cmd}


# %% [markdown]
# ## Step 7 -- Stage 1: generator pretraining



import glob


def latest_ckpt(ckpt_dir, prefix):
    files = sorted(glob.glob(os.path.join(ckpt_dir, f"{prefix}_*.pt")), key=os.path.getmtime)
    return files[-1] if files else None


# Checkpoints MUST live under /kaggle/working (writable). If you uploaded the project
# as a Kaggle Dataset, PROJECT_ROOT is under /kaggle/input, which Kaggle mounts
# read-only -- writing checkpoints there would crash mid-training. We also invoke the
# script by absolute path while cd'd into /kaggle/working, rather than cd'ing into
# PROJECT_ROOT, for the same reason.
stage1_ckpt_dir = "/kaggle/working/checkpoints/stage1_generator"
resume1 = latest_ckpt(stage1_ckpt_dir, "stage1")
resume_flag1 = f"--resume {resume1}" if resume1 else ""

cmd1 = (
    f"cd /kaggle/working && python3 {PROJECT_ROOT}/train_stage1_generator.py "
    f"--data_dir /kaggle/working/preprocessed --fold 0 --epochs 20 "
    f"--ckpt_dir {stage1_ckpt_dir} {resume_flag1}"
)
print(cmd1)
!{cmd1}


# %% [markdown]
# ## Step 8 -- Stage 2: classifier training



stage2_ckpt_dir = "/kaggle/working/checkpoints/stage2_classifier"
resume2 = latest_ckpt(stage2_ckpt_dir, "stage2")
resume_flag2 = f"--resume {resume2}" if resume2 else ""

stage1_ckpt_for_init = latest_ckpt(stage1_ckpt_dir, "stage1")
stage1_ckpt_flag = f"--stage1_ckpt {stage1_ckpt_for_init}" if (stage1_ckpt_for_init and not resume2) else ""

cmd2 = (
    f"cd /kaggle/working && python3 {PROJECT_ROOT}/train_stage2_classifier.py "
    f"--data_dir /kaggle/working/preprocessed --fold 0 --epochs 30 --freeze_generator "
    f"--ckpt_dir {stage2_ckpt_dir} {stage1_ckpt_flag} {resume_flag2}"
)
print(cmd2)
!{cmd2}


# ## Step 9 -- Stage 3: joint fine-tune (optional)



stage3_ckpt_dir = "/kaggle/working/checkpoints/stage3_joint"
resume3 = latest_ckpt(stage3_ckpt_dir, "stage3")
resume_flag3 = f"--resume {resume3}" if resume3 else ""

stage2_ckpt_for_init = latest_ckpt(stage2_ckpt_dir, "stage2")
stage2_ckpt_flag = f"--stage2_ckpt {stage2_ckpt_for_init}" if (stage2_ckpt_for_init and not resume3) else ""

cmd3 = (
    f"cd /kaggle/working && python3 {PROJECT_ROOT}/train_stage3_joint_finetune.py "
    f"--data_dir /kaggle/working/preprocessed --fold 0 --epochs 15 "
    f"--ckpt_dir {stage3_ckpt_dir} {stage2_ckpt_flag} {resume_flag3}"
)
print(cmd3)
!{cmd3}



# ## Step 10 -- Evaluation
 

eval_ckpt = (latest_ckpt(stage3_ckpt_dir, "stage3") or
             latest_ckpt(stage2_ckpt_dir, "stage2"))
assert eval_ckpt is not None, "No Stage 2/3 checkpoint found -- run Step 8 (and optionally 9) first."

cmd_eval_gen = (
    f"cd /kaggle/working && python3 {PROJECT_ROOT}/evaluate.py "
    f"--data_dir /kaggle/working/preprocessed --fold 0 --checkpoint {eval_ckpt}"
)
print("=== Generated-t0 evaluation ===")
print(cmd_eval_gen)
!{cmd_eval_gen}

cmd_eval_oracle = cmd_eval_gen + " --use_real_t0"
print("\n=== Real-t0 oracle evaluation (ARCHITECTURE.md \u00a77 ablation #1) ===")
print(cmd_eval_oracle)
!{cmd_eval_oracle}
# 