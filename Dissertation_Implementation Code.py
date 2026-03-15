from google.colab import drive
drive.mount('/content/drive')

import os, re, json, math, random, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd

MYDRIVE = Path("/content/drive/MyDrive")

PROJECT_ROOT = MYDRIVE / "LungCancer_AllInOne_Project"
EXP_ROOT     = PROJECT_ROOT / "Experiments"
CACHE_ROOT   = PROJECT_ROOT / "PreprocessedCache"

EXP_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("EXP_ROOT    :", EXP_ROOT)
print("CACHE_ROOT  :", CACHE_ROOT)

def find_dataset_root(base: Path):
    candidates = [base / "Data", base]
    for c in candidates:
        if not c.exists():
            continue
        for p in [c] + list(c.glob("*")) + list(c.glob("*/*")) + list(c.glob("*/*/*")):
            if not p.is_dir():
                continue
            sub = [x.name.lower() for x in p.iterdir() if x.is_dir()]
            has_normal = any("normal" in s for s in sub)
            has_malig  = any("malignant" in s for s in sub)
            has_benign = any(("benign" in s) or ("bengin" in s) for s in sub)
            if has_normal and has_malig and has_benign:
                return p
    return None

DATASET_ROOT = find_dataset_root(MYDRIVE)
assert DATASET_ROOT is not None, (
    "Dataset root not found. Put it under MyDrive/Data/IQ-OTHNCCD/ with class folders."
)

print("✅ DATASET_ROOT:", DATASET_ROOT)
print("Subfolders:", [p.name for p in DATASET_ROOT.iterdir() if p.is_dir()])

!pip -q install scikit-learn tqdm opencv-python torchmetrics imagehash

GRADCAM_OK = True
try:
    import pytorch_grad_cam  
except Exception:
    try:
        !pip -q install grad-cam
        import pytorch_grad_cam  
    except Exception:
        GRADCAM_OK = False

import cv2
from PIL import Image
import imagehash

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from tqdm.auto import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device

def detect_class_folders(root: Path):
    folders = {p.name.lower(): p for p in root.iterdir() if p.is_dir()}
    normal = benign = malignant = None

    for name, p in folders.items():
        if "normal" in name:
            normal = p
        if ("benign" in name) or ("bengin" in name):
            benign = p
        if "malignant" in name:
            malignant = p

    assert normal and benign and malignant, "Missing Normal/Benign(or Bengin)/Malignant folders."
    return normal, benign, malignant

NORMAL_DIR, BENIGN_DIR, MALIG_DIR = detect_class_folders(DATASET_ROOT)
print("NORMAL_DIR :", NORMAL_DIR)
print("BENIGN_DIR :", BENIGN_DIR)
print("MALIG_DIR  :", MALIG_DIR)

def list_images(folder: Path):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts]

def extract_case_id(path: Path):
    m = re.search(r"\((\d+)\)", path.name)
    if m:
        return m.group(1)
    m2 = re.search(r"(\d+)", path.stem)
    return m2.group(1) if m2 else path.stem

rows = []
for label_name, folder in [("Normal", NORMAL_DIR), ("Benign", BENIGN_DIR), ("Malignant", MALIG_DIR)]:
    for p in list_images(folder):
        case_id = extract_case_id(p)
        group_id = f"{label_name}_{case_id}"  # class-safe group id
        rows.append({"path": str(p), "label": label_name, "case_id": case_id, "group_id": group_id})

df = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
print(df["label"].value_counts())
df.head()

def md5_file(path, chunk=1<<20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

df["md5"] = [md5_file(p) for p in tqdm(df["path"].tolist(), desc="MD5")]
before = len(df)
df = df.drop_duplicates(subset=["md5"], keep="first").reset_index(drop=True)
print(f"✅ MD5 removed {before-len(df)} duplicates. Remaining={len(df)}")
print(df["label"].value_counts())

def phash_image(path, hash_size=8):
    img = Image.open(path).convert("RGB")
    return str(imagehash.phash(img, hash_size=hash_size))

df["phash"] = [phash_image(p, 8) for p in tqdm(df["path"].tolist(), desc="pHash")]
before = len(df)
df = df.drop_duplicates(subset=["phash"], keep="first").reset_index(drop=True)
print(f"✅ pHash removed {before-len(df)} near-duplicates. Remaining={len(df)}")
print(df["label"].value_counts())

def split_by_group_per_class(df, seed=42, train=0.70, val=0.15, test=0.15):
    rng = np.random.default_rng(seed)
    split_map = {}

    for label, d in df.groupby("label"):
        groups = d["group_id"].unique().tolist()
        rng.shuffle(groups)
        n = len(groups)
        n_train = max(1, int(round(n*train)))
        n_val   = max(1, int(round(n*val)))

        train_g = groups[:n_train]
        val_g   = groups[n_train:n_train+n_val]
        test_g  = groups[n_train+n_val:]
        if len(test_g) == 0 and len(train_g) > 1:
            test_g = [train_g.pop()]

        for g in train_g: split_map[g] = "train"
        for g in val_g:   split_map[g] = "val"
        for g in test_g:  split_map[g] = "test"

    out = df.copy()
    out["split"] = out["group_id"].map(split_map)
    assert out["split"].isna().sum() == 0
    return out

df = split_by_group_per_class(df, seed=42)
print(pd.crosstab(df["label"], df["split"]))

from dataclasses import dataclass

@dataclass
class PreprocessConfig:
    crop_nonblack: bool = True
    crop_thresh: int = 12
    border_mask_px: int = 10
    suppress_bg: bool = True
    bg_percentile: float = 10.0

PP_CFG = PreprocessConfig()

def preprocess_pil(img: Image.Image, cfg: PreprocessConfig) -> Image.Image:
    img = img.convert("RGB")
    arr = np.array(img)

    # crop black padding
    if cfg.crop_nonblack:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        mask = gray > cfg.crop_thresh
        if mask.any():
            ys, xs = np.where(mask)
            y0, y1 = ys.min(), ys.max()
            x0, x1 = xs.min(), xs.max()
            pad = 3
            y0 = max(0, y0-pad); y1 = min(arr.shape[0]-1, y1+pad)
            x0 = max(0, x0-pad); x1 = min(arr.shape[1]-1, x1+pad)
            arr = arr[y0:y1+1, x0:x1+1]

    # suppress background
    if cfg.suppress_bg:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        thr = np.percentile(gray, cfg.bg_percentile)
        arr[gray < thr] = 0

    # mask borders
    b = cfg.border_mask_px
    if b and b > 0:
        arr[:b,:,:] = 0; arr[-b:,:,:] = 0
        arr[:,:b,:] = 0; arr[:,-b:,:] = 0

    return Image.fromarray(arr)

def cache_path(md5: str, label: str) -> Path:
    out_dir = CACHE_ROOT / label.replace(" ", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{md5}.png"

cached_paths = []
for i in tqdm(range(len(df)), desc="Caching preprocessed"):
    p = df.loc[i, "path"]
    lab = df.loc[i, "label"]
    md5 = df.loc[i, "md5"]
    outp = cache_path(md5, lab)
    if not outp.exists():
        img = Image.open(p)
        preprocess_pil(img, PP_CFG).save(outp)
    cached_paths.append(str(outp))

df["cached_path"] = cached_paths
print("✅ Preprocessed cache ready:", CACHE_ROOT)
df.head()

IMG_SIZE = 224

train_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(10),
    T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
    T.ColorJitter(brightness=0.12, contrast=0.12),
    T.ToTensor(),
    T.RandomErasing(p=0.25, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

eval_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class LungDataset(Dataset):
    def __init__(self, df, label_to_y, transform):
        self.df = df.reset_index(drop=True)
        self.label_to_y = label_to_y
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["cached_path"]).convert("RGB")
        x = self.transform(img)
        y = self.label_to_y[row["label"]]
        return x, y, row["cached_path"]

SKYBLUE = "#87CEEB"
cmap_sky = LinearSegmentedColormap.from_list("white_to_sky", ["#FFFFFF", SKYBLUE])

def plot_confmat(cm, class_names, title, save_path=None):
    fig = plt.figure(figsize=(6,5))
    plt.imshow(cm, cmap=cmap_sky)
    plt.title(title)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.xticks(range(len(class_names)), class_names, rotation=25, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=11)
    plt.tight_layout()
    if save_path: fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.show()

def plot_learning(history, title_prefix, out_dir: Path):
    fig = plt.figure(figsize=(7,4))
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.title(f"{title_prefix} Loss")
    plt.xlabel("Epoch"); plt.legend(); plt.tight_layout()
    fig.savefig(out_dir / f"{title_prefix}_loss.png", dpi=220)
    plt.show()

    fig = plt.figure(figsize=(7,4))
    plt.plot(history["train_f1"], label="train_macroF1")
    plt.plot(history["val_f1"], label="val_macroF1")
    plt.title(f"{title_prefix} Macro-F1")
    plt.xlabel("Epoch"); plt.legend(); plt.tight_layout()
    fig.savefig(out_dir / f"{title_prefix}_macroF1.png", dpi=220)
    plt.show()

def plot_roc_pr(y_true, y_score, title_prefix, out_dir: Path):
    y_true = np.asarray(y_true)

    if y_score.ndim == 1:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        fig = plt.figure(figsize=(6,4))
        plt.plot(fpr, tpr, label=f"AUC={auc(fpr,tpr):.3f}")
        plt.plot([0,1],[0,1],"--")
        plt.title(f"{title_prefix} ROC")
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.tight_layout()
        fig.savefig(out_dir / f"{title_prefix}_roc.png", dpi=220)
        plt.show()

        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        fig = plt.figure(figsize=(6,4))
        plt.plot(rec, prec, label=f"AP={ap:.3f}")
        plt.title(f"{title_prefix} PR")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(); plt.tight_layout()
        fig.savefig(out_dir / f"{title_prefix}_pr.png", dpi=220)
        plt.show()
    else:
        C = y_score.shape[1]
        fig = plt.figure(figsize=(6,4))
        for c in range(C):
            yb = (y_true==c).astype(int)
            fpr, tpr, _ = roc_curve(yb, y_score[:,c])
            plt.plot(fpr, tpr, label=f"class{c} AUC={auc(fpr,tpr):.3f}")
        plt.plot([0,1],[0,1],"--")
        plt.title(f"{title_prefix} OVR ROC")
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=8); plt.tight_layout()
        fig.savefig(out_dir / f"{title_prefix}_roc_ovr.png", dpi=220)
        plt.show()

        fig = plt.figure(figsize=(6,4))
        for c in range(C):
            yb = (y_true==c).astype(int)
            prec, rec, _ = precision_recall_curve(yb, y_score[:,c])
            ap = average_precision_score(yb, y_score[:,c])
            plt.plot(rec, prec, label=f"class{c} AP={ap:.3f}")
        plt.title(f"{title_prefix} OVR PR")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(fontsize=8); plt.tight_layout()
        fig.savefig(out_dir / f"{title_prefix}_pr_ovr.png", dpi=220)
        plt.show()

def build_resnet18(num_classes, dropout=0.30):
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    in_features = m.fc.in_features
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    return m

def build_effb0(num_classes, dropout=0.35):
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    return m

def macro_f1_from_logits(logits, y_true):
    yp = torch.argmax(logits, dim=1).detach().cpu().numpy()
    yt = y_true.detach().cpu().numpy()
    return f1_score(yt, yp, average="macro")

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    losses, ys, preds = [], [], []
    for x,y,_ in tqdm(loader, desc="train", leave=False):
        x,y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        ys.append(y.detach().cpu())
        preds.append(logits.detach().cpu())
    ys = torch.cat(ys); preds = torch.cat(preds)
    return float(np.mean(losses)), macro_f1_from_logits(preds, ys)

@torch.no_grad()
def eval_one_epoch(model, loader, criterion):
    model.eval()
    losses, ys, preds = [], [], []
    for x,y,_ in tqdm(loader, desc="eval", leave=False):
        x,y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        losses.append(loss.item())
        ys.append(y.detach().cpu())
        preds.append(logits.detach().cpu())
    ys = torch.cat(ys); preds = torch.cat(preds)
    return float(np.mean(losses)), macro_f1_from_logits(preds, ys)

def fit_model(model, train_loader, val_loader, lr=3e-4, weight_decay=2e-4,
              max_epochs=15, patience=5, save_path=None, class_weights=None):
    # label smoothing helps reduce overconfidence + shortcut overfit
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best = -1
    bad = 0
    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}

    for ep in range(1, max_epochs+1):
        tr_loss, tr_f1 = train_one_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_f1 = eval_one_epoch(model, val_loader, criterion)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(va_f1)

        print(f"Epoch {ep:02d} | train_loss={tr_loss:.4f} train_F1={tr_f1:.4f} | val_loss={va_loss:.4f} val_F1={va_f1:.4f}")

        if va_f1 > best + 1e-4:
            best = va_f1
            bad = 0
            if save_path:
                torch.save({"model": model.state_dict(), "best_val_f1": best}, save_path)
        else:
            bad += 1
            if bad >= patience:
                print("✅ Early stopping")
                break

    if save_path and os.path.exists(save_path):
        ck = torch.load(save_path, map_location=device)
        model.load_state_dict(ck["model"])

    return history

def make_task_df(df_all, task_name):
    if task_name == "3class":
        keep = ["Normal","Benign","Malignant"]
    elif task_name == "normal_vs_benign":
        keep = ["Normal","Benign"]
    elif task_name == "benign_vs_malignant":
        keep = ["Benign","Malignant"]
    else:
        raise ValueError("Unknown task_name")

    task_df = df_all[df_all["label"].isin(keep)].copy()

    # ensure split validity; if missing a class in any split, re-split within task
    ok = True
    for sp in ["train","val","test"]:
        present = set(task_df[task_df["split"]==sp]["label"].unique())
        if set(keep) - present:
            ok = False
            break
    if not ok:
        print("⚠️ Split missing class after filtering -> re-splitting within this task.")
        task_df = split_by_group_per_class(task_df, seed=42)

    class_names = keep[:]
    label_to_y = {c:i for i,c in enumerate(class_names)}
    y_to_label = {i:c for c,i in label_to_y.items()}
    return task_df, class_names, label_to_y, y_to_label

def make_loaders(task_df, label_to_y, batch=32):
    df_tr = task_df[task_df["split"]=="train"].copy()
    df_va = task_df[task_df["split"]=="val"].copy()
    df_te = task_df[task_df["split"]=="test"].copy()

    ds_tr = LungDataset(df_tr, label_to_y, train_tf)
    ds_va = LungDataset(df_va, label_to_y, eval_tf)
    ds_te = LungDataset(df_te, label_to_y, eval_tf)

    # class weights + sampler
    ys = df_tr["label"].map(label_to_y).values
    counts = np.bincount(ys, minlength=len(label_to_y))
    class_weights = counts.sum() / np.maximum(counts, 1)
    sample_w = class_weights[ys]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)
    loss_w = torch.tensor(class_weights, dtype=torch.float32).to(device)

    train_loader = DataLoader(ds_tr, batch_size=batch, sampler=sampler, num_workers=0, pin_memory=False)
    val_loader   = DataLoader(ds_va, batch_size=batch, shuffle=False, num_workers=0, pin_memory=False)
    test_loader  = DataLoader(ds_te, batch_size=batch, shuffle=False, num_workers=0, pin_memory=False)

    return (df_tr, df_va, df_te), (train_loader, val_loader, test_loader), loss_w

@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    probs_all, y_all, paths_all = [], [], []
    for x,y,paths in tqdm(loader, desc="predict", leave=False):
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_all.append(probs)
        y_all.append(y.numpy())
        paths_all.extend(paths)
    probs_all = np.vstack(probs_all)
    y_all = np.concatenate(y_all)
    y_pred = np.argmax(probs_all, axis=1)
    return y_all, y_pred, probs_all, paths_all

def evaluate_and_save(task_title, model, test_loader, class_names, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_pred, probs, paths = predict_all(model, test_loader)

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    cm  = confusion_matrix(y_true, y_pred)

    rep = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    rep_df = pd.DataFrame(rep).T
    rep_df.to_csv(out_dir / "classification_report.csv")

    pred_df = pd.DataFrame({
        "cached_path": paths,
        "y_true": y_true,
        "y_pred": y_pred,
        "true_label": [class_names[i] for i in y_true],
        "pred_label": [class_names[i] for i in y_pred],
    })
    for i, cn in enumerate(class_names):
        pred_df[f"prob_{cn}"] = probs[:, i]
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    metrics = {
        "task": task_title,
        "accuracy": float(acc),
        "macro_f1": float(mf1),
        "support": {class_names[i]: int((y_true==i).sum()) for i in range(len(class_names))}
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"✅ {task_title} | Acc={acc:.4f} | MacroF1={mf1:.4f}")
    display(rep_df)  # precision/recall/f1 table

    plot_confmat(cm, class_names, f"{task_title} Confusion Matrix", save_path=out_dir / "confmat.png")

    if len(class_names)==2:
        plot_roc_pr(y_true, probs[:,1], task_title, out_dir)
    else:
        plot_roc_pr(y_true, probs, task_title, out_dir)

    return metrics, rep_df

def run_experiment(task_name, df_all, max_epochs=15):
    task_df, class_names, label_to_y, y_to_label = make_task_df(df_all, task_name)
    (df_tr, df_va, df_te), (train_loader, val_loader, test_loader), loss_w = make_loaders(task_df, label_to_y)

    if task_name in ["3class", "normal_vs_benign"]:
        model_name = "resnet18"
        model = build_resnet18(num_classes=len(class_names), dropout=0.30).to(device)
    else:
        model_name = "efficientnet_b0"
        model = build_effb0(num_classes=len(class_names), dropout=0.35).to(device)

    exp_dir = EXP_ROOT / f"{task_name}_{model_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = exp_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    task_df.to_csv(exp_dir / "metadata_with_splits.csv", index=False)
    print("\n==============================")
    print("✅ Experiment:", exp_dir)
    print(pd.crosstab(task_df["label"], task_df["split"]))

    ckpt = exp_dir / "best_model.pt"
    history = fit_model(
        model, train_loader, val_loader,
        lr=3e-4, weight_decay=2e-4,
        max_epochs=max_epochs, patience=5,
        save_path=str(ckpt),
        class_weights=loss_w
    )

    plot_learning(history, f"{task_name}_{model_name}", out_dir)
    metrics, report_df = evaluate_and_save(f"{task_name}_{model_name}", model, test_loader, class_names, out_dir)

    with open(exp_dir / "summary.json", "w") as f:
        json.dump({"task": task_name, "model": model_name, "metrics": metrics}, f, indent=2)

    return exp_dir, metrics, report_df

EPOCHS = 15

exp1, m1, r1 = run_experiment("3class", df, max_epochs=EPOCHS)
exp2, m2, r2 = run_experiment("normal_vs_benign", df, max_epochs=EPOCHS)
exp3, m3, r3 = run_experiment("benign_vs_malignant", df, max_epochs=EPOCHS)

summary_df = pd.DataFrame([
    {"task": m1["task"], "accuracy": m1["accuracy"], "macro_f1": m1["macro_f1"]},
    {"task": m2["task"], "accuracy": m2["accuracy"], "macro_f1": m2["macro_f1"]},
    {"task": m3["task"], "accuracy": m3["accuracy"], "macro_f1": m3["macro_f1"]},
])

summary_path = EXP_ROOT / f"ALL_TASKS_SUMMARY_{time.strftime('%Y%m%d_%H%M%S')}.csv"
summary_df.to_csv(summary_path, index=False)

print("\n✅ ALL DONE")
print("Saved summary:", summary_path)
display(summary_df)

import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import math, re

def find_latest_experiment_folders(exp_root: Path, task_prefix: str, top_k=1):
    candidates = [p for p in exp_root.iterdir() if p.is_dir() and p.name.startswith(task_prefix)]
    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[:top_k]

def load_img_for_display(path, img_size=224):
    img = Image.open(path).convert("RGB").resize((img_size, img_size))
    return np.array(img)

def make_prediction_grid(pred_csv: Path, out_png: Path, title: str,
                         n_correct=8, n_wrong=8, img_size=224):
    dfp = pd.read_csv(pred_csv)

    required = {"cached_path", "true_label", "pred_label"}
    if not required.issubset(set(dfp.columns)):
        print(f"⚠️ Missing required columns in {pred_csv.name}. Found columns:", dfp.columns.tolist())
        return

    dfp["correct"] = (dfp["true_label"] == dfp["pred_label"])

    prob_cols = [c for c in dfp.columns if c.startswith("prob_")]
    if prob_cols:
        dfp["conf"] = dfp[prob_cols].max(axis=1)
    else:
        dfp["conf"] = np.nan

    df_correct = dfp[dfp["correct"] == True].sort_values("conf", ascending=False)
    df_wrong   = dfp[dfp["correct"] == False].sort_values("conf", ascending=False)

    sel = []
    if len(df_correct) > 0:
        sel.append(df_correct.head(n_correct))
    if len(df_wrong) > 0:
        sel.append(df_wrong.head(n_wrong))

    if len(sel) == 0:
        print(f"⚠️ No rows to display for {pred_csv}")
        return

    df_sel = pd.concat(sel).drop_duplicates(subset=["cached_path"]).reset_index(drop=True)
    n = len(df_sel)

    cols = 4
    rows = math.ceil(n / cols)

    fig = plt.figure(figsize=(14, 3.6 * rows))
    for i in range(n):
        row = df_sel.iloc[i]
        img = load_img_for_display(row["cached_path"], img_size=img_size)

        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        plt.axis("off")

        conf_txt = ""
        if not np.isnan(row["conf"]):
            conf_txt = f"\nConf: {row['conf']:.2f}"

        plt.title(f"True: {row['true_label']}\nPred: {row['pred_label']}{conf_txt}", fontsize=10)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.show()
    print("✅ Saved:", out_png)

latest_3class = find_latest_experiment_folders(EXP_ROOT, "3class_", top_k=1)
latest_nvb    = find_latest_experiment_folders(EXP_ROOT, "normal_vs_benign_", top_k=1)
latest_bvm    = find_latest_experiment_folders(EXP_ROOT, "benign_vs_malignant_", top_k=1)

targets = []
if latest_3class: targets.append(("3-class (ResNet18)", latest_3class[0]))
if latest_nvb:    targets.append(("Normal vs Benign (ResNet18)", latest_nvb[0]))
if latest_bvm:    targets.append(("Benign vs Malignant (EffB0)", latest_bvm[0]))

print("Found experiment folders:")
for name, folder in targets:
    print("-", name, "->", folder)

for name, folder in targets:
    pred_csv = folder / "outputs" / "predictions.csv"
    if not pred_csv.exists():
        print(f"⚠️ predictions.csv not found for {name}: {pred_csv}")
        continue

    out_png = folder / "outputs" / "prediction_examples_grid.png"
    make_prediction_grid(
        pred_csv=pred_csv,
        out_png=out_png,
        title=f"{name} - Prediction Examples (Correct + Wrong)",
        n_correct=8,
        n_wrong=8,
        img_size=224
    )