# MAYA Model Training Strategy & Execution Guide

## 1. Staged Training Progression

| Stage | Target Preset | Exact Params (Untied) | Hardware Target | Status | Purpose |
|---|---|---|---|---|---|
| **Stage 1** | `nano-cpu` (`vocab=420`, `d=64`, `L=2`, `H=4`, `d_ff=128`, `seq=256`) | `136,000` | Local CPU (pure NumPy) | **Verified Locally** | End-to-end forward/backward, SFT masking, checkpoint SHA-256, resume state, baseline vs trained comparison. |
| **Stage 2** | `small-48m-kaggle-t4` (`vocab=16384`, `d=512`, `L=8`, `H=8`, `d_ff=1536`, `seq=1024`) | `38,281,728` (~38.3M) | Kaggle GPU T4 x2 / Colab T4 | **Engine Ready / Pending Approval** | First meaningful EN/HI/MR pretraining + SFT (~2.57 GB VRAM FP16; ~0.77 hrs per 50M tokens on T4). |
| **Stage 3** | `base-160m-kaggle-t4` (`vocab=32768`, `d=768`, `L=12`, `H=12`, `d_ff=2560`, `seq=2048`) | `127,421,184` (~127.4M) | Multi-session Kaggle T4 x2 | **Deferred Behind Stage 2** | Higher-capacity assistant once Stage 2 validates tokenizer quality, convergence, and eval metrics. |

---

## 2. Local CPU Verification & Tiny Experiment

Run Stage 1 end-to-end verification (writes outputs into gitignored `data/phase3_experiment/`):

```powershell
.\venv\Scripts\python.exe -m infrastructure.training.run_tiny_experiment
```

---

## 3. Reproducible GPU Training (`infrastructure/training/kaggle_train.py`)

Preview memory profile and GPU hour budgets locally without PyTorch or GPU access:

```powershell
.\venv\Scripts\python.exe -m infrastructure.training.kaggle_train --preset small --batch-size 4 --grad-accum 4 --dry-run-plan
.\venv\Scripts\python.exe -m infrastructure.training.kaggle_train --preset base --batch-size 2 --grad-accum 8 --grad-checkpoint --dry-run-plan
```

Execute on an approved Kaggle / Colab GPU runtime (exports verified `.npz` + `tokenizer.json` + `manifest.json` compatible with CPU inference):

```bash
python -m infrastructure.training.kaggle_train \
  --preset small \
  --dataset-dir /path/to/dataset_bundle \
  --checkpoint-dir /kaggle/working/maya_checkpoints \
  --version v0.3.0-kaggle-t4 \
  --epochs 3 \
  --batch-size 4 \
  --grad-accum 4 \
  --save-every-steps 50 \
  --early-stopping-patience 3
```

To resume after a 12-hour session interruption:

```bash
python -m infrastructure.training.kaggle_train \
  --preset small \
  --resume-from /kaggle/working/maya_checkpoints/v0.3.0-kaggle-t4_resume/latest.pt
```

---

## 4. Importing Checkpoints into Runtime
Once trained weights (`weights.npz`, `tokenizer.json`, `config.json`, `manifest.json`) are downloaded and placed under `MAYA_NATIVE_CHECKPOINT_DIR/<version>/`, activate locally via `.env`:

```env
MAYA_DEFAULT_LLM_PROVIDER=maya_native
MAYA_ALLOW_EXTERNAL_PROVIDERS=false
MAYA_NATIVE_VERSION=v0.3.0-kaggle-t4
MAYA_NATIVE_ALLOW_MICRO=false
```

`CheckpointManager.load_checkpoint(..., verify_hash=True)` validates SHA-256 checksums on every load and runs pure NumPy inference without requiring PyTorch on the serving host.
