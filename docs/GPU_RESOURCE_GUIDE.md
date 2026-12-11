# MAYA Free GPU Training Resource Guide

## 1. Budget & Policy Constraints
- **Budget:** ₹0 out-of-pocket.
- **No payment cards, no billing activation, AWS strictly excluded.**
- **Approval Gate:** External GPU sessions and dataset downloads must only be launched with explicit owner approval.

---

## 2. Verified Zero-Cost GPU Resource Comparison

| Platform | GPU Hardware | Credit Card Required | Verification | Quotas & Session Limits | Suitability for MAYA |
|---|---|---|---|---|---|
| **Kaggle Notebooks** | Dual NVIDIA **T4 x2** (2 x 16 GB VRAM) *(P100 retired)* | No | Mandatory phone verification | ~30 GPU hours/week (1:1 consumption); max 12 hours per interactive/background session; `/kaggle/working` disk limit ~20 GB per session | **Primary Target** for Stage 2 (`small`, ~38.3M params) pretraining & SFT with periodic `.pt` resume checkpoints. |
| **Google Colab (Free)** | Single NVIDIA T4 (16 GB VRAM) | No | Google account | Dynamic unpublished weekly quota; max 12h session; ~90 min idle disconnect | Good secondary prototyping / single-T4 SFT fine-tuning; save checkpoints directly to Google Drive. |
| **Lightning AI Studios** | Shared / T4 GPU free credit pool | No | Account phone/email check | Free tier gives ~15–22 free GPU hours/month equivalent + CPU studio (~4h auto-sleep) | Viable fallback SFT workspace, too limited in monthly GPU hours for multi-hundred-million-token pretraining. |
| **Hugging Face ZeroGPU** | Shared H200 slices | No | HF account | **5 minutes/day** free tier quota (60s per function call) | **Unsuitable for LLM training**; only useful for short Gradio inference demos. |

---

## 3. Realistic Memory & Compute Feasibility (Computed via `MayaModelConfig.estimate_training_memory_mb`)

| Preset | Untied Params | FP16 Batch / Seq / Grad-Check | Estimated VRAM / GPU | FP32 Export Size | Est. Hours / 50M Tokens | Kaggle T4 x2 Assessment |
|---|---|---|---|---|---|---|
| `small-48m-kaggle-t4` | `38,281,728` (~38.3M) | `bs=4, accum=4, seq=1024, gc=False` | **`2,568.13 MB`** (2.51 GB) | `146.03 MB` | `~0.77 hrs` (~11.8 hrs for ~766M Chinchilla tokens) | **Realistic & feasible** within 1–2 Kaggle sessions. |
| `base-160m-kaggle-t4` | `127,421,184` (~127.4M) | `bs=2, accum=8, seq=2048, gc=True` | **`4,657.09 MB`** (4.55 GB) | `486.07 MB` | `~1.85 hrs` (~94 hrs for ~2.55B Chinchilla tokens) | Fits VRAM with `--grad-checkpoint`, but full Chinchilla pretraining exceeds weekly 30h quota (~3–4 weeks of multi-session resume). |

---

## 4. Kaggle Checkpointing & Export Workflow
1. Always set `--save-every-steps 50` so unexpected session timeouts lose minimal progress.
2. Save finalized checkpoints via `CheckpointManager` (`weights.npz` + `tokenizer.json` + `config.json` + `manifest.json` with SHA-256).
3. Download the compressed checkpoint folder from `/kaggle/working/maya_checkpoints/` before session termination or persist into a private Kaggle Dataset output version for multi-session `--resume-from`.
