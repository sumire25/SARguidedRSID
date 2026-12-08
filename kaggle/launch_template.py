"""Copy-paste Kaggle Notebook launcher cell for parallel thesis experiments.

Instructions for any Kaggle session (Single GPU: P100 or T4):
1. Attach dataset: MRSHaze (markosumire/mrshaze)
2. Enable GPU (P100 or single T4 — do NOT enable multi-GPU) + Internet ON
3. (Optional) Add Kaggle Secret `WANDB_API_KEY` for live dashboard tracking
   (If omitted, training still runs cleanly and saves results_light_*.zip!)
4. Set CONFIG and SEED below and click "Save & Run All (Commit)"!
"""
import os
import subprocess
import sys

# === EDIT ONLY THESE LINES PER EXPERIMENT ===
CONFIG = "configs/e4r_twostage_restricted.yaml"   # e0..e7 or e_final_composite_150ep
SEED = 42                                # 42 (Wave 1), 123 or 456 (Wave 2 multi-seed)
WANDB_ENTITY = "msumirer-epcc"           # Your W&B team/entity (from Quickstart)
# === FOR 150-EPOCH CHAINED RUNS ONLY ===
RESUME_PATH = None        # e.g. "/kaggle/input/<session1-output>/runs/e_final_s42/last.pt"
STOP_AFTER_EPOCH = None   # Session 1: set 80 (with SKIP_EVAL=True); Session 2: set None
SKIP_EVAL = False
# ================================================

REPO_URL = "https://github.com/sumire25/SARguidedRSID.git"
BRANCH = "thesis-framework"
REPO_DIR = "/kaggle/working/SARguidedRSID"

# Forward WANDB_API_KEY from Kaggle Secrets into env (optional; runs offline if absent)
try:
    from kaggle_secrets import UserSecretsClient
    _wb_key = UserSecretsClient().get_secret("WANDB_API_KEY")
    if _wb_key:
        os.environ["WANDB_API_KEY"] = _wb_key.strip()
        print("[Launcher] Loaded WANDB_API_KEY from Kaggle Secrets.", flush=True)
except Exception:
    print("[Launcher] WANDB_API_KEY secret not attached; will run with local logging.", flush=True)

# Optional LPIPS install for DehazeMamba Table II parity (never fails run if offline)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips"], check=False)

if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "fetch", "--depth", "1", "origin", BRANCH], cwd=REPO_DIR, check=True)
    subprocess.run(["git", "checkout", BRANCH], cwd=REPO_DIR, check=True)
    subprocess.run(["git", "reset", "--hard", f"origin/{BRANCH}"], cwd=REPO_DIR, check=True)

cmd = [
    sys.executable, "-u", f"{REPO_DIR}/kaggle/worker.py",
    "--repo-url", REPO_URL,
    "--branch", BRANCH,
    "--repo-dir", REPO_DIR,
    "--use-local-repo",
    "--config", CONFIG,
    "--seed", str(SEED),
    "--max-hours", "10.5",
    "--wandb-project", "sar-guided-rsid",
]
if WANDB_ENTITY:
    cmd.extend(["--wandb-entity", WANDB_ENTITY])
if RESUME_PATH:
    cmd.extend(["--resume", RESUME_PATH])
if STOP_AFTER_EPOCH is not None:
    cmd.extend(["--stop-after-epoch", str(STOP_AFTER_EPOCH)])
if SKIP_EVAL:
    cmd.append("--skip-eval")

print("Launching:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
