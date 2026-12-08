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
CONFIG = "configs/e_final_composite_150ep.yaml"  # e_final_composite_150ep | e_final_30ep | e2_sar_rgb_csam | e_ctrl_csam_150ep
SEED = 42                                        # 42 (main), 123 or 456 (3-seed stability)
WANDB_ENTITY = "msumirer-epcc"                   # Your W&B team/entity
MAX_HOURS = 10.0                                 # Hard safety stop (< 12h Kaggle limit) so outputs ALWAYS save cleanly!
# === FOR CHAINED 150-EPOCH RUNS ONLY ===
RESUME_PATH = None        # Session 2/3: "/kaggle/input/<prev-session>/runs/e_final_composite_150ep_s42/last.pt"
STOP_AFTER_EPOCH = None   # Optional cap (e.g. 50 or 100); or leave None to let MAX_HOURS=10.0 stop cleanly!
SKIP_EVAL = False         # Set True on Session 1 & Session 2; set False on final Session 3!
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
    "--max-hours", str(MAX_HOURS),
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
