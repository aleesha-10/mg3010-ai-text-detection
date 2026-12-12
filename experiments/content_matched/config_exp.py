"""Shared settings for the content-matched experiment. Import this at the top of every
script in experiments/content_matched/src/. Reuses the root config (SEED, N_BOOTSTRAP, DPI,
FIG_STYLE) so results stay comparable with the main pipeline; defines experiment-local paths
only. Never modifies or writes into the root data/, tables/ or figures/ directories."""
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXP_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
import config as root_config  # noqa: E402

SEED = root_config.SEED
N_BOOTSTRAP = root_config.N_BOOTSTRAP
ALPHA = root_config.ALPHA
DPI = root_config.DPI
FIG_STYLE = root_config.FIG_STYLE

ROOT_DATA_CLEAN = root_config.DATA_CLEAN            # read-only: existing own_corpus.csv etc.
ROOT_TABLES = root_config.TAB_DIR                   # read-only: existing tables/top_features.csv etc.

CACHE_DIR = EXP_ROOT / "cache"                      # resumable JSONL generation cache (gitignored)
DATA_RAW = EXP_ROOT / "data" / "raw"                # gitignored
DATA_CLEAN = EXP_ROOT / "data" / "clean"
TAB_DIR = EXP_ROOT / "tables"
FIG_DIR = EXP_ROOT / "figures"

INVOLVEMENT_LEVELS = ["polish", "rewrite", "scratch"]
