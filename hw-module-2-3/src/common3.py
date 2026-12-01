"""HW3 paths and shared pieces. Reuses the HW2 code in ../hw-module-2-2/src unchanged.

The course code lives in course/ as byte-identical copies of dryjins/RecSys-LLMs@86df0e8
(project/far-trans = the starter, project/far-trans-llm = the provided LLM baselines).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent              # hw-module-2-3/
HW2 = ROOT.parent / 'hw-module-2-2'
sys.path.insert(0, str(HW2 / 'src'))

from common import (DATA, DEMO_CUTOFF, DEMO_USERS, DEV_CUTOFFS, HORIZON_DAYS,  # noqa: E402,F401
                    asset_text, file_sha, text_sha)

COURSE = ROOT / 'course'
STARTER_PATH = COURSE / 'far-trans' / 'starter.py'
COURSE_LLM = COURSE / 'far-trans-llm'
KAGGLE = ROOT / 'kaggle'
PROMPTS_FILE = KAGGLE / 'input' / 'paraphrase_prompts.json'
GEN_DIR = KAGGLE / 'output'
HW2_EMBED_DIR = HW2 / 'kaggle' / 'output'                  # Qwen3-Embedding / mE5 vectors (HW2)
OUT = ROOT / 'outputs'

# Development split, fixed before any HW3 comparison (pre-registered in the HW2 report):
# lambda is chosen on the three earliest cutoffs, all claims use the six later ones.
TUNE_CUTOFFS = DEV_CUTOFFS[:3]
TEST_CUTOFFS = DEV_CUTOFFS[3:]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_starter():
    return _load('provided_far_trans_starter', STARTER_PATH)


def load_course_encoder():
    """The provided encoder.py; its own imports (data_adapter, runtime) resolve from its folder."""
    if str(COURSE_LLM) not in sys.path:
        sys.path.insert(0, str(COURSE_LLM))
    return _load('provided_llmrec_encoder', COURSE_LLM / 'encoder.py')
