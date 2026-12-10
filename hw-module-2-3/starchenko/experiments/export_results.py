#!/usr/bin/env python3
"""Copy aggregate results into results/ (committed). Customer ids are cut to 8 characters;
no per-user lists, prompts or raw answers are committed.
Usage: python export_results.py OUTPUTS_DIR RAW_DIR COURSE_RANKER_DIR
"""
import json
import re
import shutil
import sys
from pathlib import Path

from common_s3 import RESULTS


def cut_ids(obj):
    if isinstance(obj, dict):
        return {cut_ids(k): cut_ids(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cut_ids(v) for v in obj]
    if isinstance(obj, str):
        return re.sub(r'\b([0-9A-F]{8})[0-9A-F]{8,}\b', r'\1', obj)
    return obj


def main():
    outputs, raw_dir, course = map(Path, sys.argv[1:4])
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in ('dev_metrics.json', 'build_summary.json', 'check_against_hw2.json',
                 'leakage_truncation.json'):
        src = outputs / 'dev' / name
        if src.exists():
            data = json.loads(src.read_text(encoding='utf-8'))
            (RESULTS / name).write_text(json.dumps(cut_ids(data), indent=1), encoding='utf-8')
    shutil.copy(raw_dir / 'run_meta.json', RESULTS / 'llm_run_meta.json')
    demo = RESULTS / 'demo_starter'
    for run in sorted((outputs / 'demo').iterdir()):
        if run.is_dir():
            (demo / run.name).mkdir(parents=True, exist_ok=True)
            for name in ('metrics.json', 'console.txt'):
                if (run / name).exists():
                    shutil.copy(run / name, demo / run.name / name)
    if (outputs / 'demo' / 'starter_wallclock_seconds.json').exists():
        shutil.copy(outputs / 'demo' / 'starter_wallclock_seconds.json', demo)
    cr = RESULTS / 'course_llmrank'
    cr.mkdir(parents=True, exist_ok=True)
    for name in ('metrics.json', 'run_manifest.json', 'course_ranker_summary.json'):
        if (course / name).exists():
            data = (course / name).read_text(encoding='utf-8')
            (cr / name).write_text(cut_ids(data), encoding='utf-8')
    print('exported to', RESULTS)


if __name__ == '__main__':
    main()
