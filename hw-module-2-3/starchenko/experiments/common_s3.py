"""Session 3 (Starchenko) paths and the development protocol.

The development protocol is fixed before any comparison (Session 2 report, "Next controlled
experiment"): the nine quarterly cutoffs of Session 1, all warm as-of customers of the starter
(select_users 'warm', limit 0), a 30-day window, repeats allowed. The HW2 teaching sample is
the first 100 of them at 2021-06-01. Users are never selected by future purchases.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S3 = HERE.parent                                   # hw-module-2-3/starchenko
REPO = S3.parent.parent                            # team repository root
STARTER_PATH = S3.parent / 'course' / 'far-trans' / 'starter.py'   # dryjins/RecSys-LLMs@86df0e8
HW2_CODE = REPO / 'hw-module-2-2' / 'starchenko' / 'experiments'   # Session 2 code, unchanged
RESULTS = S3 / 'results'

DEV_CUTOFFS = ('2020-09-01', '2020-12-01', '2021-03-01', '2021-06-01', '2021-09-01',
               '2021-12-01', '2022-03-01', '2022-06-01', '2022-09-01')
TEAM_TEST_CUTOFFS = DEV_CUTOFFS[3:]                # the six cutoffs Kosychev reports on
DEMO_CUTOFF, DEMO_USERS, HORIZON_DAYS, K = '2021-06-01', 100, 30, 10

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HW2_CODE))


def load_starter():
    spec = importlib.util.spec_from_file_location('provided_far_trans_starter', STARTER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def protocol_hash(data_dir, cutoff, users, assets, end, candidate_count=767, cohort='warm'):
    """The protocol hash the starter CLI (main(), lines 327-342) writes for these settings.

    Checked against the starter's own protocol.json of the HW2 run (100 users, 767 candidates).
    """
    import hashlib
    import json
    protocol = {'teaching_defaults_not_official_grading_protocol': True,
                'cutoff': cutoff, 'end_exclusive': end,
                'users': list(users), 'cohort_selection': cohort,
                'eligible_assets': sorted(assets), 'exclude_seen': False,
                'candidate_count': candidate_count, 'k': 10,
                'empty_truth_policy': 'zero in primary mean; nonempty mean also reported',
                'initial_positions': 'excluded', 'duplicate_policy': 'exact full rows only',
                'profile_use': 'display only in classical baselines',
                'asset_feature_fields': ['assetCategory', 'assetSubCategory', 'sector',
                                         'industry', 'marketID']}
    protocol['source_sha256'] = {
        name: hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest()
        for name in ('transactions.csv', 'asset_information.csv',
                     'customer_information.csv', 'close_prices.csv')}
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
