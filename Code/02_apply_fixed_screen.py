"""Apply only the frozen rule to verified metrics; no clinical-group joins."""
from pathlib import Path
import json
import runpy
H = runpy.run_path(str(Path(__file__).with_name('01_freeze_screen.py')), run_name='helpers')
ROOT, OUT, S25 = [H[k] for k in ['ROOT', 'OUT', 'S25']]; H['setup']()
import numpy as np
import pandas as pd


def main():
    H['verify'](); cfg = H['config'](); d = OUT / '01_trial_decisions'
    terminal = d / 'SCREEN_STATUS.json'; assert not terminal.exists()
    limits = cfg['thresholds_assumed_uV']; counts = []
    for case in cfg['cases']:
        sub = case['subject']; source = S25 / '01_candidate_evidence' / sub
        dest = d / sub; dest.mkdir(exist_ok=True)
        table = pd.read_csv(source / 'exact_candidate_trial_membership.csv')
        with np.load(source / 'current_preICA_metric_arrays.npz') as a:
            ptp = a['PTP_uV'].max(axis=1); step = a['local_block_step_uV'].max(axis=1)
            proxy = a['frontal_proxy_PTP_uV']; fast = np.quantile(a['fast_RMS_uV'], .9, axis=1)
        table.insert(0, 'subject', sub)
        table['max57_PTP_uV'] = ptp; table['max57_local_block_step_uV'] = step
        table['frontal_proxy_PTP_uV'] = proxy; table['p90_57_fast_RMS_uV'] = fast
        table['reject_channel_PTP'] = ptp > limits['maximum_channel_PTP']
        table['reject_local_block_step'] = step > limits['maximum_local_block_step']
        table['reject_frontal_scalp_contrast'] = proxy > limits['frontal_scalp_contrast_PTP']
        flags = table[['reject_channel_PTP', 'reject_local_block_step', 'reject_frontal_scalp_contrast']].to_numpy()
        table['rejection_bitmask'] = flags @ np.array([1, 2, 4])
        table['retained_by_fixed_screen'] = ~flags.any(axis=1)
        table['approved_for_modeling'] = False
        table.to_csv(dest / 'all_candidate_epoch_decisions.csv', index=False)
        keep = table.retained_by_fixed_screen.to_numpy(); conditions = table.behavior_congruency.to_numpy()
        np.savez_compressed(dest / 'exact_subset_indices.npz', retained_rows0=np.flatnonzero(keep),
            rejected_rows0=np.flatnonzero(~keep), candidate_index0=table.candidate_index0.to_numpy(), retained_mask=keep)
        after = [int((keep & (conditions == c)).sum()) for c in [1, 2]]
        counts.append({'subject': sub, 'n_before': len(table), 'n_after': int(keep.sum()),
            'n_condition1_before': int((conditions == 1).sum()), 'n_condition2_before': int((conditions == 2).sum()),
            'n_condition1_after': after[0], 'n_condition2_after': after[1],
            'n_rejected': int((~keep).sum()), 'n_reject_channel_PTP': int(flags[:, 0].sum()),
            'n_reject_local_block_step': int(flags[:, 1].sum()), 'n_reject_frontal_scalp_contrast': int(flags[:, 2].sum()),
            'count_feasible_after': bool(keep.sum() >= 100 and min(after) >= 40),
            'approved_for_modeling': False, 'legacy_hold_cleared': False})
    table = pd.DataFrame(counts); table.to_csv(d / 'all107_counts_before_group_join.csv', index=False)
    assert len(table) == 107 and table.n_before.sum() == 26686
    H['save'](terminal, {'status': 'COMPLETED_ONE_FIXED_SCREEN_BEFORE_GROUP_JOIN', 'n_cases': 107,
        'n_trials_before': int(table.n_before.sum()), 'n_trials_after': int(table.n_after.sum()),
        'n_count_feasible_after': int(table.count_feasible_after.sum()), 'n_parameter_conditions_tested': 1,
        'n_approved_for_modeling': 0, 'producer_sha256': H['sha'](Path(__file__))})
    H['verify'](); print(json.dumps(json.loads(terminal.read_text()), indent=2), flush=True)


if __name__ == '__main__':
    main()
