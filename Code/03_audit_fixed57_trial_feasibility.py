"""Count fixed57 pre-ICA trials after masks are frozen, without group labels."""
from pathlib import Path
from datetime import datetime, timezone
import json
import runpy
import gc
H = runpy.run_path(str(Path(__file__).with_name('01_freeze_cohort_audit.py')), run_name='helpers')
ROOT, OUT, AUDIT = [H[k] for k in ['ROOT', 'OUT', 'AUDIT']]; H['setup']()
import numpy as np
import pandas as pd
import mne
from threadpoolctl import threadpool_limits


def task_rule(c):
    return (c.behavior_accuracy.eq(1) & c.behavior_RT_ms.ge(100) & c.behavior_congruency.isin([1, 2])
        & c.n_behavior_candidates.eq(1) & c.n_response_markers.eq(1)
        & c.RT_error_ms.abs().round(6).le(10) & ~c.epoch_outside_recording.astype(bool)
        & ~c.epoch_crosses_internal_boundary.astype(bool)).to_numpy(bool)


def count_fields(keep, conditions, tag):
    return {tag + '_total': int(keep.sum()), tag + '_condition1': int((keep & (conditions == 1)).sum()),
        tag + '_condition2': int((keep & (conditions == 2)).sum())}


def feasible(counts, tag):
    return bool(counts[tag + '_total'] >= 100 and counts[tag + '_condition1'] >= 40 and counts[tag + '_condition2'] >= 40)


def main():
    H['verify'](); cfg = H['config'](); maskdir = OUT / '01_source_masks'
    mask_status = json.loads((maskdir / 'MASKS_FROZEN_STATUS.json').read_text())
    assert mask_status['n_sources'] == 147 and not mask_status['clinical_metadata_loaded']
    assert H['sha'](maskdir / 'MASK_SHA256.csv') == mask_status['manifest_sha256']
    for row in H['rows'](maskdir / 'MASK_SHA256.csv'):
        assert H['sha'](ROOT / row['path']) == row['sha256']
    out = OUT / '02_trial_feasibility'; terminal = out / 'TRIAL_COUNTS_FROZEN_STATUS.json'
    assert not terminal.exists()
    H['check_files']([AUDIT / 'trial_alignment_candidates.csv'])
    timing = pd.read_csv(AUDIT / 'trial_alignment_candidates.csv', low_memory=False)
    reviews = json.loads((H['OLD'] / 'reviewed_bad_channels.json').read_text())['subjects']
    states = []
    with threadpool_limits(limits=2):
        for index, case in enumerate(cfg['cases']):
            sub = case['subject']; d = out / sub; d.mkdir(parents=True, exist_ok=True)
            status_path = d / 'TRIAL_STATUS.json'
            if status_path.exists():
                state = json.loads(status_path.read_text())
                assert state['producer_sha256'] == H['sha'](Path(__file__))
                states.append(state); continue
            source_state = json.loads((maskdir / sub / 'SOURCE_MASK_STATUS.json').read_text())
            assert H['sha'](ROOT / source_state['mask_path']) == source_state['mask_sha256']
            masks = np.load(ROOT / source_state['mask_path']); segments = masks['segments']
            base, restricted = masks['base_BAD'], masks['restricted_BAD']
            c = timing[timing.subject.eq(sub) & timing.behavior_row0.ge(0)].copy().reset_index(drop=True)
            c['candidate_index0'] = np.arange(len(c))
            centers = np.rint(c.s1_sample0.to_numpy()).astype(int)
            np.testing.assert_allclose(centers, c.s1_sample0, atol=1e-8, rtol=0)
            left, right = centers - 100, centers + 401
            within = (left >= 0) & (right <= len(base))
            same_segment = np.array([any(a <= l and r <= b for a, b in segments) for l, r in zip(left, right)], bool)
            valid = within & same_segment
            before = np.zeros(len(c), bool); after = np.zeros(len(c), bool)
            prefix0 = np.r_[0, np.cumsum(base, dtype=np.int64)]; prefix1 = np.r_[0, np.cumsum(restricted, dtype=np.int64)]
            before[valid] = (prefix0[right[valid]] - prefix0[left[valid]]) == 0
            after[valid] = (prefix1[right[valid]] - prefix1[left[valid]]) == 0
            task = task_rule(c)
            conditions = c.behavior_congruency.to_numpy()
            ptp = np.full((len(c), 57), np.nan); signal = np.zeros(len(c), bool)
            flagged = []; pre_exists = case['preICA_path'] is not None
            if pre_exists:
                path = ROOT / case['preICA_path']; H['check_files']([path])
                raw = mne.io.read_raw_fif(path, preload=False, verbose='error')
                assert raw.n_times == len(base) and raw.first_samp == 0 and raw.info['sfreq'] == 500 and not raw.info['projs']
                np.testing.assert_allclose([raw.info['highpass'], raw.info['lowpass']], [.1, 40], atol=1e-7, rtol=0)
                flagged = sorted(set(raw.info['bads']).intersection(cfg['channels']))
                assert flagged == sorted(set(reviews[sub]['bads']).intersection(cfg['channels']))
                picked = raw.get_data(picks=[raw.ch_names.index(ch) for ch in cfg['channels']])
                assert np.isfinite(picked).all()
                picked -= picked.mean(axis=0, keepdims=True)
                for i in np.flatnonzero(valid):
                    ptp[i] = np.ptp(picked[:, left[i]:right[i]], axis=1) * 1e6
                maximum = np.full(len(c), np.nan); minimum = np.full(len(c), np.nan)
                maximum[valid] = ptp[valid].max(axis=1); minimum[valid] = ptp[valid].min(axis=1)
                signal = valid & (maximum <= 200) & (minimum >= .5)
                del raw, picked; gc.collect()
            else:
                maximum = minimum = np.full(len(c), np.nan)
            ledger = c.copy()
            ledger['epoch_sample_start0'] = left; ledger['epoch_sample_stop_exclusive'] = right
            ledger['within_recording'] = within; ledger['within_single_source_segment'] = same_segment
            ledger['task_rule_before_annotation'] = task; ledger['base_annotation_pass'] = before
            ledger['restricted_annotation_pass'] = after; ledger['signal_QC_assessed'] = pre_exists & valid
            ledger['fixed57_signal_QC_pass'] = signal; ledger['max57_PTP_uV'] = maximum; ledger['min57_PTP_uV'] = minimum
            ledger['primary_task_annotation_before'] = task & before
            ledger['primary_task_annotation_after'] = task & after
            ledger['primary_fixed57_QC_before'] = task & before & signal
            ledger['primary_fixed57_QC_after'] = task & after & signal
            ledger.to_csv(d / 'all_mapped_trial_decisions.csv', index=False)
            np.savez_compressed(d / 'all57_trial_PTP_uV.npz', channel_names=np.array(cfg['channels']),
                candidate_index0=np.arange(len(c)), valid_epoch=valid, PTP_uV=ptp)
            state = {'subject': sub, 'n_mapped_candidates': len(c), 'saved_preICA_stream_available': pre_exists,
                'n_previously_flagged_channels_in_fixed57': len(flagged), 'previously_flagged_channels_in_fixed57': ';'.join(flagged),
                'identity_hold': case['unresolved_identity_hold'], 'persistent_quarantine': case['persistent_signal_quarantine'],
                'count_QC_assessed': pre_exists, 'clinical_metadata_loaded': False,
                'producer_sha256': H['sha'](Path(__file__)), 'approved_for_modeling': False}
            state.update(count_fields(task, conditions, 'task_before_annotation'))
            state.update(count_fields(task & before, conditions, 'task_annotation_before'))
            state.update(count_fields(task & after, conditions, 'task_annotation_after'))
            if pre_exists:
                state.update(count_fields(task & before & signal, conditions, 'fixed57_QC_before'))
                state.update(count_fields(task & after & signal, conditions, 'fixed57_QC_after'))
                state['count_feasible_before'] = feasible(state, 'fixed57_QC_before')
                state['count_feasible_after'] = feasible(state, 'fixed57_QC_after')
            else:
                for tag in ['before', 'after']:
                    for field in ['total', 'condition1', 'condition2']:
                        state[f'fixed57_QC_{tag}_{field}'] = None
                    state['count_feasible_' + tag] = None
            H['save'](status_path, state); states.append(state)
            if (index + 1) % 10 == 0 or index == 146:
                print(f'{index + 1}/147 trial-feasibility records complete; no clinical metadata loaded.', flush=True)
            del c, ledger, ptp, masks; gc.collect()
    pd.DataFrame(states).to_csv(out / 'all147_label_independent_trial_counts.csv', index=False)
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'TRIAL_COUNTS_SHA256.csv')
    manifest = out / 'TRIAL_COUNTS_SHA256.csv'
    H['write_rows'](manifest, [{'path': str(p.relative_to(ROOT)), 'sha256': H['sha'](p), 'bytes': p.stat().st_size} for p in files])
    H['save'](terminal, {'status': 'ALL147_TRIAL_RECORDS_FROZEN_BEFORE_CLINICAL_JOIN', 'n_sources': 147,
        'n_saved_streams_assessed': sum(s['saved_preICA_stream_available'] for s in states),
        'n_unassessed_identity_cases': sum(not s['saved_preICA_stream_available'] for s in states),
        'clinical_metadata_loaded': False, 'mask_manifest_sha256': H['sha'](maskdir / 'MASK_SHA256.csv'),
        'trial_manifest_sha256': H['sha'](manifest), 'n_pinned_trial_artifacts': len(files),
        'producer_sha256': H['sha'](Path(__file__)), 'frozen_utc': datetime.now(timezone.utc).isoformat()})
    H['verify'](); assert not list((ROOT / 'second paper ssl/Text').iterdir())
    print(json.dumps(json.loads(terminal.read_text()), indent=2), flush=True)


if __name__ == '__main__':
    main()
