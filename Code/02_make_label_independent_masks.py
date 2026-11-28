"""Apply the unchanged detector to139 sources; reuse eight sealed detections."""
from pathlib import Path
from datetime import datetime, timezone
import json
import runpy
import gc
H = runpy.run_path(str(Path(__file__).with_name('01_freeze_cohort_audit.py')), run_name='helpers')
ROOT, OUT, CODE, S23 = [H[k] for k in ['ROOT', 'OUT', 'CODE', 'S23']]
D = runpy.run_path(str(CODE.parent / '23_source_transient_selection/02_scan_and_measure_selection.py'), run_name='sealed_detector_helpers')
H['setup']()
import numpy as np
import pandas as pd
import mne
from threadpoolctl import threadpool_limits


def base_mask(case, raw, segments):
    bad = np.zeros(raw.n_times, bool)
    if case['existing_annotation_csv']:
        frame = pd.read_csv(ROOT / case['existing_annotation_csv'])
        for r in frame.itertuples():
            if str(r.description).upper().startswith('BAD'):
                a = max(0, round(r.onset_s * 500)); b = min(raw.n_times, round((r.onset_s + r.duration_s) * 500))
                bad[a:b] = True
    else:
        assert case['unresolved_identity_hold']
        for r in raw.annotations:
            if str(r['description']).upper().startswith('BAD'):
                a = max(0, round(r['onset'] * 500)); b = min(raw.n_times, round((r['onset'] + r['duration']) * 500))
                bad[a:b] = True
        for a, b in segments:
            bad[a:min(a + 8250, b)] = True
            bad[max(a, b - 8250):b] = True
    return bad


def main():
    H['verify'](); cfg = H['config']()
    summary = OUT / '01_source_masks'; frozen = summary / 'MASKS_FROZEN_STATUS.json'
    assert not frozen.exists()
    nb = np.load(ROOT / cfg['neighbor_indices_path']); names = cfg['channels']; states = []
    assert cfg['detector']['threshold_assumed_uV'] == 200 and cfg['guard']['half_support_samples'] == 8250
    with threadpool_limits(limits=2):
        for index, case in enumerate(cfg['cases']):
            sub = case['subject']; d = summary / sub; d.mkdir(parents=True, exist_ok=True)
            result_path = d / 'SOURCE_MASK_STATUS.json'
            if result_path.exists():
                previous = json.loads(result_path.read_text())
                assert previous['configuration_sha256'] == H['sha'](OUT / '00_protocol/cohort_audit_configuration.json')
                assert previous['producer_sha256'] == H['sha'](Path(__file__))
                assert H['sha'](ROOT / previous['mask_path']) == previous['mask_sha256']
                states.append(previous); continue
            paths = [ROOT / case[k] for k in ['source_set', 'source_fdt', 'segments']]
            if case['existing_annotation_csv']:
                paths.append(ROOT / case['existing_annotation_csv'])
            H['check_files'](paths)
            raw = mne.io.read_raw_eeglab(ROOT / case['source_set'], preload=False, verbose='error')
            assert raw.info['sfreq'] == 500 and raw.first_samp == 0
            assert set(names).issubset(raw.ch_names)
            segments = pd.read_csv(ROOT / case['segments'])[['start_sample0', 'stop_sample_exclusive']].to_numpy(int)
            boundaries = [round(r['onset'] * 500) for r in raw.annotations if str(r['description']).replace(' ', '').casefold() == 'boundary']
            cuts = np.unique(np.r_[0, boundaries, raw.n_times]); cuts = cuts[(cuts >= 0) & (cuts <= raw.n_times)]
            np.testing.assert_array_equal(segments, np.c_[cuts[:-1], cuts[1:]])
            base = base_mask(case, raw, segments)
            if case['prior_diagnostic_mask_available']:
                source_dir = S23 / '01_source_masks' / sub
                mask_path = source_dir / 'exact_sample_masks.npz'
                masks = np.load(mask_path)
                np.testing.assert_array_equal(masks['base_BAD'], base)
                np.testing.assert_array_equal(masks['segments'], segments)
                core, guard = masks['diagnostic_core'], masks['core_plus_guard']
                windows = pd.read_csv(source_dir / 'all_source_windows.csv')
                unscanned = int(sum(b - a for a, b in segments if b - a < 1000))
                scan_kind = 'EXACT_STAGE23_SOURCE_DETECTIONS_AND_MASK_REUSED'
            else:
                source_dir = d
                x = raw.get_data(picks=[raw.ch_names.index(ch) for ch in names]) * 1e6
                assert np.isfinite(x).all()
                y = D['local'](x, nb)
                core = np.zeros(raw.n_times, bool); guard = np.zeros_like(core)
                records = []; values = []; blocks = {}; unscanned = 0
                for si, (a, b) in enumerate(segments):
                    if b - a < 1000:
                        assert base[a:b].all(); unscanned += b - a; continue
                    nblocks = (b - a) // 125
                    med = np.median(y[:, a:a + nblocks * 125].reshape(57, nblocks, 125), axis=-1)
                    blocks[f'segment{si}_medians_uV'] = med; blocks[f'segment{si}_start_sample0'] = a
                    starts = list(range(int(a), int(b) - 999, 250))
                    if starts[-1] != b - 1000:
                        starts.append(int(b) - 1000)
                    for s in starts:
                        if (s - a) % 125 == 0:
                            i = (s - a) // 125; window = med[:, i:i + 8]
                        else:
                            window = np.median(y[:, s:s + 1000].reshape(57, 8, 125), axis=-1)
                        span = np.ptp(window, axis=1); ci = int(span.argmax()); flag = bool(span[ci] > 200)
                        if flag:
                            core[s:s + 1000] = True
                        records.append({'subject': sub, 'segment_index0': si, 'start_sample0': s,
                            'stop_sample_exclusive': s + 1000, 'maximum_local_block_range_uV': float(span[ci]),
                            'maximum_channel_index0': ci, 'maximum_channel': names[ci], 'flagged': flag,
                            'existing_BAD_overlap': bool(base[s:s + 1000].any())})
                        values.append(span)
                cores = D['runs'](core, segments)
                for r in cores:
                    a, b = segments[r['segment_index0']]
                    guard[max(a, r['start_sample0'] - 8250):min(b, r['stop_sample_exclusive'] + 8250)] = True
                windows = pd.DataFrame(records)
                windows.to_csv(d / 'all_source_windows.csv', index=False)
                windows[windows.flagged].to_csv(d / 'flagged_source_windows.csv', index=False)
                fields = ['segment_index0', 'start_sample0', 'stop_sample_exclusive']
                pd.DataFrame(cores, columns=fields).to_csv(d / 'merged_diagnostic_cores.csv', index=False)
                pd.DataFrame(D['runs'](guard, segments), columns=fields).to_csv(d / 'merged_core_plus_guard_intervals.csv', index=False)
                np.savez_compressed(d / 'source_window_features.npz', local_block_ranges_uV=np.array(values), **blocks)
                mask_path = d / 'exact_sample_masks.npz'
                np.savez_compressed(mask_path, base_BAD=base, diagnostic_core=core, core_plus_guard=guard,
                    restricted_BAD=base | guard, newly_BAD=guard & ~base, segments=segments)
                scan_kind = 'NEW_SOURCE_SCAN_UNCHANGED_RULE'
                del x, y; gc.collect()
            usable = int((~base).sum()); newly = int((guard & ~base).sum())
            state = {'subject': sub, 'scan_kind': scan_kind, 'source_feature_directory': str(source_dir.relative_to(ROOT)),
                'mask_path': str(mask_path.relative_to(ROOT)), 'mask_sha256': H['sha'](mask_path),
                'source_seconds': raw.n_times / 500, 'n_source_windows': len(windows),
                'n_flagged_windows': int(windows.flagged.sum()),
                'n_diagnostic_core_intervals': len(D['runs'](core, segments)),
                'n_guard_intervals': len(D['runs'](guard, segments)), 'unscanned_short_segment_seconds': unscanned / 500,
                'base_definition': 'INHERITED_EXISTING_ANNOTATIONS' if case['existing_annotation_csv'] else 'SOURCE_PLUS_EDGE_ONLY_UNRESOLVED_IDENTITY_NONCOMPARABLE',
                'base_BAD_seconds': float(base.sum() / 500), 'diagnostic_core_seconds': float(core.sum() / 500),
                'core_plus_guard_seconds': float(guard.sum() / 500), 'newly_BAD_seconds': newly / 500,
                'base_usable_seconds': usable / 500, 'restricted_usable_seconds': float((~(base | guard)).sum() / 500),
                'fraction_previous_usable_time_removed': newly / usable if usable else None,
                'maximum_source_local_block_range_uV': float(windows.maximum_local_block_range_uV.max()),
                'unresolved_identity_hold': case['unresolved_identity_hold'],
                'persistent_signal_quarantine': case['persistent_signal_quarantine'],
                'clinical_metadata_loaded': False, 'trial_results_loaded': False,
                'configuration_sha256': H['sha'](OUT / '00_protocol/cohort_audit_configuration.json'),
                'producer_sha256': H['sha'](Path(__file__))}
            H['save'](result_path, state); states.append(state)
            if (index + 1) % 10 == 0 or index == 146:
                print(f'{index + 1}/147 source masks complete; no trial outcomes or clinical labels loaded.', flush=True)
            del raw, base, core, guard; gc.collect()
    pd.DataFrame(states).to_csv(summary / 'all147_source_time_accounting.csv', index=False)
    files = [p for p in summary.rglob('*') if p.is_file() and p.name != 'MASK_SHA256.csv']
    reused = {ROOT / s['mask_path'] for s in states if s['scan_kind'].startswith('EXACT_STAGE23')}
    files = sorted(set(files) | reused)
    manifest = summary / 'MASK_SHA256.csv'
    H['write_rows'](manifest, [{'path': str(p.relative_to(ROOT)), 'sha256': H['sha'](p), 'bytes': p.stat().st_size} for p in files])
    H['save'](frozen, {'status': 'ALL147_MASKS_FROZEN_BEFORE_TRIAL_COUNTS_AND_CLINICAL_JOIN',
        'n_sources': 147, 'n_new_scans': sum(s['scan_kind'].startswith('NEW') for s in states),
        'n_exact_reused_masks': sum(s['scan_kind'].startswith('EXACT') for s in states),
        'n_new_fits_or_signal_applications': 0, 'clinical_metadata_loaded': False, 'trial_results_loaded': False,
        'manifest_sha256': H['sha'](manifest), 'n_pinned_mask_phase_artifacts': len(files),
        'producer_sha256': H['sha'](Path(__file__)), 'frozen_utc': datetime.now(timezone.utc).isoformat()})
    H['verify'](); assert not list((ROOT / 'second paper ssl/Text').iterdir())
    print(json.dumps(json.loads(frozen.read_text()), indent=2), flush=True)


if __name__ == '__main__':
    main()
