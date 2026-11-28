"""Build exact candidate epochs, complete metrics and frozen review examples."""
from pathlib import Path
from datetime import datetime, timezone
import gc
import json
import runpy
H = runpy.run_path(str(Path(__file__).with_name('01_freeze_quality_scope.py')), run_name='helpers')
ROOT, OUT = H['ROOT'], H['OUT']; H['setup']()
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch, get_window
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def metrics(x, nb, names):
    local = np.array([x[:, i] - x[:, nb[i]].mean(axis=1) for i in range(57)]).transpose(1, 0, 2)
    centered = x - x.mean(axis=-1, keepdims=True)
    prediction = x - local; pc = prediction - prediction.mean(axis=-1, keepdims=True)
    covariance = np.einsum('nct,ndt->cd', centered, centered) / (len(x) * 501)
    eigen = np.linalg.eigvalsh(covariance)[::-1]
    correlation = np.sum(centered * pc, axis=-1) / np.maximum(np.sqrt(np.sum(centered ** 2, axis=-1) * np.sum(pc ** 2, axis=-1)), np.finfo(float).tiny)
    frequency, psd = welch(x, fs=500, window=get_window('hann', 500, fftbins=True), nperseg=500,
        noverlap=250, detrend='constant', scaling='density', axis=-1)
    band = (frequency >= 20) & (frequency <= 40); total = (frequency >= 1) & (frequency <= 40)
    power = psd[..., band].sum(axis=-1) * (frequency[1] - frequency[0])
    fast_fraction = psd[..., band].sum(axis=-1) / np.maximum(psd[..., total].sum(axis=-1), np.finfo(float).tiny)
    medians = np.median(local[..., :500].reshape(len(x), 57, 4, 125), axis=-1)
    frontal = x[:, [names.index(ch) for ch in ['Fp1', 'Fp2']]].mean(axis=1)
    frontal -= x[:, [names.index(ch) for ch in ['Cz', 'CPz', 'O1', 'O2', 'Oz']]].mean(axis=1)
    result = {'PTP_uV': np.ptp(x, axis=-1), 'RMS_uV': np.sqrt(np.mean(x ** 2, axis=-1)),
        'local_PTP_uV': np.ptp(local, axis=-1), 'local_RMS_uV': np.sqrt(np.mean(local ** 2, axis=-1)),
        'local_block_step_uV': np.max(np.abs(np.diff(medians, axis=-1)), axis=-1),
        'neighbor_correlation': correlation, 'fast_RMS_uV': np.sqrt(power), 'fast_power_fraction_1_40': fast_fraction,
        'frontal_proxy_PTP_uV': np.ptp(frontal, axis=-1), 'frequency_Hz': frequency,
        'median_PSD_uV2_per_Hz': np.median(psd, axis=0), 'channel_covariance_uV2': covariance,
        'covariance_eigenvalues_uV2': eigen}
    return result


def prepare(case, cfg):
    sub = case['subject']; d = OUT / '01_candidate_evidence' / sub; d.mkdir(parents=True, exist_ok=True)
    terminal = d / 'EVIDENCE_STATUS.json'
    if terminal.exists():
        state = json.loads(terminal.read_text())
        assert state['producer_sha256'] == H['sha'](Path(__file__))
        assert all(H['sha'](d / p) == digest for p, digest in state['output_sha256'].items())
        return state
    H['check_files']([ROOT / case[k] for k in ['preICA_path', 'legacy_clean_path', 'trial_ledger_path', 'mask_path']])
    ledger = pd.read_csv(ROOT / case['trial_ledger_path']); retained = ledger[ledger.primary_fixed57_QC_after].copy().reset_index(drop=True)
    assert len(retained) >= 100 and all(retained.behavior_congruency.eq(c).sum() >= 40 for c in [1, 2])
    masks = np.load(ROOT / case['mask_path']); starts = retained.epoch_sample_start0.to_numpy(int); stops = retained.epoch_sample_stop_exclusive.to_numpy(int)
    assert all(not masks['restricted_BAD'][a:b].any() for a, b in zip(starts, stops))
    names = cfg['channels']; nb = np.load(ROOT / cfg['neighbor_indices_path']); arrays = {}; arm_metrics = {}; info = None
    for arm, key in [('current_preICA', 'preICA_path'), ('legacy_cleaned', 'legacy_clean_path')]:
        raw = mne.io.read_raw_fif(ROOT / case[key], preload=False, verbose='error')
        assert raw.info['sfreq'] == 500 and raw.first_samp == 0
        picks = [raw.ch_names.index(ch) for ch in names]
        matrix = raw.get_data(picks=picks); matrix -= matrix.mean(axis=0, keepdims=True)
        x = np.stack([matrix[:, a:b] for a, b in zip(starts, stops)])
        assert x.shape == (len(retained), 57, 501)
        if arm == 'current_preICA':
            assert not set(names).intersection(raw.info['bads'])
            info = mne.pick_info(raw.info, picks, copy=True); info['bads'] = []
            metadata = retained.copy(); metadata['candidate_evidence_only'] = True; metadata['approved_for_modeling'] = False
            events = np.c_[retained.s1_sample0.to_numpy(int), np.zeros(len(retained), int), retained.behavior_congruency.to_numpy(int)]
            ep = mne.EpochsArray(x, info, events=events, event_id={'condition1': 1, 'condition2': 2},
                tmin=-.2, baseline=(-.2, 0), metadata=metadata, verbose='error')
            ep.save(d / f'{sub}_fixed57_candidate_evidence-epo.fif', fmt='double', overwrite=False, verbose='error')
            x = ep.get_data(copy=False)
            np.testing.assert_allclose(np.ptp(x, axis=-1).max(axis=1) * 1e6, retained.max57_PTP_uV, atol=1e-8, rtol=1e-12)
        else:
            x -= x[..., :101].mean(axis=-1, keepdims=True)
        arrays[arm] = x * 1e6
        arm_metrics[arm] = metrics(arrays[arm], nb, names)
        np.savez_compressed(d / f'{arm}_metric_arrays.npz', **arm_metrics[arm])
        del matrix, raw; gc.collect()
    trial_rows = []; channel_rows = []; erps = {'times_s': np.arange(-100, 401) / 500}; pair_rows = []
    for arm, values in arm_metrics.items():
        for i, trial in retained.iterrows():
            trial_rows.append({'subject': sub, 'arm': arm, 'candidate_index0': int(trial.candidate_index0),
                's1_sample0': int(trial.s1_sample0), 'condition': int(trial.behavior_congruency),
                'max57_PTP_uV': float(values['PTP_uV'][i].max()), 'max57_local_PTP_uV': float(values['local_PTP_uV'][i].max()),
                'max57_local_block_step_uV': float(values['local_block_step_uV'][i].max()),
                'p90_57_fast_RMS_uV': float(np.quantile(values['fast_RMS_uV'][i], .9)),
                'frontal_proxy_PTP_uV': float(values['frontal_proxy_PTP_uV'][i])})
        for ci, ch in enumerate(names):
            row = {'subject': sub, 'arm': arm, 'channel': ch}
            for key in ['PTP_uV', 'RMS_uV', 'local_PTP_uV', 'local_RMS_uV', 'local_block_step_uV', 'neighbor_correlation', 'fast_RMS_uV', 'fast_power_fraction_1_40']:
                row['median_' + key] = float(np.median(values[key][:, ci])); row['p95_' + key] = float(np.quantile(values[key][:, ci], .95))
            channel_rows.append(row)
        for condition in [1, 2]:
            keep = retained.behavior_congruency.eq(condition).to_numpy()
            erps[f'{arm}_condition{condition}_uV'] = arrays[arm][keep].mean(axis=0)
    for i, trial in retained.iterrows():
        delta = arrays['legacy_cleaned'][i] - arrays['current_preICA'][i]
        pair_rows.append({'subject': sub, 'candidate_index0': int(trial.candidate_index0),
            'condition': int(trial.behavior_congruency), 'max_channel_epoch_RMS_difference_uV': float(np.sqrt(np.mean(delta ** 2, axis=-1)).max()),
            'median_channel_epoch_RMS_difference_uV': float(np.median(np.sqrt(np.mean(delta ** 2, axis=-1))))})
    pd.DataFrame(trial_rows).to_csv(d / 'all_retained_trial_quality_metrics.csv', index=False)
    pd.DataFrame(channel_rows).to_csv(d / 'all57_channel_quality_summaries.csv', index=False)
    pd.DataFrame(pair_rows).to_csv(d / 'same_trial_pipeline_differences.csv', index=False)
    np.savez_compressed(d / 'matched_ERP_arrays.npz', **erps)
    current = arm_metrics['current_preICA']; trial = pd.DataFrame(trial_rows); trial = trial[trial.arm.eq('current_preICA')].reset_index(drop=True)
    selected = [int(trial.max57_PTP_uV.to_numpy().argmax()), int(trial.max57_local_block_step_uV.to_numpy().argmax()),
        int(trial.p90_57_fast_RMS_uV.to_numpy().argmax()), int(trial.frontal_proxy_PTP_uV.to_numpy().argmax()),
        int(np.floor((len(retained) - 1) * .25)), int(np.floor((len(retained) - 1) * .75))]
    indices = []; selectors = ['max PTP', 'max local step', 'max fast RMS', 'max frontal proxy', 'chronological25%', 'chronological75%']
    for j, i in enumerate(selected):
        if j == 1:
            ci = int(current['local_block_step_uV'][i].argmax())
        elif j == 2:
            ci = int(current['fast_RMS_uV'][i].argmax())
        elif j == 3:
            ci = names.index('Fp1')
        else:
            ci = int(current['PTP_uV'][i].argmax())
        indices.append({'context_index0': j, 'selector': selectors[j], 'retained_row0': i,
            'candidate_index0': int(retained.iloc[i].candidate_index0), 'condition': int(retained.iloc[i].behavior_congruency),
            's1_sample0': int(retained.iloc[i].s1_sample0), 'selected_channel_index0': ci, 'selected_channel': names[ci],
            'duplicate_of_context_index0': selected.index(i) if i in selected[:j] else -1})
    pd.DataFrame(indices).to_csv(d / 'fixed_example_selection.csv', index=False)
    np.savez_compressed(d / 'fixed_example_arrays.npz', times_s=erps['times_s'], current_preICA_uV=arrays['current_preICA'][selected],
        legacy_cleaned_uV=arrays['legacy_cleaned'][selected], selected_retained_rows=np.array(selected), channel_names=np.array(names), neighbors=nb)
    # Descriptive highest absolute correlations are not channel-removal rules.
    pairs = []
    for arm, values in arm_metrics.items():
        cov = values['channel_covariance_uV2']; diag = np.sqrt(np.maximum(np.diag(cov), 0))
        corr = cov / (diag[:, None] * diag[None, :])
        for i in range(57):
            for j in range(i + 1, 57):
                pairs.append({'subject': sub, 'arm': arm, 'channel1': names[i], 'channel2': names[j],
                    'pooled_within_trial_correlation': float(corr[i, j]),
                    'centered_pair_difference_RMS_uV': float(np.sqrt(max(0., cov[i, i] + cov[j, j] - 2 * cov[i, j])))})
    pairs = pd.DataFrame(pairs); pairs['absolute_correlation'] = pairs.pooled_within_trial_correlation.abs()
    pairs.sort_values(['arm', 'absolute_correlation', 'channel1', 'channel2'], ascending=[True, False, True, True]).to_csv(d / 'all1596_channel_pairs_per_arm.csv', index=False)
    retained[['candidate_index0', 'source_event_row0', 's1_sample0', 'behavior_congruency', 'behavior_accuracy', 'behavior_RT_ms']].to_csv(d / 'exact_candidate_trial_membership.csv', index=False)
    fig, axes = plt.subplots(3, 3, figsize=(19, 14), layout='constrained'); t = erps['times_s'] * 1000
    for ax, item, i in zip(axes.ravel()[:6], indices, selected):
        ci = item['selected_channel_index0']; channels = np.r_[ci, nb[ci]]
        for row in arrays['current_preICA'][i]:
            ax.plot(t, row, color='#aaaaaa', lw=.3, alpha=.16)
        for k, ch in enumerate(channels):
            ax.plot(t, arrays['current_preICA'][i, ch], color=plt.cm.tab10(k), lw=.9 if k == 0 else .6, label=names[ch])
        ax.plot(t, arrays['legacy_cleaned'][i, ci], color='black', ls='--', lw=.9, label='legacy ' + names[ci])
        duplicate = f'; repeats{item["duplicate_of_context_index0"]}' if item['duplicate_of_context_index0'] >= 0 else ''
        ax.set(title=f'{item["context_index0"]}:{item["selector"]};ID{item["candidate_index0"]},C{item["condition"]}{duplicate}', xlabel='S1-relative ms', ylabel='Baseline-corrected µV')
        ax.legend(fontsize=6, ncol=3)
    ax = axes[2, 0]; freq = current['frequency_Hz']
    for row in current['median_PSD_uV2_per_Hz']:
        ax.plot(freq, 10 * np.log10(np.maximum(row, 1e-30)), color='#aaaaaa', lw=.4, alpha=.5)
    for k, ch in enumerate(['Fp1', 'Fz', 'Cz', 'T7', 'O2']):
        ax.plot(freq, 10 * np.log10(current['median_PSD_uV2_per_Hz'][names.index(ch)]), color=plt.cm.tab10(k), lw=.8, label='current ' + ch)
    ax.plot(freq, 10 * np.log10(np.median(arm_metrics['legacy_cleaned']['median_PSD_uV2_per_Hz'], axis=0)), color='black', ls='--', lw=1, label='legacy median57')
    ax.set(xlim=(1, 40), xlabel='Hz', ylabel='dB µV²/Hz', title='Epoch-median PSD; source identity unknown'); ax.legend(fontsize=6, ncol=2)
    for ax, ch in zip(axes[2, 1:], ['Fz', 'Cz']):
        ci = names.index(ch)
        for arm, style in [('current_preICA', '-'), ('legacy_cleaned', '--')]:
            for condition, color in [(1, '#167b82'), (2, '#8355a0')]:
                ax.plot(t, erps[f'{arm}_condition{condition}_uV'][ci], color=color, ls=style, label=f'{arm} C{condition}')
        ax.set(title=ch + ': identical trial-ID condition averages', xlabel='S1-relative ms', ylabel='µV'); ax.legend(fontsize=6)
    fig.suptitle(f'{sub}: fixed107-case candidate evidence; n={len(retained)}; current pre-ICA / legacy dashed; no diagnosis or quality approval')
    fig.savefig(d / 'fixed_signal_quality_evidence.png', dpi=110); plt.close(fig)
    source_summaries = {}
    for arm, values in arm_metrics.items():
        eigen = np.maximum(values['covariance_eigenvalues_uV2'], 0)
        source_summaries[arm] = {'maximum_retained_PTP_uV': float(values['PTP_uV'].max()),
            'maximum_local_block_step_uV': float(values['local_block_step_uV'].max()),
            'median_trial_p90_fast_RMS_uV': float(np.median(np.quantile(values['fast_RMS_uV'], .9, axis=1))),
            'maximum_trial_p90_fast_RMS_uV': float(np.quantile(values['fast_RMS_uV'], .9, axis=1).max()),
            'maximum_frontal_proxy_PTP_uV': float(values['frontal_proxy_PTP_uV'].max()),
            'n_covariance_dimensions_for_999_energy': int(np.searchsorted(np.cumsum(eigen) / eigen.sum(), .999) + 1),
            'n_eigenvalues_above_relative1e8': int((eigen > eigen[0] * 1e-8).sum())}
    outputs = sorted(p for p in d.iterdir() if p.is_file() and p != terminal)
    state = {'subject': sub, 'n_exact_retained_trials': len(retained),
        'n_condition1': int(retained.behavior_congruency.eq(1).sum()), 'n_condition2': int(retained.behavior_congruency.eq(2).sum()),
        'n_fixed_examples': 6, 'n_unique_fixed_trial_examples': len(set(selected)), 'n_figures': 1,
        'same_trial_IDs_for_arms': True, 'new_fit_or_ICA_application': False, 'approved_for_modeling': False,
        'arm_summaries': source_summaries, 'output_sha256': {p.name: H['sha'](p) for p in outputs},
        'producer_sha256': H['sha'](Path(__file__))}
    H['save'](terminal, state)
    del arrays, arm_metrics; gc.collect()
    return state


def main():
    H['verify'](); cfg = H['config'](); terminal = OUT / '02_summary/PREPARATION_STATUS.json'
    assert not terminal.exists(); states = []
    with threadpool_limits(limits=2):
        for index, case in enumerate(cfg['cases']):
            states.append(prepare(case, cfg))
            if (index + 1) % 5 == 0 or index == 106:
                print(f'{index + 1}/107 exact same-trial evidence packages prepared; no quality decisions yet.', flush=True)
    j = np.eye(57) - np.ones((57, 57)) / 57
    np.savez_compressed(OUT / '02_summary/current_mean_reference_operator.npz', J57=j, singular_values=np.linalg.svd(j, compute_uv=False))
    H['save'](terminal, {'status': 'PREPARED_AWAITING_INDEPENDENT_CHECK_AND_ACTUAL107_FIGURE_REVIEW',
        'n_cases': 107, 'n_figures': 107, 'n_context_slots': 642, 'cases': states,
        'n_new_fits': 0, 'n_new_ICA_applications': 0, 'producer_sha256': H['sha'](Path(__file__)),
        'approved_for_modeling': False, 'completed_utc': datetime.now(timezone.utc).isoformat()})
    H['verify'](); assert not list((ROOT / 'second paper ssl/Text').iterdir())


if __name__ == '__main__':
    main()
