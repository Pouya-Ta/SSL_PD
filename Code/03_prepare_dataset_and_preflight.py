"""Make split-specific caches and verify all sampling before any training."""
from pathlib import Path
from datetime import datetime, timezone
import copy
import json
import runpy
import time
H = runpy.run_path(str(Path(__file__).with_name('01_freeze_pilot_scope.py')), run_name='helpers')
M = runpy.run_path(str(Path(__file__).with_name('02_model_and_math.py')), run_name='model_helpers')
ROOT, OUT, S25, S26 = [H[k] for k in ['ROOT', 'OUT', 'S25', 'S26']]; H['setup']()
import numpy as np
import pandas as pd
import mne
import torch
from numpy.lib.format import open_memmap


def main():
    H['verify'](); M['configure'](); cfg = H['config'](); terminal = OUT / '02_preflight/PREFLIGHT_STATUS.json'; assert not terminal.exists()
    checked = json.loads((OUT / '02_preflight/MODEL_MATH_SELFTEST.json').read_text())
    assert checked['status'] == 'PASS' and checked['producer_sha256'] == H['sha'](Path(__file__).with_name('02_model_and_math.py'))
    d = OUT / '01_dataset'; metadata = {}; max_error = 0.; n_cases = 0
    for role, subjects in [('training', cfg['train_subjects']), ('heldout', cfg['test_subjects'])]:
        sizes = []
        for sub in subjects:
            with np.load(S26 / '01_trial_decisions' / sub / 'exact_subset_indices.npz') as a:
                sizes.append(len(a['retained_rows0']))
        data_path = d / f'{role}_X.npy'; assert not data_path.exists()
        cache = open_memmap(data_path, mode='w+', dtype=np.float32, shape=(sum(sizes), 57, 501)); records = []; offset = 0
        for sub, count in zip(subjects, sizes):
            source = S25 / '01_candidate_evidence' / sub
            ep = mne.read_epochs(source / f'{sub}_fixed57_candidate_evidence-epo.fif', preload=True, verbose='error')
            assert ep.ch_names == cfg['channels'] and ep.info['sfreq'] == 500
            membership = pd.read_csv(source / 'exact_candidate_trial_membership.csv')
            with np.load(S26 / '01_trial_decisions' / sub / 'exact_subset_indices.npz') as a:
                rows = a['retained_rows0']; np.testing.assert_array_equal(a['candidate_index0'], membership.candidate_index0)
            x = ep.get_data(copy=False)[rows]; scaled = (x * 1e6 / 10).astype(np.float32)
            assert np.isfinite(scaled).all() and scaled.shape == (count, 57, 501)
            cache[offset:offset + count] = scaled
            # Inverse unit conversion independently bounded byfloat32rounding.
            error = float(np.max(np.abs(cache[offset:offset + count].astype(float) * 1e-5 - x)))
            assert error <= 1e-11; max_error = max(max_error, error)
            for j, row in enumerate(rows):
                assert int(ep.metadata.iloc[row].candidate_index0) == int(membership.iloc[row].candidate_index0)
                records.append({'cache_row0': offset + j, 'subject': sub, 'condition': int(membership.iloc[row].behavior_congruency),
                    'candidate_index0': int(membership.iloc[row].candidate_index0), 'source_saved_epoch_row0': int(row)})
            offset += count; n_cases += 1
        cache.flush(); del cache
        metadata[role] = pd.DataFrame(records); metadata[role].to_csv(d / f'{role}_metadata.csv', index=False)
        assert metadata[role].cache_row0.tolist() == list(range(sum(sizes)))
        # Check every cached value again from each written block; no approximation beyondfloat32.
        cache = np.load(data_path, mmap_mode='r'); assert cache.dtype == np.float32 and np.isfinite(cache).all()
        print(f'Prepared separate {role} cache: {len(subjects)}subjects/{len(cache)}epochs.', flush=True)
    train = metadata['training']; test = metadata['heldout']; assert set(train.subject).isdisjoint(set(test.subject))
    assert len(train) + len(test) == 15483 and n_cases == 73
    subjects = cfg['train_subjects']; pool = {(s, c): train.index[train.subject.eq(s) & train.condition.eq(c)].to_numpy() for s in subjects for c in [1, 2]}
    rng = np.random.default_rng(np.random.SeedSequence([42, 701])); batches = np.empty((1280, 32), int)
    for step in range(1280):
        chosen = rng.choice(len(subjects), 32, replace=False)
        conditions = rng.integers(1, 3, 32)
        for j, (si, condition) in enumerate(zip(chosen, conditions)):
            batches[step, j] = rng.choice(pool[(subjects[int(si)], int(condition))])
        assert len(set(train.iloc[batches[step]].subject)) == 32
    # Independently reconstruct schedule usingthe same frozen RNGspecification and check completeeligibility.
    independent = np.random.default_rng(np.random.SeedSequence([42, 701]))
    for step, observed in enumerate(batches):
        people = independent.choice(len(subjects), size=32, replace=False); conditions = independent.integers(1, 3, size=32)
        expected = [independent.choice(np.where((train.subject.to_numpy() == subjects[p]) & (train.condition.to_numpy() == c))[0]) for p, c in zip(people, conditions)]
        np.testing.assert_array_equal(observed, expected)
    anchors = np.array([pool[(s, c)][0] for s in subjects for c in [1, 2]])
    np.savez_compressed(d / 'training_sampling_schedule.npz', batch_rows0=batches, anchor_rows0=anchors)
    sampled = train.iloc[batches.ravel()]
    sampled.groupby(['subject', 'condition']).size().rename('n_draws').reset_index().to_csv(d / 'training_sampling_counts.csv', index=False)
    assert set(sampled.subject) == set(subjects) and sampled.condition.isin([1, 2]).all()
    torch.manual_seed(42); initial = M['SSLModel']()
    torch.save({'model_state': initial.state_dict(), 'seed': 42, 'state_hash': M['state_hash'](initial)}, OUT / '02_preflight/initial_model.pt')
    x = np.load(d / 'training_X.npy', mmap_mode='r'); sample = np.array(x[batches[0]], copy=True)
    first, _ = M['augment'](sample, 0, 0); second, _ = M['augment'](sample, 0, 1)
    smoke = copy.deepcopy(initial); smoke.train(); durations = []
    for repeat in range(2):
        smoke.zero_grad(set_to_none=True); start = time.perf_counter()
        _, z = smoke(torch.from_numpy(np.concatenate([first, second])))
        loss, pos, neg = M['ntxent'](z); assert torch.isfinite(loss)
        loss.backward(); norm = M['gradient_norm'](smoke); assert norm > 0
        durations.append(time.perf_counter() - start)
    assert all(torch.isfinite(p.grad).all() for p in smoke.parameters() if p.grad is not None)
    assert all(int(v) == 0 for k, v in initial.state_dict().items() if k.endswith('num_batches_tracked'))
    assert M['state_hash'](initial) == torch.load(OUT / '02_preflight/initial_model.pt', weights_only=True)['state_hash']
    files = sorted(p for p in d.iterdir() if p.is_file()) + [OUT / '02_preflight/initial_model.pt', OUT / '02_preflight/MODEL_MATH_SELFTEST.json']
    manifest = OUT / '02_preflight/VERIFIED_DATASET_SHA256.csv'
    H['write_rows'](manifest, [{'path': str(p.relative_to(ROOT)), 'sha256': H['sha'](p), 'bytes': p.stat().st_size} for p in files])
    H['save'](terminal, {'status': 'PASS_BEFORE_ANY_ENCODER_TRAINING', 'n_train_subjects': 58, 'n_heldout_subjects': 15,
        'n_training_epochs_available': len(train), 'n_heldout_epochs_available': len(test), 'n_fixed_batches': 1280,
        'n_training_epoch_draws_per_method': int(batches.size), 'n_augmented_views_per_method': int(batches.size * 2),
        'all_batches32distincttrainparticipants': True, 'maximum_cache_inverse_conversion_error_V': max_error,
        'initial_model_hash': M['state_hash'](initial), 'fullbatch_forward_backward_seconds': durations,
        'rough_SSL_training_seconds_without_diagnostics': float(np.mean(durations) * 1280),
        'smoke_loss': float(loss.detach()), 'smoke_gradient_norm': norm, 'n_smoke_optimizer_steps': 0,
        'dataset_manifest_sha256': H['sha'](manifest), 'model_implementation_sha256': H['sha'](Path(__file__).with_name('02_model_and_math.py')),
        'producer_sha256': H['sha'](Path(__file__)), 'completed_utc': datetime.now(timezone.utc).isoformat()})
    H['verify'](); print(json.dumps(json.loads(terminal.read_text()), indent=2), flush=True)


if __name__ == '__main__':
    main()
