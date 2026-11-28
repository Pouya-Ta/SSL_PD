- any such channel has PTP **greater than 2,000** assumed µV; or
- **at least 20%** have PTP **greater than 500** assumed µV.

Each flagged window gets one second of extra time on either side, clipped to the recording, and becomes a `BAD_gross_motion` annotation. The table records maximum PTP, fraction above 500, sample boundaries, and `marked_gross`.

These are initial gross-motion rules. They are different from the later 200 µV initial epoch gate and 100/50/100 residual gate.

#### `clean_windows(raw)`

**Input:** an annotated recording. **Return:** selected calibration-window index pairs.

It begins with `window_indices()`, then rejects any window overlapping an annotation whose name starts with `BAD`. Positive overlap is tested using time intervals; simply touching the endpoint does not count as overlap in that test.

At most 360 seconds, or 180 two-second windows, are retained. If there are more, it chooses rounded, evenly spaced positions across the eligible list. It does not randomly search for particularly favourable windows.

The name refers to passing these annotation rules; it does not certify artifact-free EEG.

#### `self_check()`

**Input:** none. **Return:** a dictionary of four `PASS` results if all checks succeed.

Using a synthetic two-channel recording and seed 715, it checks that:

1. Filtering a recording with a boundary matches separate filtering calls for the two pieces.
2. The boundary gives exactly the expected sample spans.
3. Analysis and ICA filter kernels are symmetric.
4. A channel marked bad is excluded from the average reference.

The synthetic recording has two 40-second pieces. These are software checks, not human review or validation of the real EEG.

### Direct execution

The bottom block creates the pilot output directory, writes `pilot_configuration.json`, runs `self_check()`, writes `filter_and_reference_self_checks.json`, and prints a message. It does not preprocess the full cohort by itself.

## 5. `cohort_common.py`

### Purpose, imports, and shared state

This file adapts the pilot toolbox to the original cohort-processing stage. It dynamically loads `pilot_common.py` from its original sibling folder, makes a deep copy of the pilot configuration, and changes the copy for cohort use.

`SUBJECTS` becomes identifiers `sub-001` through `sub-147`. These 147 source identifiers are not the final modelling cohort. `OUT` becomes `second paper ssl/outputs/03_preprocessed_data/cohort/`; `AUDIT` continues to point to the raw-data audit. `PILOT` records the earlier pilot output location.

The assignments `base.CONFIG = CONFIG` and `base.OUT = OUT` are consequential: the reused pilot functions still refer to their defining module's globals, so these assignments make them use the cohort settings and destination. The loop then exposes all 17 pilot functions through this module.

The file also exposes imported names such as `np`, `pd`, and `mne`. This is why the ICA script's `from cohort_common import *` supplies those names even without separate imports there. `copy` supports configuration copying, `importlib.util` loads the original module, and the remaining standard-library imports support configuration/path/runtime work; not every imported name is subsequently called in this file.

### Added or changed configuration

| Key | Meaning |
| --- | --- |
| `scope`, `trial_policy`, `channel_flags` | Describe cohort processing, preserve uniquely aligned candidates, and retain explicit review requirements. |
| `primary_accuracy_code` | Correct-response code `1`. |
| `primary_RT_min_ms`, `primary_RT_max_ms` | Minimum RT 100 ms; maximum is `None`. The primary mask has no maximum-RT exclusion. |
| `primary_require_single_response` | Documents the single-response requirement; the actual mask explicitly checks a count of one. |
| `primary_RT_agreement_max_ms` | Maximum EEG/behaviour RT discrepancy of 10 ms. |
| `primary_minimum_trials_total`, `primary_minimum_trials_per_condition` | 100 overall and 40 in each condition; participant-count rules, not checks applied inside `primary_mask()`. |
| `maximum_interpolated_channels` | Historical limit of six for the separate interpolation branch. This module does not interpolate. |
| `ICA_minimum_calibration_s` | Documents 60 seconds; the preparation script also explicitly checks 60. |
| `review_IC_exclusion_fraction_gt` | Historical review threshold of one-third of components. |
| `review_signal_retention_fraction_lt` | Historical review threshold of 0.5 retained signal fraction. |
| `review_anticipatory_response_fraction_gt` | Historical review threshold of 0.1. |
| `minimum_trial_sensitivity_total` | Stored alternatives `[50, 80, 100, 150]`, not a threshold search executed by this module. |
| `RT_min_sensitivity_ms` | Stored alternatives `[100, 150, 200]`, not additional exclusions performed by `primary_mask()`. |
| `unresolved_source_behavior_subjects` | Records `sub-016` and `sub-061` as unresolved source/behaviour cases. This list is not directly applied inside `primary_mask()`. |
| `known_pilot_quality_quarantine` | Records `sub-048` as a known pilot quality quarantine. |
| `scientific_approval` | Explicitly distinguishes algorithmic eligibility from expert confirmation. |

#### `assert_frozen()`

**Input:** none. **Return:** no explicit value; stops on a mismatch.

It reads the saved `cohort_configuration.json`, requires exact equality with the in-memory configuration, then checks that file's hash against `00_protocol/PROTOCOL_STATUS.json`. Editing a parameter silently would therefore break the expected frozen configuration.

#### `primary_mask(metadata)`

**Input:** a pandas trial-metadata table. **Return:** a Boolean pandas Series, one value per trial.

A row is `True` only if all these conditions hold:

1. `behavior_accuracy == 1`.
2. `behavior_RT_ms >= 100`.
3. `behavior_congruency` is `1` or `2`.
4. `n_behavior_candidates == 1`.
5. `n_response_markers == 1`.
6. The absolute RT discrepancy, rounded to six decimal places in milliseconds, is `<= 10`.
7. The epoch is not outside the recording.
8. The epoch does not cross an internal boundary.

Rounding the discrepancy prevents tiny floating-point serialization differences from changing the decision exactly at the 10 ms boundary. It does not create finer physical EEG timing resolution than the 2 ms sampling interval.

This mask does not check waveform artifacts, diagnostic group, participant-level counts, or final human approval.

### Direct execution

The bottom block runs the inherited synthetic checks and constructs seven artificial metadata rows testing the eligibility edges. It checks the expected Boolean answers, saves `00_protocol/primitive_and_eligibility_checks.json`, and prints the results. It does not perform the full preprocessing pipeline.

## 6. `03_prepare_and_fit_ica.py`

### Purpose and dependencies

This file contains two distinct operations: preparation of continuous streams and fitting of historical ICA models. It imports the cohort toolbox, SciPy's Welch PSD calculation, Matplotlib, MNE ICA, ICLabel, thread control, argument parsing, timing, warning capture, and regular-expression support for reading iteration logs.

Its `CLASSES` list fixes the seven ICLabel columns in order:

```text
brain, muscle artifact, eye blink, heart beat,
line noise, channel noise, other
```

The output base is the cohort folder's `02_ica/<subject>/` directory. A directory named `02_ica` can contain a pre-ICA signal: the filename and function identify whether ICA was applied.

#### `prepare(subject)`

**Input:** one source identifier. **Return:** no explicit value; writes signals, tables, and status records.

The steps are:

1. Create the subject output directory and write a `RUNNING` preparation status.
2. Read the existing reviewed bad-channel list from `reviewed_bad_channels.json`.
3. Load the original common-channel recording and record channel/sample/frequency/span information.
4. Create the separate 1–40 Hz diagnostic stream.
5. Attach analysis-filter edge annotations and gross-motion annotations.
6. Add an extra `BAD_gross_filter_halo` around gross-motion intervals, extending by the analysis filter's half-support. This is additional to the detector's one-second padding.
7. Independently filter the original loaded recording to 0.1–40 Hz, attach those annotations, and reference using the reviewed non-bad common channels.
8. Save `<subject>_analysis_before_ica_raw.fif` in double precision. This is the stream used by the later main pre-ICA route.
9. Independently create the 1–100 Hz ICA-calibration stream, attach the same annotations, and apply the non-bad-channel reference.
10. Select eligible two-second calibration windows. Fewer than 60 seconds causes failure; selection is capped at 360 seconds.
11. Stack the selected good-channel windows into an MNE epochs object without baseline correction and save it.
12. Examine the calibration matrix after taking every second time sample. Count eigenvalues greater than the largest eigenvalue times `1e-8`.
13. Set the proposed ICA component count to the smaller of that numerical rank and the number of good channels minus one. Fewer than two components causes failure.
14. Save calibration windows, covariance eigenvalues, annotations, and preparation metadata, then mark preparation `COMPLETED`.

The numerical-rank calculation describes linear independence in the calibration samples. It does not count biological sources.

**Files written:**

| File | Contents |
| --- | --- |
| `PREPARATION_STATUS.json` | Running/completed/failed state, timestamps, metadata, producer hash. |
| `gross_window_review.csv` | Initial gross-motion measurements and flags. |
| `<subject>_analysis_before_ica_raw.fif` | Continuous analysis-filtered signal before ICA component removal. |
| `<subject>_ica_calibration-epo.fif` | Selected good-channel calibration windows. |
| `calibration_covariance_eigenvalues.npy` | Eigenvalues used for numerical-rank assessment. |
| `ICA_calibration_windows.csv` | Exact selected sample boundaries. |
| `continuous_annotations.csv` | Annotation onset, duration, and description. |
| `preparation_metadata.json` | Source dimensions, bad/fit channels, calibration duration/rank, filter guards, and input hashes. |

This function also prepares ICA material even when the main analysis later uses the pre-ICA stream. `--mode prepare` is not an analysis-stream-only switch. If an error occurs after some files are saved, the status becomes `FAILED` and the exception is raised; file existence alone is not completion. Several original save calls use `overwrite=True`.

#### `component_pages(ica, epochs, prob, out)`

**Inputs:** fitted ICA, calibration epochs, class probabilities with shape `(components, 7)`, and destination directory. **Return:** no explicit value; saves figures.

It extracts component spatial maps and source time courses, computes Welch source spectra using the epoch sampling frequency and `nperseg=1000`, and takes the median spectrum across calibration windows. With the original 500 Hz, two-second windows, this uses 1,000 samples per spectrum. Each component's largest class probability supplies a descriptive label.

It saves detailed pages of up to 12 components, with one spatial map and one spectrum per component, plus `all_component_maps.png` as a compact overview. Spectral plots use a logarithmic scale with a tiny positive floor to avoid taking `log(0)`.

These plots support inspection. They do not remove components or provide qualified independent human adjudication.

#### `fit(subject)`

**Input:** one prepared source identifier. **Return:** no explicit value; saves a fitted decomposition, probabilities, figures, and status.

It requires preparation status `COMPLETED`, reads the prepared calibration epochs/metadata, and fits extended Infomax using the proposed component count, seed 715, weight-change setting `1e-8`, maximum 1,000 iterations, and decimation factor two. Decimation is for this fitting calculation, not a change to the main model's 500 Hz input.

Warnings and runtime are recorded. The fitted ICA is saved before ICLabel estimates seven probabilities per component using its Torch backend. The code checks finite values, the expected `(components, 7)` shape, and probability rows summing to one within tolerance.

An `auto_exclusion_candidate` is flagged only if the winning category is in the listed artifact categories and its probability is at least 0.8. Every `final_reviewed_exclusion` starts as `False`. This function does **not** apply a component-removal list to the main signals.

The iteration log is parsed to record the last logged step and weight change separately from MNE's `n_iter_`; the source notes these may describe stopping differently. The terminal status is `COMPLETED_AWAITING_COMPONENT_REVIEW`, not a human approval.

Additional outputs are `<subject>_extended-infomax-ica.fif`, `infomax_iterations.log`, `ICLabel_full_probabilities.csv`, `ICLabel_full_probabilities.npy`, component figures, and `ICA_FIT_STATUS.json`. Failures reset the log destination, save a failed status, and re-raise the error.

#### `main()`

**Input:** command-line arguments. **Return:** no explicit value.

`--mode` must be `prepare` or `fit`. `--subjects` optionally limits the original source IDs; otherwise the original cohort list is used. Unknown identifiers cause an error. The function checks the frozen configuration before processing.

It skips existing symbolic-link subject directories as historical checked pilot derivatives. It also skips completed operations after checking the recorded producer-code hash. For remaining subjects, it calls the selected function. The guarded bottom line calls `main()` when the file is launched directly.

These describe the original interface, not instructions to launch the flat eight-file collection.

## 7. `02_make_label_independent_masks.py`

### Purpose and setup

This file constructs sample-level exclusion masks. It marks where source time cannot be used without changing the waveform values themselves.

It loads `01_freeze_cohort_audit.py` as `H`, then the existing source scanner `23_source_transient_selection/02_scan_and_measure_selection.py` as `D`. Those files are not in this flat collection. `H` supplies paths, the frozen configuration, hash/save/check functions, and cache setup. `D` supplies the fixed local-neighbour calculation and a function converting consecutive `True` samples into intervals.

The work is done before this stage joins clinical-group information or trial outcomes. That procedural statement concerns this stage's computation, not a claim that the entire project's analysts had never seen the data or outcomes.
