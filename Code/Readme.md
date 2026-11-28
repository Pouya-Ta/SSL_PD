# EEG Preprocessing: A Beginner-Friendly Guide to Every File and Function

This repository contains eight original Python files from the preprocessing and data-preparation workflow for Simon-task EEG in Parkinson's disease research. This README explains what each file does, what every function receives and produces, how the calculations work, and how the files connect.

You do not need to know EEG terminology to start reading. The explanations begin with the data itself and then follow the processing steps.

**Repository scope:** these are selected source files, copied without changing their contents. The original workflow also uses configuration files, helper modules, recordings, and intermediate outputs that are outside this eight-file collection. The files are documented here in their existing form; putting them together in this flat folder does not turn them into a standalone runnable application.

## Contents

1. [What the data represents](#1-what-the-data-represents)
2. [The processing workflow](#2-the-processing-workflow)
3. [How to read the Python code](#3-how-to-read-the-python-code)
4. [pilot_common.py](#4-pilot_commonpy)
5. [cohort_common.py](#5-cohort_commonpy)
6. [03_prepare_and_fit_ica.py](#6-03_prepare_and_fit_icapy)
7. [02_make_label_independent_masks.py](#7-02_make_label_independent_maskspy)
8. [03_audit_fixed57_trial_feasibility.py](#8-03_audit_fixed57_trial_feasibilitypy)
9. [02_prepare_same_trial_evidence.py](#9-02_prepare_same_trial_evidencepy)
10. [02_apply_fixed_screen.py](#10-02_apply_fixed_screenpy)
11. [03_prepare_dataset_and_preflight.py](#11-03_prepare_dataset_and_preflightpy)
12. [Files, paths, and missing dependencies](#12-files-paths-and-missing-dependencies)
13. [What the final arrays contain](#13-what-the-final-arrays-contain)
14. [Important interpretation limits](#14-important-interpretation-limits)

## 1. What the data represents

### A recording, a channel, a sample, and a trial

An EEG recording is a collection of measurements of electrical potential over time.

- A **participant** is one person who provided a recording.
- A **channel** is one recorded signal associated with an electrode location, such as `Fz` or `Cz`.
- A **sample** is one measurement at one time point.
- A **sampling frequency of 500 Hz** means 500 measurements per second, or one measurement every 2 milliseconds.
- A **stimulus** is a task event. Here, the code uses the stimulus marker called `S1`.
- A **trial**, also called an **epoch**, is a short piece of the recording surrounding one stimulus.
- A **task condition** describes the trial's task category. These scripts use condition codes `1` and `2`. A task-condition code is different from a participant's Parkinson's disease/control label.

The original continuous signal is arranged like this:

```text
channels × samples across the recording
```

After cutting out trials, the signal is arranged like this:

```text
trials × channels × samples within each trial
```

For the final modelling data, one trial has shape:

```text
57 × 501
```

This means 57 channels, with 501 time samples in each channel. It does not mean 57 participants or 501 trials.

The trial begins 200 ms before the stimulus and ends 800 ms after it. Both endpoints are included:

```text
array index:       0          100                         500
time:           −200 ms       0 ms                      +800 ms
                              ↑
                         stimulus onset
```

There are 500 two-millisecond intervals between those endpoints, giving **501 samples**. The first 101 samples, including the sample at time zero, form the baseline interval.

### A few signal-processing terms

| Term | Plain-language meaning |
| --- | --- |
| Filter | A calculation that changes how strongly different frequencies appear in a signal. |
| Band-pass filter | A filter intended to retain a frequency range while reducing frequencies outside it. Its edges have transition bands rather than perfect cutoffs. |
| Reference | The signal subtracted from electrode measurements to express their voltage differences consistently. |
| Average reference | Subtract the mean across selected channels at each time point. |
| Baseline correction | Subtract each channel's average pre-stimulus value from that channel's entire trial. |
| Artifact | An unwanted contribution, potentially from movement, eyes, muscles, an electrode, or recording problems. A numerical screen does not identify its source with certainty. |
| Boundary | A break between continuous pieces of a recording. Samples on opposite sides are not treated as one uninterrupted signal. |
| Mask | An array of `True`/`False` values identifying which samples or trials meet a rule. |
| PTP | Peak-to-peak amplitude: the largest value minus the smallest value. For example, a maximum of 3 and minimum of −2 give a PTP of 5. |
| RMS | Root mean square: square the values, average them, and take the square root. It describes signal magnitude. |
| PSD | Power spectral density: a description of how signal power is distributed over frequency. |
| ICA | Independent component analysis: a fitted decomposition into component signals and spatial mixing patterns. A component is not automatically an artifact. |
| Cache | A saved copy in a convenient format for later loading. |
| Hash | A digital fingerprint of a file's bytes, used to detect changes. |

## 2. The processing workflow

The main modelling route through these files is:

```text
Original EEGLAB recordings and existing task-alignment records
    ↓
Load the original common channel basis and verify 500 Hz
    ↓
Filter continuous recording segments separately
    ↓
Save the analysis stream BEFORE project ICA
    ↓
Construct recording-boundary and source-artifact masks
    ↓
Check task eligibility, mask overlap, amplitude and flatness
    ↓
Select the fixed 57 channels and apply their average reference
    ↓
Build −200 to +800 ms trials and correct the −200 to 0 ms baseline
    ↓
Compute quality metrics and apply the fixed residual screen
    ↓
Keep the saved retained-trial indices
    ↓
Write float32 model-input arrays and matching metadata
```

The original loading/preparation stage uses **60 common channels**. The later analysis explicitly selects **57 channels**. These are different points in the workflow, not competing descriptions of one array.

The file containing ICA code also saves the pre-ICA stream. **The final main modelling signals come from that pre-ICA stream, without subsequent project ICA component removal or channel interpolation.** Historical ICA fitting and comparison routines are explained because they are present in the source files.

### The eight files at a glance

| File | Main job |
| --- | --- |
| [pilot_common.py](pilot_common.py) | Shared signal-processing functions and the original pilot settings. |
| [cohort_common.py](cohort_common.py) | Extends those settings to the original 147 recording identifiers and defines primary trial eligibility. |
| [03_prepare_and_fit_ica.py](03_prepare_and_fit_ica.py) | Prepares the continuous streams; separately supports historical ICA fitting and component diagnostics. |
| [02_make_label_independent_masks.py](02_make_label_independent_masks.py) | Marks source samples excluded by existing annotations, source-local changes, and filter guards. |
| [03_audit_fixed57_trial_feasibility.py](03_audit_fixed57_trial_feasibility.py) | Counts trials meeting fixed task, timing, annotation, and initial signal rules. |
| [02_prepare_same_trial_evidence.py](02_prepare_same_trial_evidence.py) | Builds the actual candidate epochs and computes diagnostic measurements on identical trial IDs in two existing signal versions. |
| [02_apply_fixed_screen.py](02_apply_fixed_screen.py) | Applies three fixed residual quality gates and saves retained/rejected trial indices. |
| [03_prepare_dataset_and_preflight.py](03_prepare_dataset_and_preflight.py) | Creates the model-ready caches and checks their metadata, sampling schedule, and model interfaces. |

The number prefixes come from separate original stage folders. Sorting all eight names alphabetically is not their execution order.

## 3. How to read the Python code

### Common objects and symbols

| Code | Meaning |
| --- | --- |
| `raw` | An MNE continuous-recording object containing samples, channel information, and annotations. |
| `epochs` or `ep` | An MNE object containing a collection of trials and their metadata. |
| `np` | NumPy, used for arrays and numerical calculations. |
| `pd` | pandas, used for tables. |
| `mne` | MNE-Python, used for EEG file handling and processing. |
| `cfg` or `CONFIG` | A dictionary of processing settings. |
| `case` | A dictionary holding one recording's identifier, paths, and existing status information. |
| `sub` or `subject` | A coded recording/participant identifier. |
| `nb` | Fixed neighbour-channel indices, typically four neighbours for each of the 57 channels. |
| `H` | A dictionary of functions and variables loaded from a separate stage helper file. |
| `D` | A dictionary loaded from the existing source-detector implementation. |
| `M` | A dictionary loaded from the model/math helper used by the cache-builder preflight. |
| `OUT` | The current stage's output directory in the original project. |
| `ROOT` or `PROJECT` | The project root inferred from the script's original location. |
| `True` / `False` | Yes/no flags. Their meaning depends on the variable: `BAD=True` means excluded, while `keep=True` means retained. |

### Array indexing

Python counts from zero. `row0` and `index0` therefore mean a zero-based row/index.

`x[a:b]` includes index `a` and excludes index `b`. For example, `x[100:601]` contains 501 values. Output columns named `stop_sample_exclusive` record this convention explicitly.

For a trial array `x` with shape `(N, 57, 501)`:

```python
x[0]          # The first trial: shape (57, 501).
x[0, 0]       # The first channel in that trial: shape (501,).
x[..., :101]  # The baseline samples from every trial and channel.
```

`N` is the number of trials in the current calculation. `B` denotes a model batch size.

### Imports, entry points, and safeguards

`if __name__ == '__main__':` means “run this part when the file is launched as a script.” A function definition describes a calculation but does not run that function by itself.

Several files use `runpy.run_path(..., run_name='helpers')` to load another Python file and retrieve its functions in a dictionary. That avoids the other file's guarded `__main__` block, but its ordinary top-level statements still execute. Consequently, importing these scripts can load dependencies and change cache/environment settings; they are not passive text files when imported.

An `assert` checks an expected condition. A failure stops that path rather than silently accepting a different channel order, changed input, missing prerequisite, or inconsistent trial identity. These checks assume normal Python execution; Python's `-O` option disables ordinary assertions and would remove important protections.

`gc.collect()` asks Python to release unused objects. `del` removes a variable reference. They help manage large EEG arrays; they are not EEG cleaning operations.

## 4. `pilot_common.py`

### Purpose and setup

This is the shared toolbox. Later files reuse its loading, filtering, referencing, masking-window, saving, and integrity functions.

The original script expects to live inside `second paper ssl/Codes/03_preprocessing_pilot/`. It derives `PROJECT` from that depth and defines:

- `OUT`: `second paper ssl/outputs/03_preprocessed_data/pilot/`.
- `AUDIT`: `second paper ssl/outputs/02_raw_data_audit/full_audit/`.
- `SUBJECTS`: the original six pilot recording IDs: `sub-001`, `sub-002`, `sub-003`, `sub-048`, `sub-068`, and `sub-147`.

It directs plotting/library caches into the project, selects Matplotlib's `Agg` backend to save figures without a display window, and sets OpenMP/OpenBLAS/MKL thread limits to two. These affect runtime behaviour, not the scientific definition of a trial.

`Path`, `datetime`, `ZoneInfo`, `json`, `os`, and `hashlib` handle paths, timestamps, configuration, environment variables, and hashes. MNE handles EEG, NumPy handles arrays, and pandas handles tables. `freqz` is imported but is not called in this file.

### The `CONFIG` dictionary

These are the original pilot settings. Some are used directly by these functions; others describe later historical processing/review steps. A setting's presence does not mean that every file automatically enforces it.

| Setting/key | Value and role |
| --- | --- |
| `scope`, `subjects` | Describe the original six-recording preprocessing pilot. |
| `sfreq_Hz` | `500`; the source loader checks this. It does not resample another frequency to 500 Hz. |
| `channel_basis` | Describes the original 60 common standard-1020 names in fixed alphabetical order. The names themselves are read from an audit text file. |
| `qc_filter_Hz` | `[1, 40]`; diagnostic stream used for initial gross-artifact checks. |
| `analysis_filter_Hz` | `[0.1, 40]`; analysis stream and filter-edge support calculation. |
| `ica_filter_Hz` | `[1, 100]`; separate historical ICA-calibration stream. |
| `filter_method`, `fir_design`, `fir_window`, `filter_phase` | FIR, `firwin`, Hamming, zero phase. These choices are also written explicitly inside the filtering functions. |
| `l_trans_bandwidth`, `h_trans_bandwidth` | Document automatic transition-band selection. The functions rely on the relevant MNE defaults rather than forwarding these dictionary entries. |
| `padding` | Documents `reflect_limited`; that value is explicitly passed by `filtered()`. |
| `filter_edge_guard` | Describes excluding filter-support regions at segment edges. |
| `qc_window_s` | `2`; each diagnostic window contains 1,000 samples. |
| `flat_ptp_uV`, `flat_fraction_flag` | `0.5` and `0.2`; stored channel-characterization settings. |
| `gross_ptp_uV`, `gross_window_fraction_flag`, `log_std_robust_z_flag` | `1000`, `0.2`, and `5`; stored characterization/review settings, distinct from the gross-motion detector below. |
| `channel_flags` | States that channel flags are review candidates, not automatic final approval or exclusion. |
| `gross_segment_single_channel_ptp_uV` | `2000`; a gross window is flagged if any good channel exceeds this PTP. |
| `gross_segment_channel_ptp_uV`, `gross_segment_channel_fraction` | `500` and `0.2`; a window is also flagged if at least 20% of good channels exceed 500 assumed µV. |
| `gross_segment_padding_s` | `1`; extend each gross-motion window by one second on both sides, within the recording. |
| `ICA_seed`, `ICA_method`, `ICA_extended` | `715`, Infomax, extended mode; historical ICA settings. |
| `ICA_w_change`, `ICA_max_iter`, `ICA_decim` | `1e-8`, `1000`, and `2`; fitting tolerance, maximum iterations, and use of every second calibration sample during ICA fitting. |
| `ICA_fit_max_seconds` | `360`; cap selected calibration duration, not total recording duration. |
| `ICA_fit_selection`, `ICA_rank` | Describe deterministic calibration-window selection and numerical-rank checks. |
| `ICA_artifact_probability_threshold` | `0.8`; used to flag classification candidates, not to apply final component removal. |
| `ICA_auto_artifact_categories` | Muscle, eye blink, heart beat, line noise, and channel noise. |
| `ICA_other_policy` | The `other` category is not automatically excluded. |
| `epoch_tmin_s`, `epoch_tmax_s`, `baseline_s` | `−0.2`, `0.8`, and `[−0.2, 0]`; documented epoch/baseline intervals. Later selected scripts also contain their own literal sample/time limits. |
| `pilot_epoch_reject_ptp_uV`, `pilot_epoch_flat_ptp_uV` | `200` and `0.5`; original epoch-screen settings. |
| `epoch_ptp_sensitivity_uV` | Stored historical sensitivity values `[100, 150, 200]`; this list does not make the fixed residual-screen file search thresholds. |
| `signal_units` | MNE numerical volts after EEGLAB import, with native microvolt scaling assumed. |
| `trial_policy` | Describes the pilot's candidate-trial policy, subsequently extended in `cohort_common.py`. |
| `reference_sequence` | Describes the historical 60-channel ICA/finalization branch. Its interpolation statement does not describe the final 57-channel pre-ICA modelling route. |

#### `now()`

**Input:** none. **Return:** a timestamp string in ISO format, using the `America/Edmonton` time zone.

This gives status records a consistent local timestamp. It does not use or change EEG samples.

#### `serial(v)`

**Input:** a value or nested collection. **Return:** an equivalent value that JSON can save.

It handles dictionaries recursively, converts lists/tuples recursively, turns NumPy arrays into lists and NumPy scalar values into ordinary Python values, and replaces non-finite ordinary floating-point values with `None`. In JSON, `None` becomes `null`.

This prepares the usual NumPy objects for JSON. It is not a general-purpose validator: for example, a NumPy scalar is returned directly after `.item()`, so a non-finite NumPy scalar supplied on its own can still reach the writer as an invalid number and be rejected by `allow_nan=False`.

#### `save_json(p, v)`

**Inputs:** destination path `p`, information `v`. **Return:** no explicit return value.

It creates missing parent folders, passes the information through `serial()`, and writes indented JSON with a final newline. `allow_nan=False` prevents invalid JSON numeric tokens. This is a file-writing helper and can replace an existing file at the supplied path.

#### `sha(p)`

**Input:** a file path. **Return:** that file's SHA-256 fingerprint as a hexadecimal string.

It reads the file in 4 MiB blocks so the whole file need not be loaded at once. Matching fingerprints check byte identity; they do not certify signal quality or anonymize the contents.

#### `channels()`

**Input:** none. **Return:** a list of channel-name strings.

It reads `exception_review/channels_present_in_all_sources.txt` inside `AUDIT`, one name per line. The saved list controls both which channels are loaded and their order. The original list has 60 entries. This function does not produce the later fixed57 list.

#### `source_path(sub)`

**Input:** a coded identifier such as `sub-001`. **Return:** the expected source `.set` path:

```text
Data/<sub>/eeg/<sub>_task-Simon_eeg.set
```

This builds a filename; it does not read the recording.

#### `load_source(sub, preload=True)`

**Inputs:** identifier and whether to load samples into memory. **Return:** an MNE continuous `Raw` object.

It reads the EEGLAB recording, selects the channel names returned by `channels()`, explicitly puts them in that order, and attaches MNE's standard-1020 template electrode geometry. Missing required geometry produces an error. Finally, it checks the channel order and 500 Hz sampling frequency.

Template electrode locations are not individual measured electrode positions. Reading and checking the frequency is also different from resampling: this function performs no sampling-rate conversion.

#### `spans(raw)`

**Input:** a continuous recording. **Return:** `(start, stop)` pairs for its uninterrupted pieces, with the stop excluded.

It finds annotations whose description becomes `boundary` after removing spaces and ignoring letter case. Their times are converted to sample indices. It adds the beginning/end of the recording, removes duplicate or out-of-range cut points, and returns non-empty pieces.

For example, a break halfway through a recording produces two spans. Later filtering treats those spans separately.

#### `kernel(lo, hi, sf=500.)`

**Inputs:** low/high filter frequencies and sampling frequency. **Return:** FIR filter coefficients.

It asks MNE to design a zero-phase Hamming-window FIR band-pass filter using `firwin`. A coefficient array is a numerical recipe for filtering, not a filtered recording. For the historical 0.1–40 Hz/500 Hz analysis configuration, the coefficient array has 16,501 entries. Half-support is `(16501 − 1) / 2 = 8250` samples, or 16.5 seconds.

#### `filtered(raw, lo, hi)`

**Inputs:** recording and pass-band frequencies. **Return:** a new filtered `Raw` object.

The function:

1. Copies the recording information and finds its uninterrupted spans.
2. Reads each span's samples independently.
3. Filters that span with the explicit FIR/Hamming/zero-phase settings and `reflect_limited` padding.
4. Concatenates the filtered pieces in their original order.
5. Updates high-pass/low-pass metadata and restores the original annotations.
6. Checks that the number of samples has not changed.

It does not convolve across a recording boundary. Short spans remain in the stored array to preserve timing and dimensions; `edge_annotations()` marks unsupported regions unusable. Zero-phase filtering uses temporal context on both sides of a sample within a span, so this preprocessing is offline rather than a causal real-time filter.

#### `edge_annotations(raw)`

**Input:** a recording. **Returns:** MNE `BAD_filter_edge` annotations and the analysis filter's half-support in samples.

For a long span, it marks the first and last 8,250 samples with this configuration. If a span is no longer than twice the half-support, it marks the entire span. At 500 Hz, that whole-span condition is a duration of up to 33 seconds.

The function returns annotations; the caller attaches them. The guard accounts for finite filter support, not an independently verified artifact boundary.

#### `window_indices(raw, guard=True)`

**Inputs:** a recording and whether to reserve filter-support margins. **Return:** a list of sample-index pairs.

It creates complete, non-overlapping two-second windows within each span. With `guard=True`, windows start after the leading analysis-filter margin and end before the trailing margin. Incomplete leftovers are omitted, and windows never cross a boundary. With `guard=False`, the extra filter margins are zero.

This function creates candidate window locations. It does not itself remove every interval already carrying a `BAD` annotation.

#### `centered_window_metrics(raw)`

**Input:** a recording. **Return:** a pandas table with one row per window/channel.

For each guarded two-second window, it subtracts the instantaneous median across channels. This is a robust virtual reference for the diagnostic calculation. It then computes each channel's standard deviation and PTP, numerically expressed in assumed microvolts.

The columns are `window`, `start_sample0`, `stop_sample_exclusive`, `channel`, `std_uV`, and `ptp_uV`. The median-subtracted diagnostic array does not replace the saved analysis signal.

#### `good_reference(raw, bads)`

**Inputs:** recording and a list of previously flagged channel names. **Return:** the same recording object, modified in place.

It writes `bads` into the MNE channel metadata and applies an average EEG reference with `projection=False`, meaning the reference is applied immediately rather than stored as an unapplied projector. Channels marked bad are excluded from the reference calculation. This function neither interpolates those channels nor removes ICA components.

#### `add_gross_annotations(raw, bads)`

**Inputs:** diagnostic recording and flagged channels. **Return:** a per-window diagnostic table; also modifies recording annotations.

It considers the channels outside `bads`, subtracts their instantaneous median within each guarded window, and measures their PTP. A window is marked if either:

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

#### `base_mask(case, raw, segments)`

**Inputs:** source description, continuous recording, and uninterrupted sample spans. **Return:** one Boolean value per source sample.

The result begins as all `False`. If an existing annotation CSV is supplied, every interval whose description starts with `BAD` is converted from seconds to 500 Hz sample boundaries and marked `True`.

If that CSV is absent, the code requires an unresolved identity hold. It uses source-native `BAD` annotations and marks 8,250 samples at both ends of each span. It does not silently treat an unreviewed source as equivalent to one with the full inherited annotation history.

All intervals are clipped to the available recording. This is an exclusion list, not a replacement signal.

#### `main()`

**Input:** the frozen cohort-source configuration and referenced source files. **Return:** no explicit value; writes per-source masks and accounting records.

It first verifies the fixed inputs, requires that the global completion record does not already exist, loads the fixed57 channel names/neighbour indices, and checks the detector threshold of 200 assumed µV and guard of 8,250 samples.

For each of the original 147 sources, it verifies 500 Hz, zero-based starting sample, available required channels, and agreement between saved segment boundaries and the source's boundary annotations.

Some sources reuse exact sealed masks from the earlier source-scan stage. The code checks their base mask and segment agreement. Other sources are scanned using the same fixed detector:

1. Read the unfiltered available source-export values for the same 57 channels and convert numerically to assumed microvolts.
2. For each channel, subtract the average of its four fixed neighbour channels. This produces a local residual for detection only.
3. Move a two-second window, 1,000 samples, through each uninterrupted span in 250-sample/0.5-second steps. Include the final full window ending at the span's end even if it is off the regular grid.
4. Within a window, split each channel's residual into eight 125-sample/0.25-second blocks and take each block's median.
5. Compute the range of those eight medians. Flag the whole two-second window if any channel's range is **strictly greater than 200** assumed µV.
6. Merge flagged windows into continuous core intervals. Extend each core by 8,250 samples on both sides, clipped within its own uninterrupted span.
7. Combine the extended cores with the inherited base exclusions.

This is a range of block medians, not the original waveform's instantaneous PTP. The detector runs even on already excluded time so its extra guard can extend beyond an older annotation. Spans shorter than two seconds are not scanned and must already be entirely excluded by the base mask.

The available EEGLAB source is the earliest local export used here; its presence does not certify acquisition-raw provenance or physical voltage calibration.

**Mask arrays:**

| Name | Meaning when `True` |
| --- | --- |
| `base_BAD` | Excluded by inherited/base annotations. |
| `diagnostic_core` | Inside a detector-flagged source interval. |
| `core_plus_guard` | Inside a flagged interval or its filter-support guard. |
| `restricted_BAD` | `base_BAD OR core_plus_guard`; final sample exclusion for this stage. |
| `newly_BAD` | Added by the new guard and not already in `base_BAD`. |
| `segments` | A two-column integer array of span starts and excluded stops, not a Boolean mask. |

**Per-source outputs for newly scanned sources:** `all_source_windows.csv`, `flagged_source_windows.csv`, `merged_diagnostic_cores.csv`, `merged_core_plus_guard_intervals.csv`, `source_window_features.npz`, and `exact_sample_masks.npz`.

Every source also receives `SOURCE_MASK_STATUS.json`, which records reused/new scan status, paths/hashes, window counts, excluded/usable durations, added exclusion fraction, holds, configuration hash, and producer hash. Previously completed per-source records can be reused only after checks of the producer, configuration, and mask hashes.

**Global outputs:** `all147_source_time_accounting.csv`, `MASK_SHA256.csv`, and `MASKS_FROZEN_STATUS.json` inside `01_source_masks/`. The global manifest includes reused mask targets as well as files from this phase. Seconds are obtained by dividing sample counts by 500.

The final checks reverify fixed inputs and require the original `Text` directory to remain empty. There is no new model fit or application of a cleaning transform in this mask construction.

## 8. `03_audit_fixed57_trial_feasibility.py`

### Purpose and inputs

This file asks: **After applying the fixed rules, does each source have enough usable candidate trials?** It produces a trial-by-trial decision table rather than a trained model.

It uses the same cohort-audit helper `H`, the frozen sample masks, existing `trial_alignment_candidates.csv`, reviewed bad-channel records, and available 0.1–40 Hz pre-ICA FIF streams. The behavioural alignment was established upstream; this script consumes and checks that record rather than inventing a new correspondence.

#### `task_rule(c)`

**Input:** a candidate-trial table. **Return:** a NumPy Boolean array.

It implements the same eight primary eligibility conditions described for `cohort_common.primary_mask()`: accuracy 1, RT at least 100 ms, condition 1/2, exactly one behavioural candidate and response marker, rounded absolute RT discrepancy at most 10 ms, and no out-of-recording/cross-boundary epoch. It has no upper RT threshold.

The rule appears in this file explicitly so this stage's decision is visible in its own source. It still does not include the artifact-mask or amplitude checks; `main()` combines those later.

#### `count_fields(keep, conditions, tag)`

**Inputs:** Boolean retained-row mask, condition codes, and a text prefix. **Return:** a three-entry dictionary.

For a prefix such as `fixed57_QC_after`, it returns the overall count and counts for condition 1 and condition 2 using names ending `_total`, `_condition1`, and `_condition2`. This saves separate counts at each processing stage.

#### `feasible(counts, tag)`

**Inputs:** a count dictionary and the desired prefix. **Return:** one Boolean.

It returns `True` only for at least 100 trials overall and at least 40 in each condition. For example, 100 trials split 70/30 fail because condition 2 has fewer than 40. This is count feasibility, not clinical/signal approval.

#### `main()`

**Input:** frozen source masks, configuration, candidate alignment records, and available pre-ICA signals. **Return:** no explicit value; writes trial ledgers and summaries.

It verifies the completed 147-source mask phase and rehashes its manifest targets. It then loops over the configured sources:

1. Select this source's candidate rows with a non-negative behavioural-row index and give them a local `candidate_index0`.
2. Convert the S1 sample locations to integers and check that rounding did not change them materially.
3. Set epoch boundaries to `S1 − 100` and `S1 + 401` with the latter excluded. This selects exactly 501 samples.
4. Check the whole epoch is inside the recording and a single uninterrupted span.
5. Check whether any epoch sample overlaps `base_BAD`, then whether any overlaps `restricted_BAD`.
6. Apply `task_rule()`.
7. If a pre-ICA stream exists, check sample count, starting sample zero, 500 Hz, no unapplied projectors, filter metadata of 0.1/40 Hz, and agreement with reviewed bad-channel names.
8. Select and order the configured 57 channels, check finite samples, and subtract their instantaneous mean.
9. For each valid epoch, calculate each channel's PTP. Require maximum PTP `<= 200` and minimum PTP `>= 0.5` assumed µV.
10. Combine task, annotation and signal checks; count trials at each stage; test count feasibility.

Mask overlap uses cumulative sums: subtracting the cumulative total at the epoch start from that at the excluded stop gives the number of excluded samples inside the epoch. A count of zero means no mask overlap.

**Important ledger columns:**

| Column | Meaning |
| --- | --- |
| `epoch_sample_start0`, `epoch_sample_stop_exclusive` | Exact source sample limits. |
| `within_recording`, `within_single_source_segment` | Geometric/time-boundary checks. |
| `task_rule_before_annotation` | Passes behavioural/task eligibility. |
| `base_annotation_pass`, `restricted_annotation_pass` | No overlap with the corresponding mask. |
| `signal_QC_assessed` | The signal was available and this epoch could be assessed. |
| `fixed57_signal_QC_pass` | Passes the initial amplitude/flatness check. |
| `max57_PTP_uV`, `min57_PTP_uV` | Largest/smallest channel PTP. |
| `primary_task_annotation_before/after` | Task rule combined with the base/restricted annotation mask. |
| `primary_fixed57_QC_before/after` | The preceding combination plus the signal gate. |

The words `before` and `after` here compare base versus restricted annotations. They do not mean before/after ICA.

If a stream is unavailable, signal assessment is not silently treated as successful: numerical values remain missing, signal-pass flags are false, and signal-based count/feasibility fields are saved as `None` where appropriate. Existing identity/quarantine flags remain recorded.

Per-source outputs are `all_mapped_trial_decisions.csv`, `all57_trial_PTP_uV.npz` with shape `(candidate trials, 57)` for PTP, and `TRIAL_STATUS.json`. The global outputs under `02_trial_feasibility/` are `all147_label_independent_trial_counts.csv`, `TRIAL_COUNTS_SHA256.csv`, and `TRIAL_COUNTS_FROZEN_STATUS.json`.

A completed per-source trial status is reused after a producer-hash check; that branch does not independently reconstruct every saved PTP value. Separate original verification stages provide further checks. All `approved_for_modeling` fields written here remain `False`.

## 9. `02_prepare_same_trial_evidence.py`

### Purpose and the two signal versions

This file turns accepted candidate locations into saved trials, measures their signals, and prepares inspection material. It loads `01_freeze_quality_scope.py` as `H` and works with 107 candidate sources at this historical stage.

It compares the **same trial IDs** from two existing signal versions:

- `current_preICA`: the pre-ICA stream used for the main modelling route.
- `legacy_cleaned`: an existing historical cleaned stream used for matched diagnostics.

It does not fit ICA or apply a new component-removal procedure. The historical stream is read as an input. Diagnostic averages and spectra are not substituted for the individual trials later sent to the model.

#### `metrics(x, nb, names)`

**Inputs:** voltage data `x` shaped `(N, 57, 501)` in assumed µV, neighbour indices `nb`, and ordered channel names `names`. **Return:** a dictionary of arrays.

First it computes the local residual:

```text
local signal = channel signal − mean of its four neighbour signals
```

For covariance and neighbour correlation, it separately subtracts each trial/channel's temporal mean. This temporary centring is for those measurements; it does not rewrite the saved trial.

**Every returned measurement:**

| Dictionary key | Shape | Meaning |
| --- | --- | --- |
| `PTP_uV` | `(N, 57)` | Original trial/channel maximum minus minimum across all 501 samples. |
| `RMS_uV` | `(N, 57)` | Magnitude of the baseline-corrected waveform, `sqrt(mean(x²))`. |
| `local_PTP_uV` | `(N, 57)` | PTP of the local-neighbour residual. |
| `local_RMS_uV` | `(N, 57)` | RMS of that residual. |
| `local_block_step_uV` | `(N, 57)` | Largest absolute change between adjacent quarter-second local-residual block medians. |
| `neighbor_correlation` | `(N, 57)` | Temporal correlation between a channel and its neighbour average, after temporal centring. |
| `fast_RMS_uV` | `(N, 57)` | Square root of integrated 20–40 Hz power. |
| `fast_power_fraction_1_40` | `(N, 57)` | Power in 20–40 Hz divided by power in 1–40 Hz. |
| `frontal_proxy_PTP_uV` | `(N,)` | PTP of the frontal-minus-central/posterior scalp contrast defined below. |
| `frequency_Hz` | `(251,)` | Welch frequency bins from 0 to 250 Hz in 1 Hz increments for these settings. |
| `median_PSD_uV2_per_Hz` | `(57, 251)` | Median PSD across the trials for each channel/frequency. |
| `channel_covariance_uV2` | `(57, 57)` | Cross-channel covariance after temporal centring within each trial, divided by `N × 501`. |
| `covariance_eigenvalues_uV2` | `(57,)` | That covariance matrix's eigenvalues, in descending order. |

**The local block-step calculation:** it uses the first 500 samples, reshaped into four consecutive blocks of 125. For each block it takes the median, takes the three differences between adjacent medians, and keeps the largest absolute difference. The final sample at +800 ms is excluded from this particular calculation. It is therefore not a maximum single-sample voltage jump.

**The frontal contrast:**

```text
mean(Fp1, Fp2) − mean(Cz, CPz, O1, O2, Oz)
```

Its PTP is measured across all 501 samples. This uses scalp EEG, not a dedicated eye-movement channel, and does not prove an excursion is ocular.

**The spectral calculation:** Welch is called at 500 Hz with a periodic Hann window of length 500, `nperseg=500`, `noverlap=250`, constant detrending, and density scaling. A 501-sample epoch supplies one complete 500-sample window with these settings; the overlap argument does not create a second full window. The final epoch sample does not enter that spectrum. Band limits are inclusive; power is the sum of the selected PSD bins times the 1 Hz spacing. Tiny denominator floors prevent division by zero in correlation and power-fraction calculations.

Large correlations, eigenvalues, or fast-band power are descriptive values. This function does not use them to declare a channel clean or automatically remove one.

#### `prepare(case, cfg)`

**Inputs:** one source's frozen paths/status description and the stage configuration. **Return:** its evidence-status dictionary; also saves epochs, metrics, tables, and a figure.

If `EVIDENCE_STATUS.json` already exists, it checks the producer hash and every recorded output hash before returning the saved status. Otherwise it:

1. Checks the pre-ICA, legacy, trial-ledger, and sample-mask input files.
2. Keeps rows marked `primary_fixed57_QC_after` and checks the inherited 100-total/40-per-condition requirement.
3. Confirms that their full sample intervals avoid the restricted mask.
4. For each signal version, selects the same 57 ordered channels, applies their average reference, and slices exactly the same source-sample intervals.
5. Checks the resulting `(N, 57, 501)` shape and the source sampling information.
6. For `current_preICA`, requires no configured channel to remain marked bad, builds an MNE `EpochsArray` with stimulus times/condition codes, and applies baseline correction over −0.2 through 0 seconds.
7. Saves the current candidate epochs in double-precision FIF with overwrite disabled. It checks their maximum PTP against the existing trial ledger. Subtracting a constant baseline cannot change PTP apart from numerical rounding.
8. For `legacy_cleaned`, explicitly subtracts the mean of the first 101 samples from each channel/trial to apply the matching baseline interval.
9. Converts numerical volts to assumed microvolts for `metrics()` and saves the measurement arrays for both versions.
10. Builds per-trial/per-channel summaries, condition averages for diagnostic plots, and current-versus-legacy RMS differences on matched trials.
11. Selects six predetermined example positions, records their identities and duplicates, computes all channel-pair summaries, and saves a diagnostic figure.
12. Saves a status containing counts, summary values, output hashes, and explicit `approved_for_modeling=False`.

The current epochs' metadata also records `candidate_evidence_only=True`. Saving evidence is distinct from clearing quality holds.

**The six example-selection rules:**

| Slot | Selection |
| --- | --- |
| 0 | Trial with the largest maximum-channel PTP. |
| 1 | Trial with the largest local block-step metric. |
| 2 | Trial with the largest 90th percentile of channel fast-band RMS. |
| 3 | Trial with the largest frontal-contrast PTP. |
| 4 | Chronological row `floor((N − 1) × 0.25)`. |
| 5 | Chronological row `floor((N − 1) × 0.75)`. |

Ties in `argmax` use the first matching position. The code preserves duplicate selections and records them rather than replacing them with a more visually appealing example. Depending on the slot, it highlights the maximum-PTP channel, maximum-step channel, maximum-fast-RMS channel, or `Fp1`.

There are `57 × 56 / 2 = 1,596` unordered channel pairs. For each existing signal version, the code saves covariance-derived temporal correlation and a centred channel-difference RMS, `sqrt(max(0, Cii + Cjj − 2Cij))`. The non-negative floor protects against tiny numerical round-off. These pairwise summaries are not a model-input feature set or an automatic channel-removal rule.

**Outputs inside `01_candidate_evidence/<subject>/`:**

| File | Contents |
| --- | --- |
| `<subject>_fixed57_candidate_evidence-epo.fif` | Current pre-ICA, referenced, baseline-corrected individual trials in MNE numerical volts. |
| `current_preICA_metric_arrays.npz` | All metric arrays for current trials. |
| `legacy_cleaned_metric_arrays.npz` | The corresponding arrays for the historical signal version. |
| `all_retained_trial_quality_metrics.csv` | Per-trial metrics for both signal versions. |
| `all57_channel_quality_summaries.csv` | Per-channel medians and 95th percentiles of eight selected measurements. |
| `same_trial_pipeline_differences.csv` | Maximum/median channel RMS differences between the existing versions. |
| `matched_ERP_arrays.npz` | Time vector and condition-average waveforms for diagnostic comparison. |
| `fixed_example_selection.csv` | Selected trial/channel indices, condition, source sample, and duplicate information. |
| `fixed_example_arrays.npz` | Six selected waveform contexts for both versions, with channel/neighbour information. |
| `all1596_channel_pairs_per_arm.csv` | All unordered channel pairs for each version, sorted by absolute correlation. |
| `exact_candidate_trial_membership.csv` | Candidate index, source-event row, S1 sample, condition, accuracy, and RT. |
| `fixed_signal_quality_evidence.png` | A 3 × 3 diagnostic figure: six trial views, spectra, and Fz/Cz condition averages. |
| `EVIDENCE_STATUS.json` | Counts, summaries, producer hash, output hashes, and unresolved approval state. |

The status also describes covariance dimensions needed for 99.9% of summed non-negative eigenvalue magnitude and the number above a relative `1e-8` cutoff. These are numerical summaries, not a count of independent neural processes.

#### `main()`

**Input:** frozen 107-case configuration. **Return:** no explicit value; loops over `prepare()` and writes a global preparation record.

It verifies the inputs, refuses an existing global preparation terminal, and uses a two-thread limit for the per-case work. It prints progress every five cases and at the final indexed case.

It also saves `current_mean_reference_operator.npz`, containing:

```text
J57 = identity matrix − all-ones matrix / 57
```

Multiplying channel data by this matrix subtracts the instantaneous channel average. The singular values document the reference's algebraic rank reduction; this is not a new learned representation.

The global `02_summary/PREPARATION_STATUS.json` reports 107 cases, six contexts per case, no new fits/ICA applications, and pending review. It rechecks the inputs and empty original `Text` directory. The guarded bottom block calls this function only on direct execution.

## 10. `02_apply_fixed_screen.py`

### Purpose and prerequisites

This file decides which existing candidate epochs pass one frozen residual screen. It loads `01_freeze_screen.py` as `H` and consumes the saved candidate membership and current pre-ICA metric arrays. It does not refilter, re-reference, baseline-correct, or physically rewrite an epoch FIF.

The limits are read from the external frozen configuration, not defined as numeric threshold literals in this file. The original configuration specifies:

| Rejection test | Threshold |
| --- | --- |
| Largest of 57 channel PTP values | Greater than 100 assumed µV. |
| Largest of 57 local block-step values | Greater than 50 assumed µV. |
| Frontal scalp-contrast PTP | Greater than 100 assumed µV. |

All comparisons are strict `>`. A value exactly equal to its limit passes that particular test. Passing one test does not compensate for failing another.

#### `main()`

**Input:** fixed screen configuration and previously saved metric/membership files. **Return:** no explicit value; saves decisions and index arrays.

For each of the 107 cases, it:

1. Loads exact candidate-trial membership and the current metric arrays.
2. Takes maximum channel PTP, maximum local block step, frontal-contrast PTP, and trial-wise channel 90th-percentile fast RMS.
3. Creates three Boolean rejection columns using the fixed thresholds.
4. Encodes rejection reasons in a bitmask: channel PTP contributes `1`, local step contributes `2`, frontal contrast contributes `4`.
5. Retains a trial only if none of the three flags is true.
6. Saves the full decision table and exact retained/rejected row indices.
7. Counts all and condition-specific retained trials and applies the 100/40/40 participant-count requirement.

For example, bitmask `0` means no rejection reason, `3` means PTP and step, and `7` means all three reasons. Individual rejection counts can overlap and therefore should not simply be added to estimate the number of rejected trials.

Fast RMS is recorded for diagnostics but is not a fourth rejection test. The file does not search thresholds, choose a rule from classifier scores, or add new candidate trials.

**Per-source outputs:**

- `all_candidate_epoch_decisions.csv`: original membership, metrics, rejection reasons, retained flag, and `approved_for_modeling=False`.
- `exact_subset_indices.npz`: `retained_rows0`, `rejected_rows0`, full `candidate_index0`, and Boolean `retained_mask`.

**Global outputs under `01_trial_decisions/`:**

- `all107_counts_before_group_join.csv`: before/after counts and count feasibility, with quality/approval fields left unresolved.
- `SCREEN_STATUS.json`: reports one parameter condition, trial totals, feasible case count, producer hash, and zero approvals.

The code asserts 107 input cases and 26,686 pre-screen candidate epochs. It preserves `legacy_hold_cleared=False` for every case. The later final modelling cohort contains 73 count-feasible participants; this is not an automatic clean-cohort certification.

The frozen screen was a development-informed engineering rule. It is not a universal EEG artifact classifier, and smaller/persistent artifacts can remain while genuine EEG events can also be excluded.

## 11. `03_prepare_dataset_and_preflight.py`

### Purpose and dependencies

This file packages screened individual trials into NumPy arrays for the original fixed pilot split. It also checks the sampling and model interfaces before full encoder training.

It loads `01_freeze_pilot_scope.py` as `H` and `02_model_and_math.py` as `M`. Both are external to this eight-file folder. It additionally uses NumPy's memory-mapped `.npy` writer, pandas, MNE, Torch, `copy` for a separate smoke-test model, and `time` for timing.

There is one defined function in the file.

#### `main()`

**Inputs:** frozen pilot configuration, candidate FIF files, membership tables, retained-row arrays, and a passing model/math self-test. **Return:** no explicit value; writes caches, metadata, sampling arrays, an initial checkpoint, and preflight records.

### Part A: Check prerequisites

It calls the frozen helper's verification and model configuration functions, refuses an existing completed preflight status, and reads `MODEL_MATH_SELFTEST.json`. That record must say `PASS` and identify the unchanged `02_model_and_math.py` by its hash.

### Part B: Allocate the training and heldout arrays

The two subject lists are already fixed in the external configuration. This function does not choose a new cross-validation split.

For each role, it counts retained indices, then creates a memory-mapped `float32` array shaped `(total trials in that role, 57, 501)`. Memory mapping lets the file be written in participant-sized blocks rather than requiring an additional complete in-memory copy.

Existing target arrays cause an assertion failure. Output directories must already have been prepared by the original stage setup.

### Part C: Copy the exact retained epochs

For each participant, the function:

1. Reads the saved candidate FIF.
2. Checks exact channel order and 500 Hz.
3. Reads the membership table and residual-screen indices.
4. Checks that the stored candidate-index sequence matches the membership rows.
5. Selects `retained_rows0` from the candidate epochs.
6. Applies the fixed unit conversion and writes that participant's block.
7. Checks finite values, expected shape, numerical conversion tolerance, and source-row identity.

The conversion is:

```python
scaled = (x * 1e6 / 10).astype(np.float32)
```

`x` is MNE's numerical volt representation. Multiplication by `1e6` expresses it in assumed microvolts; division by 10 gives the chosen model scale. A waveform value corresponding to 10 assumed µV becomes `1.0` in the model array.

This is a fixed scale factor. It is not per-trial z-scoring, per-channel standardization, min–max normalization, whitening, interpolation, or additional filtering.

The inverse check multiplies stored values by `1e-5` and compares them with the source numerical volts, requiring maximum error `<= 1e-11` V. This checks numerical float32 conversion, not independent physical calibration.

The function flushes the memory-mapped file, writes metadata, reopens the array, and checks its type and finite values. Its block-level inverse checks and metadata comparisons are explicit in the code; reopening alone is not a separate reconstruction of the original preprocessing.

### Part D: Keep an exact row-to-trial map

Every metadata row records:

| Column | Meaning |
| --- | --- |
| `cache_row0` | Zero-based row in the corresponding `.npy` file. |
| `subject` | Participant/source identifier. |
| `condition` | Task-condition code 1 or 2. |
| `candidate_index0` | This candidate's identifier in its source ledger. |
| `source_saved_epoch_row0` | Row of the candidate FIF from which the saved epoch was selected. |

The script checks contiguous cache-row numbering and disjoint training/heldout participant sets. It checks 15,483 combined trials and 73 combined participants.

The original partition is:

| Role | Participants | Array shape |
| --- | ---: | --- |
| Training | 58 | `(12622, 57, 501)` |
| Heldout | 15 | `(2861, 57, 501)` |
| Combined | 73 | `(15483, 57, 501)` |

These are a physical cache partition for the original fold, not 73 training participants plus an additional test cohort. Diagnosis labels are kept separately from this trial metadata; the `condition` column is not a diagnosis label.

### Part E: Save the fixed batch schedule

Using `np.random.default_rng(np.random.SeedSequence([42, 701]))`, it constructs 1,280 batches, each with 32 distinct training participants.

For each batch:

1. Select 32 participant indices uniformly without replacement.
2. For each chosen participant, select condition 1 or 2 with equal probability.
3. Select one eligible trial uniformly from that participant/condition pool.

A participant cannot occur twice in one batch, but participants and trials can reappear in later batches. Sampling participants before trials limits domination by people with more retained trials. It is not diagnosis-stratified sampling.

The code reconstructs the schedule with a separately initialized generator using the same specification and requires exact equality. It also saves one fixed first-trial anchor for each training participant/condition, yielding 116 anchors.

`training_sampling_schedule.npz` contains `batch_rows0` shaped `(1280, 32)` and `anchor_rows0` shaped `(116,)`. `training_sampling_counts.csv` records actual per-participant/per-condition draw counts. Across the schedule there are 40,960 trial draws and, with two views per draw, 81,920 augmented views per method.

### Part F: Check the model interface without a training run

The script sets Torch seed 42, constructs `M['SSLModel']()`, and saves its initial state/hash. It reads the first scheduled training batch and asks `M['augment']()` for two versions of it.

The external fixed pilot augmentation configuration specifies amplitude scaling in `[0.8, 1.2]`, Gaussian noise with model-scale SD `0.1` (1 assumed µV), and one shared-across-channels temporal mask of 25 samples/50 ms per view. The augmentation implementation is in the absent model helper. These temporary model checks do not overwrite the stored EEG arrays with augmented signals.

A deep copy of the initialized model receives the concatenated two-view batch, shaped `(64, 57, 501)`. Twice, the script calculates the contrastive loss, runs backpropagation, checks finite/non-zero gradients, and measures elapsed time. There is no optimizer update. The saved initial model's BatchNorm counters and state hash are checked to remain unchanged.

The external `ntxent()` function returns the loss and positive/negative-pair diagnostics; this script's smoke path uses the loss and checks gradients. A rough duration estimate multiplies the mean of the two smoke timings by 1,280. It excludes additional diagnostics/I/O and is not a guaranteed training duration.

### Files written

| Location | File | Contents |
| --- | --- | --- |
| `01_dataset/` | `training_X.npy`, `heldout_X.npy` | The exact screened/scaled float32 individual trials. |
| `01_dataset/` | `training_metadata.csv`, `heldout_metadata.csv` | Row-to-participant/task/source-epoch mapping. |
| `01_dataset/` | `training_sampling_schedule.npz` | Prespecified batch and anchor rows. |
| `01_dataset/` | `training_sampling_counts.csv` | Sampling frequency by participant/condition. |
| `02_preflight/` | `initial_model.pt` | Untrained model state, seed, and state hash. |
| `02_preflight/` | `VERIFIED_DATASET_SHA256.csv` | Fingerprints and sizes of dataset/preflight input artifacts. |
| `02_preflight/` | `PREFLIGHT_STATUS.json` | Array counts, sampling checks, conversion errors, timings, smoke results, hashes, and completion timestamp. |

The status says `PASS_BEFORE_ANY_ENCODER_TRAINING` and records zero smoke optimizer steps. This preparation file does not perform the full SSL training, participant-level classification, or cross-validation evaluation. Its guarded bottom block calls `main()` when launched directly.

## 12. Files, paths, and missing dependencies

### Original locations

The original source locations are shown below because the code uses their folder depth and sibling relationships. They explain the source; they are not additional files supplied by this eight-file repository.

```text
<original project>/
├── Data/
└── second paper ssl/
    ├── Codes/
    │   ├── 03_preprocessing_pilot/pilot_common.py
    │   ├── 04_cohort_preprocessing/
    │   │   ├── cohort_common.py
    │   │   └── 03_prepare_and_fit_ica.py
    │   ├── 24_cohort_source_attrition/
    │   │   ├── 02_make_label_independent_masks.py
    │   │   └── 03_audit_fixed57_trial_feasibility.py
    │   ├── 25_candidate_signal_quality/02_prepare_same_trial_evidence.py
    │   ├── 26_residual_epoch_screen/02_apply_fixed_screen.py
    │   └── 28_ssl_encoder_pilot/03_prepare_dataset_and_preflight.py
    ├── outputs/
    └── Text/   # Kept empty in the original project.
```

Stage numbers in code-folder names and output-folder names sometimes differ by one. The paths below are the actual output roots used by the relevant original stages:

| Original code stage | Output root inside `second paper ssl/outputs/` |
| --- | --- |
| Pilot toolbox | `03_preprocessed_data/pilot/` |
| Cohort preparation | `03_preprocessed_data/cohort/` |
| `24_cohort_source_attrition` | `23_cohort_source_attrition/` |
| `25_candidate_signal_quality` | `24_candidate_signal_quality/` |
| `26_residual_epoch_screen` | `25_residual_epoch_screen/` |
| `28_ssl_encoder_pilot` | `27_ssl_encoder_pilot/` |

### Direct local code dependencies outside the flat folder

| File in this repository | Additional original code it expects |
| --- | --- |
| `cohort_common.py` | `pilot_common.py` in the original `03_preprocessing_pilot` sibling folder, rather than beside it. |
| `03_prepare_and_fit_ica.py` | Imports the cohort module, which then expects the original pilot path. |
| `02_make_label_independent_masks.py` | `01_freeze_cohort_audit.py` beside it and the original `23_source_transient_selection/02_scan_and_measure_selection.py`. |
| `03_audit_fixed57_trial_feasibility.py` | `01_freeze_cohort_audit.py` beside it. |
| `02_prepare_same_trial_evidence.py` | `01_freeze_quality_scope.py` beside it. |
| `02_apply_fixed_screen.py` | `01_freeze_screen.py` beside it. |
| `03_prepare_dataset_and_preflight.py` | `01_freeze_pilot_scope.py` and `02_model_and_math.py` beside it. |

Those helpers themselves load earlier stage helpers and frozen records. Restoring just one missing helper filename would not restore the complete dependency chain. Moving the files also changes `Path(__file__).resolve().parents[...]`, so the inferred root may point somewhere unintended.

### Data and record dependencies

The original workflow additionally requires source `.set`/`.fdt` recordings and associated task records; the existing alignment table and common-channel list; reviewed channel/annotation decisions; fixed neighbour indices; continuous pre-ICA FIF streams; source masks; trial ledgers; candidate epochs and metric arrays; exact retained rows; frozen split/configuration records; and the manifests/status records checked by the stage helpers.

The eight scripts do not regenerate every one of those upstream artifacts. No recordings or generated model-input arrays are included in this source-code collection.

### Python libraries

The original working research environment used Python 3.12.13 with these relevant installed versions:

| Package | Recorded version | Role |
| --- | --- | --- |
| MNE | 1.11.0 | EEG file I/O, metadata, filtering, epochs, reference, ICA, topographic plots. |
| NumPy | 2.4.3 | Numerical arrays, indexing, random sampling, saved array files. |
| SciPy | 1.17.1 | Welch spectra and numerical signal-processing support. |
| pandas | 3.0.1 | Trial/participant tables and CSV output. |
| Matplotlib | 3.10.8 | Saved diagnostic figures. |
| threadpoolctl | 3.6.0 | Limits numerical-library worker threads. |
| mne-icalabel | 0.8.1 | Historical component classification. |
| PyTorch | 2.10.0 | ICLabel backend and the cache-builder's model preflight. |

EEGLAB I/O and these libraries also have their own dependencies. This table records the original environment; it is not a complete portable dependency lock or a claim that the flat repository has been run end to end.

## 13. What the final arrays contain

The final exploratory modelling data comprise **15,483 trials from 73 participants**, with 44 Parkinson's disease participants and 29 controls. Individual participants contribute different numbers of trials. The case count changes across the original stages: 147 source records were audited, 107 sources entered the candidate-evidence/residual-screen stage, and 73 met the final retained-count requirements. These are successive processing populations, not three independent cohorts.

Every stored modelling trial is still a channel-by-time waveform. The condition-average ERPs, PSDs, neighbour correlations, and figures saved for inspection are separate outputs. They do not replace the individual waveforms in `training_X.npy` and `heldout_X.npy`.

The model receives batches shaped:

```text
B × 57 × 501
```

For example, the original scheduled training batch has shape `(32, 57, 501)`. Its two augmented views are concatenated to `(64, 57, 501)` for the smoke-test contrastive calculation. The unchanged saved arrays contain one version of each retained individual trial before those temporary training augmentations.

The fixed57 channel order is:

```text
AF3 AF4 AF7 AF8 AFz
C1 C2 C3 C4 C5 C6
CP1 CP2 CP3 CP4 CP5 CP6 CPz Cz
F1 F2 F3 F4 F5 F6 F7 F8
FC1 FC2 FC3 FC4 FC5 FC6 FCz
FT7 FT8 Fp1 Fp2 Fz
O1 O2 Oz
P1 P2 P3 P4 P5 P6 P7 P8
PO7 PO8 POz T7 T8 TP7 TP8
```

This list has no `Pz`. Channel identity and order come from the fixed analysis configuration; the scripts do not invent a missing electrode or fill it by interpolation in the main route.

## 14. Important interpretation limits

- **Passing the numerical screen is not a declaration of clean EEG.** Quality remains unresolved for 68 of the 73 participants. The other five are not thereby independently certified clean. Qualified independent human EEG adjudication remains pending.
- **The main route is pre-ICA.** ICA fitting code and legacy comparison outputs are present in these files, but the final current modelling epochs do not receive subsequent project ICA component removal or interpolation.
- **The thresholds are engineering decisions for this exploratory workflow.** They are not established diagnostic boundaries separating neural from non-neural activity. The source-local, local-step and frontal-proxy calculations can miss artifacts and can reject genuine EEG excursions.
- **The physical unit convention is assumed.** The numerical conversions are explicit and checked, but acquisition-level voltage calibration is not independently established here.
- **Task condition and diagnosis are different labels.** Conditions 1/2 belong to individual Simon-task trials. Parkinson's disease/control labels belong to participants and are stored separately from the cache metadata described above.
- **Participant separation matters.** The cache builder checks its training and heldout participant lists are disjoint. This one check does not, by itself, establish every downstream cross-validation or SSL-pretraining boundary; those require the separate training/evaluation protocol.
- **This is historically development-exposed research data.** The scripts and saved diagnostics do not create an untouched confirmation cohort, establish neural specificity, or provide clinical validation.
- **Status names have narrow meanings.** A software `PASS`, a count-feasible case, or a completed preparation record means its specified checks succeeded. It does not silently complete external human review. Existing `approved_for_modeling=False` and quality-hold records are preserved in the relevant processing stages.

This README documents the eight existing source files and their original dependencies. Writing it does not rerun preprocessing, alter the scientific settings, or modify the Python files.
