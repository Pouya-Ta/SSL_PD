"""Cohort configuration and unchanged, verified pilot signal primitives."""
from pathlib import Path
import importlib.util
import copy
import sys
import os

CODE=Path(__file__).resolve().parent
PROJECT=CODE.parents[2]
os.environ["MPLCONFIGDIR"]=str(PROJECT/"second paper ssl/outputs/03_preprocessed_data/cohort/runtime_cache/matplotlib")
os.environ["XDG_CACHE_HOME"]=str(PROJECT/"second paper ssl/outputs/03_preprocessed_data/cohort/runtime_cache")
PILOT_CODE=CODE.parent/"03_preprocessing_pilot"
spec=importlib.util.spec_from_file_location("verified_pilot_common",PILOT_CODE/"pilot_common.py")
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from datetime import datetime
import json,os,hashlib
import numpy as np
import pandas as pd
import mne

OUT=PROJECT/"second paper ssl/outputs/03_preprocessed_data/cohort"
AUDIT=base.AUDIT
PILOT=PROJECT/"second paper ssl/outputs/03_preprocessed_data/pilot"
SUBJECTS=[f"sub-{i:03d}" for i in range(1,148)]
CONFIG=copy.deepcopy(base.CONFIG)
CONFIG.update(scope="Stage 04 cohort preprocessing only; no SSL/classifier fitting",subjects=SUBJECTS,
 trial_policy="Preserve all unique Stage 02 timing candidates; primary trial eligibility specified separately below",
 channel_flags="Review candidates only; explicit per-participant decisions required",
 primary_accuracy_code=1,primary_RT_min_ms=100.,primary_RT_max_ms=None,
 primary_require_single_response=True,primary_RT_agreement_max_ms=10.,
 primary_minimum_trials_total=100,primary_minimum_trials_per_condition=40,
 maximum_interpolated_channels=6,ICA_minimum_calibration_s=60.,
 review_IC_exclusion_fraction_gt=1/3,review_signal_retention_fraction_lt=.5,
 review_anticipatory_response_fraction_gt=.1,
 minimum_trial_sensitivity_total=[50,80,100,150],RT_min_sensitivity_ms=[100,150,200],
 unresolved_source_behavior_subjects=["sub-016","sub-061"],
 known_pilot_quality_quarantine=["sub-048"],
 scientific_approval="Algorithmically eligible cases remain research candidates pending expert confirmation; no untouched preregistration claim")
base.CONFIG=CONFIG
base.OUT=OUT
for name in ["now","serial","save_json","sha","channels","source_path","load_source","spans","kernel","filtered","edge_annotations","window_indices","centered_window_metrics","good_reference","add_gross_annotations","clean_windows","self_check"]:
    globals()[name]=getattr(base,name)
os.environ["MPLCONFIGDIR"]=str(OUT/"runtime_cache/matplotlib")
os.environ["XDG_CACHE_HOME"]=str(OUT/"runtime_cache")


def assert_frozen():
    actual=json.loads((OUT/"cohort_configuration.json").read_text())
    assert actual==CONFIG,"Configuration changed; a versioned scientific amendment is required"
    status=json.loads((OUT/"00_protocol/PROTOCOL_STATUS.json").read_text())
    assert status["configuration_sha256"]==sha(OUT/"cohort_configuration.json")


def primary_mask(metadata):
    """Explicit deployment-independent trial rule, before participant counts."""
    return (metadata.behavior_accuracy.eq(CONFIG["primary_accuracy_code"])
       &metadata.behavior_RT_ms.ge(CONFIG["primary_RT_min_ms"])
       &metadata.behavior_congruency.isin([1,2])
       &metadata.n_behavior_candidates.eq(1)
       &metadata.n_response_markers.eq(1)
       # Source clocks are stored as floating seconds. Canonicalize computed
       # millisecond errors to 1e-6 ms (one nanosecond), far finer than the
       # 2 ms EEG sampling, so serialization cannot flip the exact 10 ms edge.
       &metadata.RT_error_ms.abs().round(6).le(CONFIG["primary_RT_agreement_max_ms"])
       &~metadata.epoch_outside_recording.astype(bool)
       &~metadata.epoch_crosses_internal_boundary.astype(bool))


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    result=self_check()
    # Verify eligibility edge cases independently of any EEG/model result.
    trial=pd.DataFrame({"behavior_accuracy":[1,1,1,2,1,1,1],"behavior_RT_ms":[100,99,500,500,500,500,500],
      "behavior_congruency":[1]*7,"n_behavior_candidates":[1]*7,"n_response_markers":[1,1,1,1,2,1,1],
      "RT_error_ms":[10,0,10.01,0,0,0,0],"epoch_outside_recording":[False]*7,
      "epoch_crosses_internal_boundary":[False]*6+[True]})
    assert primary_mask(trial).tolist()==[True,False,False,False,False,True,False]
    result["primary_eligibility_boundary_cases"]="PASS"
    save_json(OUT/"00_protocol/primitive_and_eligibility_checks.json",result)
    print(json.dumps(result,indent=2))
