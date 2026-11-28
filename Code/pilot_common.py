"""Shared, explicitly configured routines for the authorized six-source pilot."""
from __future__ import annotations
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT=Path(__file__).resolve().parents[3]
OUT=PROJECT/"second paper ssl/outputs/03_preprocessed_data/pilot"
AUDIT=PROJECT/"second paper ssl/outputs/02_raw_data_audit/full_audit"
os.environ.setdefault("MPLCONFIGDIR",str(OUT/"runtime_cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME",str(OUT/"runtime_cache"))
os.environ.setdefault("MNE_DONTWRITE_HOME","true")
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
import matplotlib
matplotlib.use("Agg")
import mne
import numpy as np
import pandas as pd
from scipy.signal import freqz

SUBJECTS=["sub-001","sub-002","sub-003","sub-048","sub-068","sub-147"]
CONFIG={"scope":"Six-recording preprocessing pilot only; no final cohort or model training.",
 "subjects":SUBJECTS,"sfreq_Hz":500.,"channel_basis":"60 common standard_1020 names in fixed alphabetical order",
 "qc_filter_Hz":[1.,40.],"analysis_filter_Hz":[.1,40.],"ica_filter_Hz":[1.,100.],
 "filter_method":"fir","fir_design":"firwin","fir_window":"hamming","filter_phase":"zero",
 "l_trans_bandwidth":"auto","h_trans_bandwidth":"auto","padding":"reflect_limited",
 "filter_edge_guard":"half of analysis FIR length at each continuous-segment edge; entire shorter segments excluded",
 "qc_window_s":2.,"flat_ptp_uV":.5,"flat_fraction_flag":.2,
 "gross_ptp_uV":1000.,"gross_window_fraction_flag":.2,"log_std_robust_z_flag":5.,
 "channel_flags":"Review candidates only; final pilot bads require documented review",
 "gross_segment_single_channel_ptp_uV":2000.,"gross_segment_channel_ptp_uV":500.,
 "gross_segment_channel_fraction":.2,"gross_segment_padding_s":1.,
 "ICA_seed":715,"ICA_method":"infomax","ICA_extended":True,"ICA_w_change":1e-8,
 "ICA_max_iter":1000,"ICA_decim":2,"ICA_fit_max_seconds":360.,
 "ICA_fit_selection":"Deterministically spaced eligible 2-second windows, diagnosis-blind; no baseline correction",
 "ICA_rank":"number of non-bad fitted channels minus one, checked against numerical covariance rank",
 "ICA_artifact_probability_threshold":.8,"ICA_auto_artifact_categories":["muscle artifact","eye blink","heart beat","line noise","channel noise"],
 "ICA_other_policy":"Never automatically excluded; inspect candidates and retain uncertainty",
 "epoch_tmin_s":-.2,"epoch_tmax_s":.8,"baseline_s":[-.2,0.],
 "pilot_epoch_reject_ptp_uV":200.,"pilot_epoch_flat_ptp_uV":.5,
 "epoch_ptp_sensitivity_uV":[100.,150.,200.],"signal_units":"V (MNE EEGLAB importer assumes native microvolts)",
 "trial_policy":"Only unique Stage 02 timing candidates; no task/RT cutoff or final analysis approval",
 "reference_sequence":"average of non-bad common channels for ICA; interpolate after ICA, then average of all 60"}


def now():return datetime.now(ZoneInfo("America/Edmonton")).isoformat()


def serial(v):
    if isinstance(v,dict):return {str(k):serial(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [serial(x) for x in v]
    if isinstance(v,np.ndarray):return serial(v.tolist())
    if isinstance(v,np.generic):return serial(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v


def save_json(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(serial(v),indent=2,allow_nan=False)+"\n")


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""):h.update(block)
    return h.hexdigest()


def channels():return (AUDIT/"exception_review/channels_present_in_all_sources.txt").read_text().splitlines()


def source_path(sub):return PROJECT/"Data"/sub/"eeg"/f"{sub}_task-Simon_eeg.set"


def load_source(sub,preload=True):
    raw=mne.io.read_raw_eeglab(source_path(sub),preload=preload,verbose="error")
    names=channels();raw.pick(names);raw.reorder_channels(names)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"),on_missing="raise",verbose="error")
    assert raw.ch_names==names and raw.info["sfreq"]==CONFIG["sfreq_Hz"]
    return raw


def spans(raw):
    boundaries=raw.annotations.onset[np.array([str(x).replace(" ","").casefold()=="boundary" for x in raw.annotations.description])]
    cuts=np.unique(np.r_[0,np.round(boundaries*raw.info["sfreq"]).astype(int),raw.n_times])
    cuts=cuts[(cuts>=0)&(cuts<=raw.n_times)]
    return [(int(a),int(b)) for a,b in zip(cuts[:-1],cuts[1:]) if b>a]


def kernel(lo,hi,sf=500.):
    return mne.filter.create_filter(None,sf,lo,hi,method="fir",phase="zero",fir_window="hamming",fir_design="firwin",verbose="error")


def filtered(raw,lo,hi):
    """Explicit per-segment FIR filtering; never convolve across a boundary.

    Short source-start fragments are still filtered separately for continuity
    of stored dimensions, but their whole duration is flagged unusable.
    """
    info=raw.info.copy();segments=spans(raw);parts=[]
    for a,b in segments:
        x=raw.get_data(start=a,stop=b)
        y=mne.filter.filter_data(x,raw.info["sfreq"],lo,hi,method="fir",phase="zero",fir_window="hamming",fir_design="firwin",pad="reflect_limited",n_jobs=1,verbose="error")
        parts.append(y)
    with info._unlock():info["highpass"],info["lowpass"]=lo,hi
    result=mne.io.RawArray(np.concatenate(parts,axis=1),info,verbose="error")
    result.set_annotations(raw.annotations.copy())
    assert result.n_times==raw.n_times
    return result


def edge_annotations(raw):
    sf=raw.info["sfreq"];half=(len(kernel(*CONFIG["analysis_filter_Hz"],sf))-1)//2
    onset=[];duration=[]
    for a,b in spans(raw):
        if b-a<=2*half:
            onset.append(a/sf);duration.append((b-a)/sf)
        else:
            onset.extend([a/sf,(b-half)/sf]);duration.extend([half/sf,half/sf])
    return mne.Annotations(onset,duration,["BAD_filter_edge"]*len(onset)),half


def window_indices(raw,guard=True):
    sf=raw.info["sfreq"];width=int(CONFIG["qc_window_s"]*sf)
    half=(len(kernel(*CONFIG["analysis_filter_Hz"],sf))-1)//2 if guard else 0
    result=[]
    for a,b in spans(raw):
        left,right=a+half,b-half
        for start in range(left,max(left,right-width+1),width):result.append((start,start+width))
    return result


def centered_window_metrics(raw):
    rows=[]
    for k,(a,b) in enumerate(window_indices(raw)):
        x=raw.get_data(start=a,stop=b)
        # Robust virtual reference for diagnostic channel comparison only.
        x=x-np.median(x,axis=0,keepdims=True)
        sd=np.std(x,axis=1)*1e6;ptp=np.ptp(x,axis=1)*1e6
        for ch,std,amplitude in zip(raw.ch_names,sd,ptp):rows.append({"window":k,"start_sample0":a,"stop_sample_exclusive":b,"channel":ch,"std_uV":std,"ptp_uV":amplitude})
    return pd.DataFrame(rows)


def good_reference(raw,bads):
    raw.info["bads"]=list(bads)
    raw.set_eeg_reference("average",projection=False,verbose="error")
    return raw


def add_gross_annotations(raw,bads):
    good=[n for n in raw.ch_names if n not in bads]
    records=[];on=[];dur=[]
    for a,b in window_indices(raw):
        x=raw.get_data(picks=good,start=a,stop=b)
        x=x-np.median(x,axis=0,keepdims=True)
        ptp=np.ptp(x,axis=1)*1e6
        bad=(ptp.max()>CONFIG["gross_segment_single_channel_ptp_uV"] or np.mean(ptp>CONFIG["gross_segment_channel_ptp_uV"])>=CONFIG["gross_segment_channel_fraction"])
        records.append({"start_sample0":a,"stop_sample_exclusive":b,"max_good_channel_ptp_uV":ptp.max(),"fraction_good_channels_ptp_gt500uV":np.mean(ptp>500),"marked_gross":bool(bad)})
        if bad:
            left=max(0,a/raw.info["sfreq"]-CONFIG["gross_segment_padding_s"])
            right=min(raw.n_times/raw.info["sfreq"],b/raw.info["sfreq"]+CONFIG["gross_segment_padding_s"])
            on.append(left);dur.append(right-left)
    raw.set_annotations(raw.annotations+mne.Annotations(on,dur,["BAD_gross_motion"]*len(on)))
    return pd.DataFrame(records)


def clean_windows(raw):
    on=raw.annotations.onset[np.array([str(x).upper().startswith("BAD") for x in raw.annotations.description])]
    durations=raw.annotations.duration[np.array([str(x).upper().startswith("BAD") for x in raw.annotations.description])]
    selected=[]
    for a,b in window_indices(raw):
        if not np.any((on<b/raw.info["sfreq"])&(on+durations>a/raw.info["sfreq"])):selected.append((a,b))
    cap=int(CONFIG["ICA_fit_max_seconds"]/CONFIG["qc_window_s"])
    if len(selected)>cap:selected=[selected[i] for i in np.linspace(0,len(selected)-1,cap).round().astype(int)]
    return selected


def self_check():
    rng=np.random.default_rng(715)
    info=mne.create_info(["Fz","Cz"],500.,"eeg")
    first=rng.normal(size=(2,20000))*1e-6;second=rng.normal(size=(2,20000))*1e-6
    x=np.concatenate([first,second],axis=1)
    raw=mne.io.RawArray(x,info,verbose="error")
    raw.set_annotations(mne.Annotations([40.],[0.],["boundary"]))
    combined=filtered(raw,1.,40.)
    reference=np.concatenate([mne.filter.filter_data(v,500.,1.,40.,verbose="error") for v in [first,second]],axis=1)
    assert np.allclose(combined.get_data(),reference,atol=1e-18,rtol=0)
    assert spans(raw)==[(0,20000),(20000,40000)]
    for lo,hi in [CONFIG["analysis_filter_Hz"],CONFIG["ica_filter_Hz"]]:
        k=kernel(lo,hi);assert np.allclose(k,k[::-1],atol=1e-15)
    good_reference(raw,["Cz"])
    assert np.max(abs(raw.get_data(picks=["Fz"])))<1e-15
    return {"segmented_filter_matches_independent_segment_calls":"PASS","boundary_sample_spans":"PASS","symmetric_zero_phase_FIR":"PASS","bad_channel_excluded_from_reference":"PASS"}


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    save_json(OUT/"pilot_configuration.json",CONFIG)
    save_json(OUT/"filter_and_reference_self_checks.json",self_check())
    print("Boundary/filter/reference checks PASS. Pilot configuration saved.")
