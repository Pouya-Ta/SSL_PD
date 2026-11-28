"""Cohort preparation/ICA using the verified pilot implementation unchanged."""
from cohort_common import *
import argparse
import gc
import re
import time
import warnings
import matplotlib.pyplot as plt
from scipy.signal import welch
from threadpoolctl import threadpool_limits
from mne.preprocessing import ICA
from mne_icalabel.iclabel import iclabel_label_components

CLASSES=["brain","muscle artifact","eye blink","heart beat","line noise","channel noise","other"]


def prepare(subject):
    out=OUT/"02_ica"/subject;out.mkdir(parents=True,exist_ok=True)
    status={"status":"RUNNING","started_local":now()};save_json(out/"PREPARATION_STATUS.json",status)
    try:
        bads=json.loads((OUT/"reviewed_bad_channels.json").read_text())["subjects"][subject]["bads"]
        raw=load_source(subject)
        original_header={"channels":raw.ch_names,"n_samples":raw.n_times,"sfreq":raw.info["sfreq"],"segments":spans(raw)}
        qc=filtered(raw,*CONFIG["qc_filter_Hz"])
        edges,half=edge_annotations(qc);qc.set_annotations(qc.annotations+edges)
        gross=add_gross_annotations(qc,bads);gross.to_csv(out/"gross_window_review.csv",index=False)
        # Gross spans were found in a short-filter diagnostic stream. Guard
        # their long-filter influence explicitly, in addition to the 1 s
        # detection padding. This is not filtering through a discontinuity.
        on=[];dur=[]
        for a in qc.annotations:
            if a["description"]=="BAD_gross_motion":
                left=max(0,a["onset"]-half/500.);right=min(qc.n_times/500.,a["onset"]+a["duration"]+half/500.)
                on.append(left);dur.append(right-left)
        qc.set_annotations(qc.annotations+mne.Annotations(on,dur,["BAD_gross_filter_halo"]*len(on)))
        annotations=qc.annotations.copy();del qc;gc.collect()
        analysis=filtered(raw,*CONFIG["analysis_filter_Hz"])
        analysis.set_annotations(annotations);good_reference(analysis,bads)
        analysis.save(out/f"{subject}_analysis_before_ica_raw.fif",fmt="double",overwrite=True,verbose="error")
        del analysis;gc.collect()
        stream=filtered(raw,*CONFIG["ica_filter_Hz"])
        stream.set_annotations(annotations);good_reference(stream,bads)
        windows=clean_windows(stream)
        if len(windows)*CONFIG["qc_window_s"]<60:
            raise RuntimeError(f"Only {len(windows)*2} eligible ICA seconds after gross/edge guards; no fit forced")
        good=[c for c in channels() if c not in bads]
        matrix=np.stack([stream.get_data(picks=good,start=a,stop=b) for a,b in windows])
        info=mne.pick_info(stream.info,[stream.ch_names.index(c) for c in good])
        calibration=mne.EpochsArray(matrix,info,events=np.array([[a,0,1] for a,b in windows]),tmin=0.,baseline=None,verbose="error")
        calibration.save(out/f"{subject}_ica_calibration-epo.fif",fmt="double",overwrite=True,verbose="error")
        # Store singular spectrum of the actual decimated calibration samples.
        flat=matrix[:,:,::CONFIG["ICA_decim"]].transpose(1,0,2).reshape(len(good),-1)
        eigen=np.linalg.eigvalsh(flat@flat.T/flat.shape[1])[::-1]
        rank=int(np.sum(eigen>eigen[0]*1e-8));components=min(len(good)-1,rank)
        if components<2:raise RuntimeError("Insufficient numerical rank")
        np.save(out/"calibration_covariance_eigenvalues.npy",eigen)
        pd.DataFrame(windows,columns=["start_sample0","stop_sample_exclusive"]).to_csv(out/"ICA_calibration_windows.csv",index=False)
        ann=pd.DataFrame({"onset_s":annotations.onset,"duration_s":annotations.duration,"description":annotations.description})
        ann.to_csv(out/"continuous_annotations.csv",index=False)
        meta={"subject":subject,"bad_channels":bads,"fit_channels":good,"n_components":components,
            "numerical_rank_threshold_relative":1e-8,"calibration_seconds":len(windows)*2.,"calibration_samples_after_decim":flat.shape[1],
            "calibration_windows":len(windows),"gross_QC_windows":int(gross.marked_gross.sum()),
            "analysis_filter_half_support_s":half/500.,"gross_extra_filter_halo_s":half/500.,
            "original_dimensions":original_header,"minimum_ICA_seconds":60,"fit_selection_capped_at_s":CONFIG["ICA_fit_max_seconds"],
            "reference":"average of non-bad common channels; bad channels excluded until after ICA", "configuration_sha256":sha(OUT/"cohort_configuration.json"),
            "bad_channel_review_sha256":sha(OUT/"reviewed_bad_channels.json")}
        save_json(out/"preparation_metadata.json",meta)
        status.update({"status":"COMPLETED","completed_local":now(),"metadata":meta,"code_sha256":sha(Path(__file__))})
        save_json(out/"PREPARATION_STATUS.json",status)
        print(f"{subject}: prepared {len(windows)*2}s calibration, rank={components}, bads={bads}, gross windows={int(gross.marked_gross.sum())}",flush=True)
        del raw,stream,calibration,matrix,flat;gc.collect()
    except Exception as error:
        status.update({"status":"FAILED","error":repr(error),"completed_local":now()});save_json(out/"PREPARATION_STATUS.json",status);raise


def component_pages(ica,epochs,prob,out):
    maps=ica.get_components()
    info=mne.pick_info(epochs.info,[epochs.ch_names.index(c) for c in ica.ch_names])
    sources=ica.get_sources(epochs).get_data(copy=False)
    f,p=welch(sources,fs=epochs.info["sfreq"],nperseg=1000,axis=-1)
    psd=np.median(p,axis=0)
    top=prob.argmax(axis=1)
    for start in range(0,ica.n_components_,12):
        stop=min(start+12,ica.n_components_)
        fig,axes=plt.subplots(stop-start,2,figsize=(10,2.1*(stop-start)),squeeze=False,layout="constrained")
        for row,i in enumerate(range(start,stop)):
            mne.viz.plot_topomap(maps[:,i],info,axes=axes[row,0],show=False,contours=0,cmap="RdBu_r",sensors=True)
            axes[row,0].set_title(f"IC {i}: {CLASSES[top[i]]}, p={prob[i,top[i]]:.2f}",fontsize=9)
            axes[row,1].plot(f,10*np.log10(np.maximum(psd[i],1e-30)),lw=.8)
            axes[row,1].set(xlim=(1,110),xlabel="Hz",ylabel="Source PSD (dB)")
        fig.savefig(out/f"components_{start:02d}_{stop-1:02d}.png",dpi=110);plt.close(fig)
    # Compact overview of every component for visual triage.
    fig,axes=plt.subplots(int(np.ceil(ica.n_components_/8)),8,figsize=(16,2.25*np.ceil(ica.n_components_/8)),layout="constrained")
    for i,ax in enumerate(axes.ravel()):
        if i>=ica.n_components_:ax.axis("off");continue
        mne.viz.plot_topomap(maps[:,i],info,axes=ax,show=False,contours=0,cmap="RdBu_r",sensors=False)
        ax.set_title(f"{i} {CLASSES[top[i]]}\n{prob[i,top[i]]:.2f}",fontsize=8)
    fig.savefig(out/"all_component_maps.png",dpi=140);plt.close(fig)
    del sources


def fit(subject):
    out=OUT/"02_ica"/subject
    assert json.loads((out/"PREPARATION_STATUS.json").read_text())["status"]=="COMPLETED"
    status={"status":"RUNNING","started_local":now()};save_json(out/"ICA_FIT_STATUS.json",status)
    try:
        meta=json.loads((out/"preparation_metadata.json").read_text())
        epochs=mne.read_epochs(out/f"{subject}_ica_calibration-epo.fif",preload=True,verbose="error")
        ica=ICA(n_components=meta["n_components"],method="infomax",fit_params={"extended":True,"w_change":CONFIG["ICA_w_change"],"verbose":True},
                random_state=CONFIG["ICA_seed"],max_iter=CONFIG["ICA_max_iter"])
        mne.set_log_file(out/"infomax_iterations.log",overwrite=True)
        print(f"{subject}: fit extended Infomax on {meta['calibration_seconds']}s; {meta['n_components']} components",flush=True)
        started=time.monotonic()
        with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=2):
            warnings.simplefilter("always")
            ica.fit(epochs,picks=meta["fit_channels"],decim=CONFIG["ICA_decim"],verbose="INFO")
        elapsed=time.monotonic()-started
        mne.set_log_file(None)
        ica.save(out/f"{subject}_extended-infomax-ica.fif",overwrite=True,verbose="error")
        import torch
        torch.set_num_threads(2)
        with warnings.catch_warnings(record=True) as icwarnings:
            warnings.simplefilter("always")
            probabilities=iclabel_label_components(epochs,ica,inplace=True,backend="torch")
        assert probabilities.shape==(ica.n_components_,7) and np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(axis=1),1,atol=1e-5)
        table=pd.DataFrame(probabilities,columns=CLASSES);table.insert(0,"component",np.arange(ica.n_components_))
        table["winning_class"]=[CLASSES[i] for i in probabilities.argmax(axis=1)]
        table["winning_probability"]=probabilities.max(axis=1)
        table["auto_exclusion_candidate"]=table.winning_class.isin(CONFIG["ICA_auto_artifact_categories"])&table.winning_probability.ge(CONFIG["ICA_artifact_probability_threshold"])
        table["final_reviewed_exclusion"]=False
        table.to_csv(out/"ICLabel_full_probabilities.csv",index=False)
        np.save(out/"ICLabel_full_probabilities.npy",probabilities)
        component_pages(ica,epochs,probabilities,out)
        log=(out/"infomax_iterations.log").read_text()
        iterations=re.findall(r"step\s+(\d+)\s+-.*?wchange\s+([\d.eE+-]+)",log)
        last_change=float(iterations[-1][1]) if iterations else None
        last_logged_step=int(iterations[-1][0]) if iterations else None
        # MNE's Infomax can return max_iter even after its w_change stopping
        # rule. Report the actual last log entry as well as n_iter_.
        status.update({"status":"COMPLETED_AWAITING_COMPONENT_REVIEW","completed_local":now(),"fit_seconds":elapsed,
            "n_components":ica.n_components_,"n_samples_ICA":ica.n_samples_,"MNE_n_iter_reported":ica.n_iter_,
            "last_logged_step":last_logged_step,"last_logged_weight_change":last_change,
            "stopped_before_max_logged_step":last_logged_step is not None and last_logged_step<CONFIG["ICA_max_iter"],
            "fit_warnings":[str(w.message) for w in caught],"ICLabel_warnings":[str(w.message) for w in icwarnings],
            "auto_exclusion_candidates":table.loc[table.auto_exclusion_candidate,"component"].tolist(),
            "code_sha256":sha(Path(__file__)),"common_code_sha256":sha(Path(__file__).with_name("cohort_common.py"))})
        save_json(out/"ICA_FIT_STATUS.json",status)
        print(f"{subject}: fitted in {elapsed:.1f}s; last logged step={last_logged_step}; candidates={status['auto_exclusion_candidates']}",flush=True)
        del epochs,ica;gc.collect()
    except Exception as error:
        mne.set_log_file(None)
        status.update({"status":"FAILED","error":repr(error),"completed_local":now()});save_json(out/"ICA_FIT_STATUS.json",status);raise


def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["prepare","fit"],required=True);p.add_argument("--subjects",nargs="*",default=SUBJECTS)
    args=p.parse_args()
    if not set(args.subjects)<=set(SUBJECTS):raise ValueError("Unknown cohort source")
    assert_frozen()
    for sub in args.subjects:
        existing=OUT/"02_ica"/sub
        if existing.is_symlink():
            print(f"{sub}: reuse checked pilot ICA derivatives",flush=True);continue
        status_file=existing/("PREPARATION_STATUS.json" if args.mode=="prepare" else "ICA_FIT_STATUS.json")
        if status_file.exists():
            status=json.loads(status_file.read_text())
            if status.get("status", "").startswith("COMPLETED"):
                assert status["code_sha256"]==sha(Path(__file__))
                print(f"{sub}: {args.mode} already completed",flush=True);continue
        if args.mode=="prepare":prepare(sub)
        else:fit(sub)


if __name__=="__main__":main()
