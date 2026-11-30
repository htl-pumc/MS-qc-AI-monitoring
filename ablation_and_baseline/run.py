#!/usr/bin/env python3
"""Reproduce the CUDA ablations and matched CPU baselines; save tables and figures only."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse, contextlib, hashlib, io, itertools, json, random, subprocess, sys, tempfile, time
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch, sklearn, scipy
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO/'scripts'))
from model import TrainConfig, ClassifierMLP, train_vae_mlp, predict_scores, set_seed

INSTRUMENTS = ['fusion2','fusion3','lumos1','qe_hf3','qe_hf4','qe_plus','m3']
METHODS = ['dual_vae_mlp','raw_vae_mlp','clean_vae_mlp','dual_mlp',
           'logistic_regression_default','random_forest_default','raw_missingness_rate',
           'logistic_regression_tuned','random_forest_tuned']
LR_GRID = [dict(C=c,class_weight=w) for c,w in itertools.product([1.,.01,.1,10.],[None,'balanced'])]
RF_GRID = [dict(max_features=f,min_samples_leaf=l,class_weight=w)
           for f,l,w in itertools.product(['sqrt',.1],[1,3],[None,'balanced'])]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def load_data(data_dir, instrument):
    instrument_dir=data_dir/instrument
    compressed=instrument_dir/'missingness_features.csv.gz'
    uncompressed=instrument_dir/'missingness_features.csv'
    if compressed.exists():
        path=compressed
    elif uncompressed.exists():
        path=uncompressed
    else:
        raise FileNotFoundError(
            f'Missing feature matrix for {instrument}: expected {compressed} or {uncompressed}'
        )
    frame=pd.read_csv(path,index_col=0)
    labels=pd.read_csv(data_dir/instrument/'sample_labels.csv').set_index('sample_id').loc[frame.index]
    y=labels.quality_label.map({'good':0,'bad':1}).to_numpy(np.int64)
    x=frame.to_numpy(np.float32)
    raw=frame.columns.str.startswith('raw_missing__'); clean=frame.columns.str.startswith('clean_missing__')
    assert frame.index.is_unique and set(np.unique(y))=={0,1}
    assert np.isfinite(x).all() and set(np.unique(x))<={0,1}
    assert np.all(raw|clean) and not np.any(raw&clean) and raw.sum()==clean.sum()
    assert list(frame.columns[raw].str.removeprefix('raw_missing__'))==list(frame.columns[clean].str.removeprefix('clean_missing__'))
    return x,y,frame.index.to_numpy(dtype=str),raw,clean

def estimator(method, config, seed):
    if method.startswith('logistic'):
        return LogisticRegression(penalty='l2',solver='lbfgs',max_iter=5000,tol=1e-4,
                                  random_state=seed,**config)
    return RandomForestClassifier(n_estimators=500,max_depth=None,n_jobs=1,
                                  random_state=seed,**config)

def choose_config(method, x, y, seed):
    grid=LR_GRID if method.startswith('logistic') else RF_GRID
    if not method.endswith('_tuned'): return grid[0],0.,np.nan
    started=time.perf_counter(); means=[]
    inner=list(StratifiedKFold(3,shuffle=True,random_state=31415).split(x,y))
    for config in grid:
        scores=[]
        for tr,va in inner:
            fitted=estimator(method,config,seed).fit(x[tr],y[tr])
            scores.append(roc_auc_score(y[va],fitted.predict_proba(x[va])[:,1]))
        means.append(float(np.mean(scores)))
    best=0
    for i in range(1,len(means)):
        if means[i]>means[best]+1e-12: best=i
    return grid[best],time.perf_counter()-started,means[best]

def fit_direct(x,y,cfg):
    features=torch.tensor(x,device='cuda')
    targets=torch.tensor(y,dtype=torch.float32,device='cuda').reshape(-1,1)
    loader=DataLoader(TensorDataset(features,targets),batch_size=cfg.batch_size,shuffle=True)
    classifier=ClassifierMLP(x.shape[1]).to('cuda')
    optimizer=optim.Adam(classifier.parameters(),lr=cfg.mlp_learning_rate)
    loss_fn=nn.BCELoss()
    for epoch in range(cfg.mlp_epochs):
        classifier.train(); total=0.
        for bx,by in loader:
            optimizer.zero_grad();loss=loss_fn(classifier(bx),by);loss.backward();optimizer.step()
            total+=float(loss.detach())*len(bx)
    classifier.eval()
    return classifier

@contextlib.contextmanager
def preserve_all_rng():
    """Prevent supplementary train-score inference from changing later-fold fits."""
    python_state=random.getstate();numpy_state=np.random.get_state();cpu_state=torch.get_rng_state()
    cuda_state=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:yield
    finally:
        random.setstate(python_state);np.random.set_state(numpy_state);torch.set_rng_state(cpu_state)
        if cuda_state is not None:torch.cuda.set_rng_state_all(cuda_state)

def highest_train_youden(y,score):
    fpr,tpr,thresholds=roc_curve(y,score,drop_intermediate=False);j=tpr-fpr;best=np.max(j)
    return float(np.max(thresholds[j==best]))

def worker(args, method, instrument):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    config=pd.read_csv(REPO/'config/reported_cv.csv').set_index('instrument').loc[instrument]
    seed=int(config.training_seed)
    cfg=TrainConfig(latent_dim=int(config.latent_dim),vae_epochs=int(config.vae_epochs),
        mlp_epochs=int(config.mlp_epochs),batch_size=int(config.batch_size),
        vae_learning_rate=float(config.vae_learning_rate),mlp_learning_rate=float(config.mlp_learning_rate),seed=seed)
    data_dir=args.data_dir.resolve(); x,y,ids,raw,clean=load_data(data_dir,instrument)
    neural=method in METHODS[:4]
    if neural:
        if not torch.cuda.is_available(): raise RuntimeError('CUDA is required; CPU is not an equivalent training path.')
        if torch.__version__.split('+')[0]!='2.6.0': raise RuntimeError('Use the recorded PyTorch 2.6.0 environment.')
        torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.60,0)
    software=json.dumps({'python':sys.version.split()[0],'numpy':np.__version__,
        'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,
        'torch':torch.__version__,'cuda':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(0) if neural else None},sort_keys=True)
    fingerprint=hashlib.sha256((''.join(sha(p) for p in [Path(__file__),REPO/'scripts/model.py',REPO/'config/reported_cv.csv',data_dir/instrument/'missingness_features.csv.gz',data_dir/instrument/'sample_labels.csv'])+method+instrument+software).encode()).hexdigest()
    target=args.work_dir/f'{instrument}__{method}.npz'
    if target.exists():
        with np.load(target,allow_pickle=False) as z:
            if str(z['fingerprint'])!=fingerprint: raise RuntimeError(f'Stale cache: use an empty work directory ({target})')
        print('Verified cache',instrument,method,flush=True);return
    mask=raw if method in ['raw_vae_mlp','raw_missingness_rate'] else (clean if method=='clean_vae_mlp' else np.ones(x.shape[1],bool))
    x=np.ascontiguousarray(x[:,mask]); splits=list(StratifiedKFold(int(config.folds),shuffle=True,random_state=int(config.split_seed)).split(x,y))
    if neural: set_seed(seed)  # Once per instrument/method, then continuous through all five folds.
    oof=np.full(len(y),np.nan);fold_id=np.zeros(len(y),int);records=[]
    train_score_by_fold=np.full((len(splits),len(y)),np.nan,dtype=np.float64)
    threshold_train_youden=np.full(len(splits),np.nan,dtype=np.float64)
    pred_train_youden=np.full(len(y),-1,dtype=np.int64)
    for fold,(tr,te) in enumerate(splits,1):
        vae=classifier=fitted=None;returned_train_score=None;search_seconds=0.;selected=None;inner_auc=np.nan
        if neural: torch.cuda.synchronize()
        started=time.perf_counter()
        if method.endswith('vae_mlp'):
            with contextlib.redirect_stdout(io.StringIO()):
                vae,classifier,returned_train_score=train_vae_mlp(x[tr],y[tr],torch.device('cuda'),cfg,reset_seed=False)
            params=sum(p.numel() for p in vae.parameters())+sum(p.numel() for p in classifier.parameters())
            classifier_dim=8;classifier_params=2689
        elif method=='dual_mlp':
            classifier=fit_direct(x[tr],y[tr],cfg);params=sum(p.numel() for p in classifier.parameters())
            classifier_dim=x.shape[1];classifier_params=params
        elif method=='raw_missingness_rate':params=0;classifier_dim=np.nan;classifier_params=0
        else:
            selected,search_seconds,inner_auc=choose_config(method,x[tr],y[tr],seed)
            started=time.perf_counter();fitted=estimator(method,selected,seed).fit(x[tr],y[tr])
            params=x.shape[1]+1 if method.startswith('logistic') else np.nan
            classifier_dim=x.shape[1];classifier_params=params
        if neural:torch.cuda.synchronize()
        fit_seconds=time.perf_counter()-started
        started=time.perf_counter()
        if vae is not None:
            # Keep the original complete VAE forward call: it also advances CUDA RNG.
            score=predict_scores(vae,classifier,x[te],torch.device('cuda')).astype(float)
        elif method=='dual_mlp':
            with torch.no_grad(): score=classifier(torch.tensor(x[te],device='cuda')).cpu().numpy().ravel().astype(float)
        elif method=='raw_missingness_rate':score=x[te].mean(axis=1,dtype=np.float64)
        else:score=fitted.predict_proba(x[te])[:,1]
        if neural:torch.cuda.synchronize()
        inference_seconds=time.perf_counter()-started
        assert np.isfinite(score).all();oof[te]=score;fold_id[te]=fold
        # This is deliberately after the unchanged outer-test scoring call. The VAE
        # trainer already returned its train probabilities; other methods need only
        # deterministic inference, protected by a complete RNG snapshot.
        if returned_train_score is not None:
            train_score=np.asarray(returned_train_score,dtype=np.float64)
        else:
            with preserve_all_rng():
                if method=='dual_mlp':
                    with torch.no_grad():train_score=classifier(torch.tensor(x[tr],device='cuda')).cpu().numpy().ravel().astype(np.float64)
                elif method=='raw_missingness_rate':train_score=x[tr].mean(axis=1,dtype=np.float64)
                else:train_score=fitted.predict_proba(x[tr])[:,1].astype(np.float64)
        assert len(train_score)==len(tr) and np.isfinite(train_score).all()
        threshold=highest_train_youden(y[tr],train_score)
        train_score_by_fold[fold-1,tr]=train_score;threshold_train_youden[fold-1]=threshold
        pred_train_youden[te]=(score>=threshold).astype(np.int64)
        records.append(dict(method=method,instrument=instrument,quantification=str(config.quantification),fold=fold,
            n_samples=len(te),n_good=int(sum(y[te]==0)),n_bad=int(sum(y[te]==1)),auc=roc_auc_score(y[te],score),
            pr_auc=average_precision_score(y[te],score),input_dim=x.shape[1],classifier_input_dim=classifier_dim,
            classifier_parameters=classifier_params,parameters_total=params,fit_device='cuda' if neural else 'cpu',
            outer_fit_seconds=fit_seconds,inner_search_seconds=search_seconds,inference_seconds=inference_seconds,
            forest_tree_count=500 if method.startswith('random_forest') else np.nan,
            forest_node_count=sum(t.tree_.node_count for t in fitted.estimators_) if method.startswith('random_forest') else np.nan,
            selected_config=json.dumps(selected,sort_keys=True),selected_inner_auc=inner_auc,software=software))
        del vae,classifier,fitted
        if neural:torch.cuda.empty_cache()
    assert np.isfinite(oof).all() and not np.isnan(threshold_train_youden).any() and not np.isneginf(threshold_train_youden).any()
    assert set(np.unique(pred_train_youden))<={0,1}
    for fold,(tr,te) in enumerate(splits):
        assert np.isfinite(train_score_by_fold[fold,tr]).all() and np.isnan(train_score_by_fold[fold,te]).all()
    partial=target.with_suffix('.partial.npz')
    np.savez_compressed(partial,fingerprint=fingerprint,y=y,sample_id=ids,fold=fold_id,score=oof,
        train_score_by_fold=train_score_by_fold,threshold_train_youden=threshold_train_youden,
        pred_train_youden=pred_train_youden,
        classification_status='DIAGNOSTIC_TRAIN_YOUDEN_REFERENCE',records=json.dumps(records))
    os.replace(partial,target)
    print('Completed',instrument,method,flush=True)

def export(work, out):
    folds=[];summary=[]
    for instrument in INSTRUMENTS:
        for method in METHODS:
            with np.load(work/f'{instrument}__{method}.npz',allow_pickle=False) as z:
                f=pd.DataFrame(json.loads(str(z['records'])));y=z['y'];score=z['score']
                folds.append(f)
                row=dict(aggregation_scope='instrument',instrument=instrument,quantification='DIA' if instrument=='m3' else 'DDA',method=method,n_samples=len(y),n_good=int(sum(y==0)),n_bad=int(sum(y==1)),n_folds=5,
                    auc_fold_mean=f.auc.mean(),auc_fold_sd_ddof1=f.auc.std(ddof=1),pr_auc_fold_mean=f.pr_auc.mean(),pr_auc_fold_sd_ddof1=f.pr_auc.std(ddof=1),auc_pooled_oof=roc_auc_score(y,score),pr_auc_pooled_oof=average_precision_score(y,score),pr_auc_definition='average_precision_score')
                for c in ['input_dim','classifier_input_dim','classifier_parameters','parameters_total','fit_device','forest_tree_count']:row[c]=f[c].iloc[0]
                row['forest_node_count_fold_mean']=f.forest_node_count.mean()
                for c in ['outer_fit_seconds','inner_search_seconds','inference_seconds']:row[c+'_five_fold_sum']=f[c].sum()
                summary.append(row)
    summary=pd.DataFrame(summary);macro=[]
    for method,g in summary[summary.quantification=='DDA'].groupby('method',sort=False):
        row=dict(aggregation_scope='six_DDA_instruments_equal_weight',instrument='DDA_equal_weight',quantification='DDA',method=method,n_samples=int(g.n_samples.sum()),n_good=int(g.n_good.sum()),n_bad=int(g.n_bad.sum()),n_folds=30,pr_auc_definition='average_precision_score')
        for c in ['auc_fold_mean','pr_auc_fold_mean','auc_pooled_oof','pr_auc_pooled_oof']:row[c]=g[c].mean()
        macro.append(row)
    out.mkdir(parents=True,exist_ok=True)
    pd.concat(folds,ignore_index=True).to_csv(out/'Supplementary_Table_S11_folds.csv',index=False)
    pd.concat([summary,pd.DataFrame(macro)],ignore_index=True).to_csv(out/'Supplementary_Table_S11.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=REPO/'data/processed')
    p.add_argument('--output-dir',type=Path,default=REPO/'results/figures/revision')
    p.add_argument('--work-dir',type=Path,help='Optional cache outside the repository; otherwise temporary and automatically removed.')
    p.add_argument('--methods',nargs='+',choices=METHODS,help='Run only this cache subset; requires --work-dir and skips export/plot until all methods exist.')
    p.add_argument('--worker',nargs=2,metavar=('METHOD','INSTRUMENT'),help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:
        if a.worker[0] not in METHODS or a.worker[1] not in INSTRUMENTS:raise ValueError('Unknown task')
        if a.work_dir is None:raise ValueError('Worker needs an external cache directory.')
        a.work_dir=a.work_dir.resolve()
        if a.work_dir==REPO or REPO in a.work_dir.parents:raise ValueError('Keep the cache outside the repository.')
        a.work_dir.mkdir(parents=True,exist_ok=True);worker(a,*a.worker);return
    partial_methods=a.methods is not None and set(a.methods)!=set(METHODS)
    if partial_methods and a.work_dir is None:raise ValueError('--methods subset requires a persistent --work-dir outside the repository.')
    temporary=tempfile.TemporaryDirectory(prefix='msqc-ablation-') if a.work_dir is None else None
    try:
        a.work_dir=Path(temporary.name) if temporary else a.work_dir.resolve()
        if a.work_dir==REPO or REPO in a.work_dir.parents:raise ValueError('Keep the optional cache outside the repository.')
        a.work_dir.mkdir(parents=True,exist_ok=True)
        selected_methods=METHODS if a.methods is None else list(dict.fromkeys(a.methods))
        for instrument in INSTRUMENTS:
            for method in selected_methods:
                subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--data-dir',str(a.data_dir.resolve()),'--work-dir',str(a.work_dir),'--worker',method,instrument],check=True)
        if partial_methods:
            print('Completed requested cache subset; skipping export and plot until all methods are present.',flush=True)
            return
        export(a.work_dir,a.output_dir)
        subprocess.run([sys.executable,'-B',str(HERE/'plot.py'),'--results-dir',str(a.output_dir)],check=True)
    finally:
        if temporary:temporary.cleanup()

if __name__=='__main__':main()
