#!/usr/bin/env python3
"""Revised descriptive tables, paired case/image tests and crossed bootstrap."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
NAMES={'busi':'busi_stratified_seed42.json','ddti':'ddti_grouped_seed42.json','tn3k':'tn3k_fold0_official_test.json'}
MAIN=['unet','resunet','attunet','unetpp','transunet','swinunet','lgffm','adaptive_msattunet']
MODELS=MAIN+['ms_attunet'];REF='adaptive_msattunet';SEEDS=[42,43,44];METRICS=['dice','iou','hd95','asd']

def holm(p):
    p=np.asarray(p,float);o=np.argsort(p);a=np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)));r=np.empty_like(p);r[o]=a;return r

def paired_p(x,y):
    d=np.asarray(x)-np.asarray(y)
    if np.all(d==0):return 1.0
    return float(wilcoxon(d,zero_method='wilcox',alternative='two-sided').pvalue)

def aligned(path,records):
    d=pd.read_csv(path);expected=[Path(r['image']).name for r in records]
    actual=[Path(str(v)).name for v in d['image']]
    if len(set(expected))!=len(expected) or expected!=actual:raise ValueError(f'Test identities/order mismatch: {path}')
    for k in ['gt_pixels','pred_pixels']+METRICS:
        if k not in d:raise ValueError(f'Missing {k}: {path}')
    return d

def bootstrap(x,n,rng):
    # x: model x training-seed x matched independent test unit.
    # Resample seed indices and test-unit indices once per replicate, shared by all models.
    M,S,U=x.shape;out=[]
    for start in range(0,n,128):
        b=min(128,n-start);sw=rng.multinomial(S,np.full(S,1/S),size=b)/S;uw=rng.multinomial(U,np.full(U,1/U),size=b)/U
        out.append(np.einsum('bu,bmu->bm',uw,np.einsum('bs,msu->bmu',sw,x)))
    return np.concatenate(out)

def stat_rows(root,dataset,records,frames,subset,n,rng):
    gt=frames[(MODELS[0],SEEDS[0])].gt_pixels.to_numpy();N=len(gt)
    for f in frames.values():
        if not np.array_equal(f.gt_pixels.to_numpy(),gt):raise ValueError('Ground truth count mismatch')
    population=np.ones(N,bool) if subset=='all_cases' else gt>0
    summaries=[];comparisons=[];ablation=[]
    for metric in METRICS:
        include=population & ((gt>0) if metric in ('hd95','asd') else True)
        ids=np.flatnonzero(include)
        if not len(ids):raise ValueError('Empty test subset')
        x=np.array([[frames[(m,s)][metric].to_numpy(float)[ids] for s in SEEDS] for m in MODELS]);assert np.isfinite(x).all(),(dataset,subset,metric)
        if dataset=='ddti':
            groups=np.array([str(records[i]['case_id']) for i in ids]);unique=np.unique(groups)
            u=np.stack([x[:,:,groups==g].mean(axis=2) for g in unique],axis=2)
            unit='case'
        else:u=x;unit='image'
        boot=bootstrap(u,n,rng);mean=u.mean(axis=2).mean(axis=1);sd=u.mean(axis=2).std(axis=1,ddof=1);image_mean=x.mean(axis=2).mean(axis=1);image_sd=x.mean(axis=2).std(axis=1,ddof=1)
        for j,m in enumerate(MODELS):
            lo,hi=np.quantile(boot[:,j],[.025,.975]);summaries.append(dict(dataset=dataset,subset=subset,metric=metric,model=m,unit=unit,n_images=len(ids),n_units=u.shape[2],mean=mean[j],sd_across_seeds=sd[j],ci95_low=lo,ci95_high=hi,image_weighted_mean=image_mean[j],image_weighted_sd=image_sd[j]))
        ref=MODELS.index(REF);bs=[MODELS.index(m) for m in MAIN if m!=REF];raw=[paired_p(u[ref].mean(0),u[j].mean(0)) for j in bs];adj=holm(raw)
        for j,p,q in zip(bs,raw,adj):
            d=boot[:,ref]-boot[:,j];lo,hi=np.quantile(d,[.025,.975]);comparisons.append(dict(dataset=dataset,subset=subset,metric=metric,reference=REF,baseline=MODELS[j],unit=unit,n_units=u.shape[2],difference=mean[ref]-mean[j],difference_ci95_low=lo,difference_ci95_high=hi,p_raw=p,p_holm=q))
        j=MODELS.index('ms_attunet');d=boot[:,ref]-boot[:,j];lo,hi=np.quantile(d,[.025,.975]);ablation.append(dict(dataset=dataset,subset=subset,metric=metric,reference=REF,baseline='ms_attunet',unit=unit,n_units=u.shape[2],difference=mean[ref]-mean[j],difference_ci95_low=lo,difference_ci95_high=hi,p_raw=paired_p(u[ref].mean(0),u[j].mean(0))))
    # Separate fixed-versus-adaptive family, Holm over the four metrics.
    for row,q in zip(ablation,holm([r['p_raw'] for r in ablation])):row['p_holm_four_metrics']=q
    return summaries,comparisons,ablation

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--bootstrap',type=int,default=10000);p.add_argument('--bootstrap_seed',type=int,default=2026);a=p.parse_args();root=a.root.resolve();rng=np.random.default_rng(a.bootstrap_seed)
    out=root/'r3_final_statistics';out.mkdir(exist_ok=True);summaries=[];comparisons=[];ablation=[];normal=[];robust=[]
    for ds,name in NAMES.items():
        records=json.loads((root/'splits_portable'/name).read_text())['test'];frames={}
        for m in MODELS:
            for s in SEEDS:
                run=root/'scores'/ds/m/f'seed_{s}';status=root/'final_status'/ds/m/f'seed_{s}'/'RUN_DONE'
                if not status.is_file():raise FileNotFoundError(f'Incomplete run: {status}')
                frames[(m,s)]=aligned(run/'per_image_metrics.csv',records)
        for subset in (['all_cases','lesion_positive'] if ds=='busi' else ['all_cases']):
            z=stat_rows(root,ds,records,frames,subset,a.bootstrap,rng);summaries+=z[0];comparisons+=z[1];ablation+=z[2]
        if ds=='busi':
            for m in MODELS:
                for s in SEEDS:
                    f=frames[(m,s)];neg=f[f.gt_pixels==0];assert len(neg)==13
                    normal.append(dict(model=m,seed=s,n_normal=len(neg),n_nonempty=int((neg.pred_pixels>0).sum()),nonempty_pct=float((neg.pred_pixels>0).mean()*100),false_positive_area_pct=float((neg.pred_pixels/(256*256)).mean()*100)))
            for m in ['resunet','attunet','ms_attunet',REF]:
                for s in SEEDS:
                    for condition in ['clean','gaussian_noise','gaussian_blur','low_contrast']:
                        if condition=='clean':f=frames[(m,s)]
                        else:
                            run=root/'robustness'/m/f'seed_{s}'/condition
                            if not (run/'DONE').exists():raise FileNotFoundError(run/'DONE')
                            f=aligned(run/'per_image_metrics.csv',records)
                        assert np.array_equal(f.gt_pixels.to_numpy(),frames[(m,s)].gt_pixels.to_numpy())
                        for subset in ['all_cases','lesion_positive']:
                            g=f if subset=='all_cases' else f[f.gt_pixels>0]
                            for metric in METRICS:robust.append(dict(model=m,seed=s,condition=condition,subset=subset,metric=metric,value=float(g[metric].mean())))
        print('Analysis complete:',ds,flush=True)
    pd.DataFrame(summaries).to_csv(out/'descriptive_and_bootstrap.csv',index=False);pd.DataFrame(comparisons).to_csv(out/'paired_tests_holm.csv',index=False);pd.DataFrame(ablation).to_csv(out/'fixed_vs_adaptive.csv',index=False)
    n=pd.DataFrame(normal);n.to_csv(out/'normal_per_seed.csv',index=False);n.groupby('model')[['nonempty_pct','false_positive_area_pct']].agg(['mean','std']).to_csv(out/'normal_summary.csv')
    r=pd.DataFrame(robust);r.to_csv(out/'robustness_per_seed.csv',index=False);r.groupby(['model','condition','subset','metric'])['value'].agg(['mean','std']).to_csv(out/'robustness_summary.csv')
    (out/'analysis_protocol.json').write_text(json.dumps({'seeds':SEEDS,'bootstrap_replicates':a.bootstrap,'bootstrap_seed':a.bootstrap_seed,'bootstrap':'crossed resampling of shared seed and matched test-unit indices; DDTI case-level within-case image averages','paired_tests':'two-sided Wilcoxon on per-unit seed means; Holm across seven baselines within dataset/subset/metric; separate four-metric family for fixed/adaptive contrast','descriptive':'DDTI case-weighted primary; image-weighted descriptive means included separately','limitations':'three training seeds; bootstrap uncertainty conditional on observed runs; BUSI and TN3K patient identities unavailable in original manifests'},indent=2))
    print('FINAL STATISTICS:',out,flush=True)
if __name__=='__main__':main()
