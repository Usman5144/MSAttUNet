#!/usr/bin/env python3
"""Paired, deterministic BUSI corruption inference with frozen R3 checkpoints."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from scipy.ndimage import convolve
from src.data.dataset import load_image
from src.data.manifest import load_manifest
from src.models.adaptive_msattunet import AdaptiveScaleFusion
from src.utils.config import load_config

CONDITIONS=('gaussian_noise','gaussian_blur','low_contrast')

def corrupt(img,condition,sample_id):
    if condition=='gaussian_noise':
        seed=int.from_bytes(hashlib.sha256(('R3-BUSI-noise-2026:'+sample_id).encode()).digest()[:8],'big')
        # Identical spatial noise across channels, models, and training seeds.
        noise=np.random.default_rng(seed).normal(0,20/255,(*img.shape[:2],1))
        result=img+noise
    elif condition=='gaussian_blur':
        x=np.arange(-2,3,dtype=float); k=np.exp(-x*x/2); k/=k.sum()
        result=convolve(img,(k[:,None]*k[None,:])[:,:,None],mode='reflect')
    elif condition=='low_contrast':result=0.5+0.7*(img-0.5)
    else:raise ValueError(condition)
    return np.clip(result,0,1).astype(np.float32)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();root=a.root.resolve()
    config=root/'code/configs/revision_busi.yaml';cfg=load_config(config);records=load_manifest(root/cfg['data']['manifest'],root)['test'];size=tuple(cfg['data']['image_size']);channels=int(cfg['data']['channels'])
    checkpoint=root/'results/busi'/a.model/f'seed_{a.seed}'/'best.keras'
    base=root/'robustness'/a.model/f'seed_{a.seed}';base.mkdir(parents=True,exist_ok=True)
    ids=[Path(r['image']).name for r in records];assert len(ids)==78 and len(set(ids))==len(ids)
    model=tf.keras.models.load_model(checkpoint,compile=False)
    for condition in CONDITIONS:
        out=base/condition;out.mkdir(parents=True,exist_ok=True);done=out/'DONE';pred=out/'predictions.npz'
        if done.exists() and pred.exists() and (out/'per_image_metrics.csv').exists():continue
        probs=[]
        for r,sid in zip(records,ids):
            image=load_image(tf.constant(r['image']),size,channels).numpy();assert np.isfinite(image).all() and image.min()>=-1e-6 and image.max()<=1.000001
            x=corrupt(image,condition,sid);prob=model(x[None,...],training=False).numpy()[0,...,0];probs.append(prob.astype(np.float32))
        np.savez_compressed(pred,probabilities=np.stack(probs),image_paths=np.asarray([r['image'] for r in records],dtype=str),mask_paths=np.asarray([r['mask'] for r in records],dtype=str),sample_ids=np.asarray(ids,dtype=str),dataset=np.asarray('busi'),image_size=np.asarray(size))
        subprocess.run([sys.executable,'-m','src.score_predictions','--config',str(config),'--predictions',str(pred),'--project_root',str(root),'--out_dir',str(out)],cwd=root/'code',check=True)
        done.touch()
    print('ROBUSTNESS COMPLETE:',a.model,a.seed,flush=True)
if __name__=='__main__':main()
