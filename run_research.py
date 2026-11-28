"""Reproducible CPU/GPU PyTorch experiments on NASA C-MAPSS FD001.

Quick test: python run_research.py --profile smoke --epochs 4 --seeds 42
Full experiment: python run_research.py --profile full --epochs 150 --seeds 17 42 73

Learning curves & gradient norms saved for *every* run. Holdout test labels
are only accessed once after configuration selection using validation data.
"""
from __future__ import annotations
import argparse, copy, io, json, random, time, zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ['engine_id','cycle']+[f'operating_{i}' for i in range(1,4)]+[f'sensor_{i}' for i in range(1,22)]

@dataclass(frozen=True)
class Config:
    name: str
    hidden: tuple[int, ...] = (64,32)
    activation: str = 'relu'
    optimizer: str = 'adam'
    lr: float = .001
    weight_decay: float = .0001
    dropout: float = 0.
    batch_size: int = 128
    cap: int | None = None
    scheduler: bool = False

BASE = Config('baseline')

def configurations(profile):
    if profile == 'smoke':
        return [BASE, replace(BASE,name='smoke_small',hidden=(32,16))], [None,125]
    configs = [BASE,
        replace(BASE,name='width_32_16',hidden=(32,16)),
        replace(BASE,name='depth_64_32_16',hidden=(64,32,16)),
        replace(BASE,name='tanh',activation='tanh'),
        replace(BASE,name='adamw',optimizer='adamw'),
        replace(BASE,name='sgd_momentum',optimizer='sgd',lr=.01),
        replace(BASE,name='lr_0003',lr=.0003),
        replace(BASE,name='lr_003',lr=.003),
        replace(BASE,name='dropout_02',dropout=.2),
        replace(BASE,name='wd_001',weight_decay=.01),
        replace(BASE,name='batch_32',batch_size=32),
        replace(BASE,name='batch_256',batch_size=256),
        replace(BASE,name='schedule',scheduler=True)]
    return configs,[None,100,125,150,200]

def read_data(path):
    with zipfile.ZipFile(path) as z:
        def read(name):return pd.read_csv(io.BytesIO(z.read(name)),sep=r'\s+',header=None)
        train=read('train_FD001.txt');test=read('test_FD001.txt');rul=read('RUL_FD001.txt').iloc[:,0].to_numpy()
    train.columns=FEATURES;test.columns=FEATURES
    train['RUL']=train.groupby('engine_id').cycle.transform('max')-train.cycle
    last=test.loc[test.groupby('engine_id').cycle.idxmax()].sort_values('engine_id').copy()
    assert len(last)==len(rul)==100
    last['RUL']=rul
    return train,last

def split_data(train, seed):
    # 20 full engines unseen during fitting and all scaler/feature selection.
    pool,valid=train_test_split(train.engine_id.unique(),test_size=.2,random_state=seed)
    counts=train.groupby('engine_id').size().to_dict()
    selected=[];n=0
    for i in np.random.default_rng(seed).permutation(pool):
        if n+counts[i]<=8000:
            selected.append(int(i));n+=counts[i]
    fit=train[train.engine_id.isin(selected)].copy()
    val=train[train.engine_id.isin(valid)].copy()
    assert len(fit)<=8000 and len(fit)>0
    assert set(fit.engine_id).isdisjoint(set(val.engine_id))
    return fit,val,sorted(selected),sorted(map(int,valid))

def prepare(fit,val,last):
    fs=[c for c in FEATURES if c!='engine_id' and (fit[c].std()>1e-8)]
    imputer=SimpleImputer(strategy='median');scaler=StandardScaler()
    a=scaler.fit_transform(imputer.fit_transform(fit[fs])).astype('float32')
    b=scaler.transform(imputer.transform(val[fs])).astype('float32')
    c=scaler.transform(imputer.transform(last[fs])).astype('float32')
    # Normalize target to stabilize optimization, notably for Tanh / SGD.
    mean=float(fit.RUL.mean());std=float(fit.RUL.std())
    return a,b,c,fs,mean,std

class Network(torch.nn.Module):
    def __init__(self,d,cfg):
        super().__init__();layers=[]
        for h in cfg.hidden:
            layers += [torch.nn.Linear(d,h), {'relu':torch.nn.ReLU,'tanh':torch.nn.Tanh}[cfg.activation]()]
            if cfg.dropout:layers += [torch.nn.Dropout(cfg.dropout)]
            d=h
        layers.append(torch.nn.Linear(d,1));self.net=torch.nn.Sequential(*layers)
    def forward(self,x):return self.net(x).flatten()

def evaluate(net, x, mean, std, device):
    net.eval()
    with torch.no_grad():
        out=net(torch.as_tensor(x,dtype=torch.float32,device=device)).cpu().numpy()
    return out*std+mean

def scores(y,p):
    y=np.asarray(y);p=np.asarray(p)
    mask=y>0
    denom=np.abs(y)+np.abs(p)
    return {'MAE':float(np.mean(abs(y-p))),
            'RMSE':float(np.sqrt(np.mean((y-p)**2))),
            'MAPE_nonzero_pct':float(100*np.mean(np.abs((y[mask]-p[mask])/y[mask]))) if mask.any() else None,
            'MAPE_n':int(mask.sum()),'RUL_zero_n':int((~mask).sum()),
            'sMAPE_pct':float(100*np.mean(np.divide(2*np.abs(y-p),denom,out=np.zeros_like(denom,dtype=float),where=denom>0))),
            'MAE_RUL_0_30':float(np.mean(abs(y[y<=30]-p[y<=30]))) if (y<=30).any() else None,
            'MAE_RUL_31_80':float(np.mean(abs(y[(y>30)&(y<=80)]-p[(y>30)&(y<=80)]))) if ((y>30)&(y<=80)).any() else None,
            'MAE_RUL_gt_80':float(np.mean(abs(y[y>80]-p[y>80]))) if (y>80).any() else None}

def train_one(cfg,seed,a,b,y,yv,mean,std,epochs,patience,device,record):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device=='cuda':torch.cuda.manual_seed_all(seed)
    net=Network(a.shape[1],cfg).to(device)
    optimizers={'adam':lambda:torch.optim.Adam(net.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay),
                'adamw':lambda:torch.optim.AdamW(net.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay),
                'sgd':lambda:torch.optim.SGD(net.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay,momentum=.9)}
    opt=optimizers[cfg.optimizer]()
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=8) if cfg.scheduler else None
    target=np.minimum(y,cfg.cap) if cfg.cap is not None else y
    xt=torch.from_numpy(a).to(device)
    yt=torch.from_numpy(((target-mean)/std).astype(np.float32)).to(device)
    best=float('inf'); best_epoch=0; best_state=None; no_improve=0
    rows=[];gen=torch.Generator().manual_seed(seed)
    for epoch in range(1,epochs+1):
        net.train(); permutation=torch.randperm(len(a),generator=gen)
        train_sse=0.;n=0;grads=[]
        for ids in permutation.split(cfg.batch_size):
            xb=xt[ids.to(device)];yb=yt[ids.to(device)]
            opt.zero_grad(set_to_none=True)
            pred=net(xb);loss=torch.nn.functional.mse_loss(pred,yb)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=20)
            grads.append(float(norm.item()))
            opt.step();train_sse+=float(loss.item())*len(ids);n+=len(ids)
        pv=evaluate(net,b,mean,std,device)
        score=scores(yv,pv)
        if sch:sch.step(score['MAE'])
        row={'seed':seed,'config':cfg.name,'epoch':epoch,'train_MSE_standardized':train_sse/n,
             'val_MAE':score['MAE'],'val_RMSE':score['RMSE'],'gradient_norm_preclip':float(np.mean(grads)),
             'lr':float(opt.param_groups[0]['lr'])}
        rows.append(row)
        if score['MAE']<best-1e-5:
            best=score['MAE'];best_epoch=epoch;best_state=copy.deepcopy(net.state_dict());no_improve=0
        else:no_improve+=1
        if no_improve>=patience:break
    net.load_state_dict(best_state)
    if record:
        record.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'state_dict':best_state,'config':asdict(cfg),'feature_count':a.shape[1],
                    'target_mean':mean,'target_std':std,'epoch':best_epoch},record)
    return net,rows,best_epoch

def make_plots(rows,grid,out):
    d=pd.DataFrame(rows);v=pd.DataFrame(grid)
    best=v.groupby('config').val_MAE.mean().sort_values()
    plt.figure(figsize=(max(9,len(best)*.7),5))
    plt.bar(best.index,best.values);plt.xticks(rotation=50,ha='right')
    plt.ylabel('Average held-out validation MAE (cycles)');plt.title('PyTorch: validation comparison across seeds')
    plt.grid(alpha=.2,axis='y');plt.tight_layout();plt.savefig(out/'comparison.png',dpi=150);plt.close()
    fig,axes=plt.subplots(1,3,figsize=(16,4.5))
    focus=d[d.seed==sorted(d.seed.unique())[0]]
    for name,chunk in focus.groupby('config'):
        if name.startswith('cap_'):continue
        for ax,col in zip(axes,['train_MSE_standardized','val_MAE','gradient_norm_preclip']):
            ax.plot(chunk.epoch,chunk[col],label=name,linewidth=1.25)
    for ax,t in zip(axes,['Training loss (standardized MSE)','Validation MAE (cycles)','Gradient norm before clipping']):
        ax.set(title=t,xlabel='Epoch');ax.grid(alpha=.2)
    axes[1].legend(fontsize=6,loc='upper right');fig.tight_layout()
    fig.savefig(out/'training_dynamics.png',dpi=150);plt.close(fig)
    caps=v[v.config.str.startswith('cap_')].copy()
    if not caps.empty:
        x=caps.groupby('config')[['val_MAE','val_MAE_RUL_0_30']].mean()
        fig,ax=plt.subplots(figsize=(9,5));inds=np.arange(len(x));w=.35
        ax.bar(inds-w/2,x.val_MAE,w,label='All RUL')
        ax.bar(inds+w/2,x.val_MAE_RUL_0_30,w,label='RUL ≤ 30')
        ax.set_xticks(inds,x.index);ax.set(ylabel='Validation MAE (cycles)',title='Effect of training-label RUL clipping')
        ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'rul_caps.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/CMAPSSData.zip')
    p.add_argument('--out',default='outputs/pytorch_full')
    p.add_argument('--profile',choices=['smoke','full'],default='smoke')
    p.add_argument('--epochs',type=int,default=0,help='0 means 5 (smoke) or 150 (full)')
    p.add_argument('--patience',type=int,default=25)
    p.add_argument('--seeds',nargs='+',type=int,default=None)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a=p.parse_args();torch.set_num_threads(min(4,torch.get_num_threads()))
    device='cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA device requested but unavailable')
    seeds=a.seeds if a.seeds else ([42] if a.profile=='smoke' else [17,42,73])
    epochs=a.epochs or (5 if a.profile=='smoke' else 150)
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    train,last=read_data(a.data)
    configs,caps=configurations(a.profile)
    # Config comparisons one factor at a time; separate cap experiments on fixed BASE.
    tasks=configs+[replace(BASE,name=f'cap_{cap}' if cap is not None else 'cap_none',cap=cap) for cap in caps]
    histories=[];grid=[];splits=[];final_candidates={}
    start=time.perf_counter()
    for seed in seeds:
        fit,val,ids,valid=split_data(train,seed)
        A,B,C,fs,mean,std=prepare(fit,val,last)
        y=fit.RUL.to_numpy(np.float32);yv=val.RUL.to_numpy(np.float32)
        splits.append({'seed':seed,'train_engines':ids,'validation_engines':valid,'train_cycles':len(fit),'validation_cycles':len(val),'features':fs})
        for cfg in tasks:
            print(f'[{seed}] {cfg.name}, {len(fit)} cycles, max epochs {epochs}',flush=True)
            checkpoint=(out/'checkpoints'/f'{cfg.name}_seed{seed}.pt')
            net,history,best_epoch=train_one(cfg,seed,A,B,y,yv,mean,std,epochs,a.patience,device,checkpoint)
            pv=evaluate(net,B,mean,std,device)
            met=scores(yv,pv)
            grid.append({'seed':seed,'config':cfg.name,'best_epoch':best_epoch,'epochs_completed':len(history),
                         'train_cycles':len(fit),'val_cycles':len(val),**{'val_'+k:v for k,v in met.items()}})
            histories+=history
            if seed==42 or seed==seeds[0]:
                # No test metric is evaluated during tuning.
                final_candidates[(seed,cfg.name)]=(cfg,checkpoint,fs,mean,std,A,B,C)
    grid_df=pd.DataFrame(grid);grid_df.to_csv(out/'validation_grid.csv',index=False)
    pd.DataFrame(histories).to_csv(out/'epoch_history.csv',index=False)
    summary=grid_df.groupby('config').agg(mean_val_MAE=('val_MAE','mean'),sd_val_MAE=('val_MAE','std'),
            mean_low_RUL_MAE=('val_MAE_RUL_0_30','mean'),mean_best_epoch=('best_epoch','mean')).sort_values('mean_val_MAE')
    summary.to_csv(out/'validation_summary.csv')
    # Choose by mean validation MAE across seeds. Holdout test is checked exactly once.
    selected_name=str(summary.index[0]); final_seed=42 if 42 in seeds else seeds[0]
    cfg,checkpoint,fs,mean,std,A,B,C=final_candidates[(final_seed,selected_name)]
    checkpoint_obj=torch.load(checkpoint,map_location='cpu',weights_only=False)
    net=Network(A.shape[1],cfg).to(device);net.load_state_dict(checkpoint_obj['state_dict'])
    pred=evaluate(net,C,mean,std,device);truth=last.RUL.to_numpy(np.float32)
    met=scores(truth,pred)
    pd.DataFrame({'engine_id':last.engine_id.to_numpy(),'true_RUL':truth,'prediction':pred}).to_csv(out/'final_test_predictions.csv',index=False)
    metadata={'selected_configuration':selected_name,'selected_seed':final_seed,'test_metrics':met,
       'select_by':'lowest mean validation MAE across seeds (epochs selected using each validation set)',
       'test_evaluated_after_selection':True,'profile':a.profile,'epochs':epochs,'seeds':seeds,
       'train_data_rows':int(len(train)),'test_engines':int(len(last)),
       'splits':splits,'configs':[asdict(c) for c in tasks],
       'torch_version':torch.__version__,'device':device,'elapsed_seconds':round(time.perf_counter()-start,2),
       'limitations':'Validation used for best epoch and model choice; test not a nested assessment. Entire run must be reported, including rejected configurations.'}
    (out/'protocol_and_test.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    make_plots(histories,grid,out)
    print('\nSELECTED',selected_name,'seed',final_seed,'TEST',met,'\nFiles in',out.resolve(),flush=True)
if __name__=='__main__':main()
