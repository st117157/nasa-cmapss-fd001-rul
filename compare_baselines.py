"""Fair ablation: Ridge vs PyTorch MLP, cycle/sensors/sensors+cycle on NASA FD001.

Official test: ONLY the final available record of each of 100 engines, with
RUL_FD001 providing its actual remaining lifetime. No test tuning.
"""
from __future__ import annotations
import argparse, io, json, random, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from run_research import read_data, split_data, scores

GROUPS = {
    'cycle': ['cycle'],
    'sensors': [f'operating_{i}' for i in range(1,4)]+[f'sensor_{i}' for i in range(1,22)],
    'sensors_cycle': ['cycle']+[f'operating_{i}' for i in range(1,4)]+[f'sensor_{i}' for i in range(1,22)],
}
RIDGE_ALPHAS=(0.1, 1.0, 10.0, 100.0)


def transform(fit,val,test,cols):
    valid=[c for c in cols if fit[c].std()>1e-8]
    imp=SimpleImputer(strategy='median');sc=StandardScaler()
    A=sc.fit_transform(imp.fit_transform(fit[valid])).astype('float32')
    B=sc.transform(imp.transform(val[valid])).astype('float32')
    C=sc.transform(imp.transform(test[valid])).astype('float32')
    return A,B,C,valid


def train_mlp(A,B,C,yt,yv,seed,epochs,patience,device,history=True):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    net=torch.nn.Sequential(torch.nn.Linear(A.shape[1],64),torch.nn.ReLU(),
                            torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,1)).to(device)
    mu=float(np.mean(yt));sigma=float(np.std(yt)) or 1.0
    xt=torch.as_tensor(A,device=device);y=torch.as_tensor((yt-mu)/sigma,device=device)
    xb=torch.as_tensor(B,device=device);xc=torch.as_tensor(C,device=device)
    optim=torch.optim.Adam(net.parameters(),lr=0.001,weight_decay=0.0001)
    gen=torch.Generator().manual_seed(seed)
    best=float('inf');best_epoch=0;best_state=None;bad=0;rows=[]
    for epoch in range(1,epochs+1):
        net.train();tr_loss=0.0
        for idx in torch.randperm(len(A),generator=gen).split(128):
            idv=idx.to(device);optim.zero_grad(set_to_none=True)
            pred=net(xt[idv]).flatten();loss=torch.nn.functional.mse_loss(pred,y[idv]);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),20);optim.step()
            tr_loss+=float(loss.item())*len(idx)
        net.eval()
        with torch.no_grad(): pv=net(xb).flatten().cpu().numpy()*sigma+mu
        valmae=float(np.mean(abs(pv-yv)))
        if history:rows.append({'epoch':epoch,'train_mse_scaled':tr_loss/len(A),'validation_mae':valmae})
        if valmae<best-1.e-5:
            best=valmae;best_epoch=epoch;bad=0
            best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
        else:bad+=1
        if bad>=patience:break
    net.load_state_dict(best_state);net.eval()
    with torch.no_grad():
        pv=net(xb).flatten().cpu().numpy()*sigma+mu
        pt=net(xc).flatten().cpu().numpy()*sigma+mu
    return pv,pt,best_epoch,rows


def ridge_fit(A,B,C,yt,yv):
    candidates=[]
    for alpha in RIDGE_ALPHAS:
        m=Ridge(alpha=alpha).fit(A,yt)
        candidates.append((float(np.mean(abs(m.predict(B)-yv))),alpha))
    _,alpha=min(candidates)
    model=Ridge(alpha=alpha).fit(A,yt)
    return model.predict(B),model.predict(C),alpha


def plot_results(test,validpreds,history,out):
    plt.rcParams.update({'font.size':10})
    # Plot 1: held-out complete trajectories with sensor/cycle predictions.
    v=validpreds[(validpreds.seed==42)&(validpreds.model=='MLP')&(validpreds.features=='sensors_cycle')]
    engines=v.groupby('engine_id').size().sort_values().index.to_list()
    selected=[engines[i] for i in [0,len(engines)//3,2*len(engines)//3,-1]] if len(engines)>=4 else engines
    fig,ax=plt.subplots(2,2,figsize=(12,7));
    for a,e in zip(ax.ravel(),selected):
        d=v[v.engine_id==e].sort_values('cycle');a.plot(d.cycle,d.true_RUL,'k-',lw=2,label='True RUL')
        a.plot(d.cycle,d.prediction,linewidth=1.5,label='MLP (sensors + cycle)')
        base=validpreds[(validpreds.seed==42)&(validpreds.model=='Ridge')&(validpreds.features=='cycle')&(validpreds.engine_id==e)].sort_values('cycle')
        a.plot(base.cycle,base.prediction,alpha=.8,label='Ridge (cycle)')
        a.set(title=f'Validation engine {e}',xlabel='Observed cycle',ylabel='RUL (cycles)');a.grid(alpha=.2)
    ax[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'rul_trajectories_comparison.png',dpi=150);plt.close(fig)
    # Plot 2: test MAE by genuine RUL bins, all 6 models.
    df=test.copy();bins=[(-1,30,'0–30'),(30,80,'31–80'),(80,float('inf'),'>80')];labels=[];N=[];data=[]
    for lo,hi,name in bins:
        q=df[(df.true_RUL>lo)&(df.true_RUL<=hi)];labels.append(name);N.append(len(q))
        data.append(q.groupby(['model','features']).apply(lambda x:float(abs(x.true_RUL-x.prediction).mean()),include_groups=False).to_dict())
    combos=[('Ridge','cycle'),('Ridge','sensors'),('Ridge','sensors_cycle'),('MLP','cycle'),('MLP','sensors'),('MLP','sensors_cycle')]
    fig,ax=plt.subplots(figsize=(12,5));x=np.arange(3);w=.12
    for i,k in enumerate(combos):ax.bar(x+(i-2.5)*w,[r[k] for r in data],w,label=f'{k[0]} · {k[1]}')
    ax.set_xticks(x,[f'{label}\n(n={n})' for label,n in zip(labels,N)]);ax.set(ylabel='Test MAE (cycles)',title='Official test: final engine records only')
    ax.legend(ncol=3,fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'mae_by_rul_comparison.png',dpi=150);plt.close(fig)
    # MAPE bar chart / sensor benefit
    m=df.groupby(['model','features']).apply(lambda x:100*float(np.mean(np.abs((x.true_RUL[x.true_RUL>0]-x.prediction[x.true_RUL>0])/x.true_RUL[x.true_RUL>0]))),include_groups=False)
    fig,ax=plt.subplots(figsize=(10,4)); names=[f'{model}\n{features}' for model,features in combos]
    ax.bar(names,[m[k] for k in combos]);ax.set(title='MAPE on official test (true RUL > 0)',ylabel='MAPE (%)');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'mape_comparison.png',dpi=150);plt.close(fig)
    # curves for all feature groups, seed42
    dh=history[(history.seed==42)&(history.model=='MLP')]
    fig,ax=plt.subplots(figsize=(8,4))
    for f,group in dh.groupby('features'):ax.plot(group.epoch,group.validation_mae,label=f)
    ax.set(title='MLP validation MAE by input group (seed 42)',xlabel='Epoch',ylabel='MAE (cycles)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'mlp_learning_curves.png',dpi=150);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',default='data/CMAPSSData.zip')
    ap.add_argument('--out',default='outputs/baselines')
    ap.add_argument('--seeds',type=int,nargs='+',default=[17,42,73])
    ap.add_argument('--epochs',type=int,default=150)
    ap.add_argument('--patience',type=int,default=25)
    ap.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    args=ap.parse_args();torch.set_num_threads(min(torch.get_num_threads(),4))
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    train,test=read_data(args.data)
    rows=[];testpred=[];valpred=[];hist=[];splits=[]
    for seed in args.seeds:
        fit,val,train_ids,val_ids=split_data(train,seed)
        splits.append({'seed':seed,'train_engines':train_ids,'validation_engines':val_ids,'training_cycles':len(fit),'validation_cycles':len(val)})
        print(f'Seed {seed}: {len(fit)} training rows, {len(val)} validation rows',flush=True)
        yt=fit.RUL.to_numpy('float32');yv=val.RUL.to_numpy('float32')
        for features,cols in GROUPS.items():
            A,B,C,used=transform(fit,val,test,cols)
            for model in ['Ridge','MLP']:
                if model=='Ridge':
                    pv,pt,alpha=ridge_fit(A,B,C,yt,yv);epochs_used=0;logs=[]
                else:
                    pv,pt,epochs_used,logs=train_mlp(A,B,C,yt,yv,seed,args.epochs,args.patience,device)
                    alpha=None
                metrics=scores(yv,pv)
                rows.append({'seed':seed,'model':model,'features':features,'number_features':len(used),
                             'selected_ridge_alpha':alpha,'best_epoch':epochs_used,'train_cycles':len(fit),
                             **{'val_'+k:v for k,v in metrics.items()}})
                for r in logs:hist.append({'seed':seed,'model':model,'features':features,**r})
                for iid,cycle,truth,pred in zip(val.engine_id,val.cycle,yv,pv):
                    valpred.append({'seed':seed,'model':model,'features':features,'engine_id':int(iid),'cycle':int(cycle),'true_RUL':float(truth),'prediction':float(pred)})
                if seed==42:
                    # Predeclared test comparison, not used to select configurations.
                    for iid,cycle,truth,pred in zip(test.engine_id,test.cycle,test.RUL,pt):
                        testpred.append({'model':model,'features':features,'engine_id':int(iid),'cycle':int(cycle),
                                         'true_RUL':float(truth),'prediction':float(pred)})
                print(f'  {model:5} {features:13} validation MAE={metrics["MAE"]:.3f}',flush=True)
    if 42 not in args.seeds:raise ValueError('Include seed 42 for the fixed official-test comparison')
    g=pd.DataFrame(rows);t=pd.DataFrame(testpred);v=pd.DataFrame(valpred);h=pd.DataFrame(hist)
    g.to_csv(out/'validation_comparison.csv',index=False)
    g.groupby(['model','features']).agg(mean_MAE=('val_MAE','mean'),sd_MAE=('val_MAE','std'),
        mean_MAPE_pct=('val_MAPE_nonzero_pct','mean'),n_seeds=('seed','count')).reset_index().to_csv(out/'validation_summary.csv',index=False)
    t.to_csv(out/'test_predictions.csv',index=False)
    v.to_csv(out/'validation_predictions.csv',index=False)
    h.to_csv(out/'mlp_epoch_history.csv',index=False)
    results=[]
    for (model,feature),chunk in t.groupby(['model','features']):
        metric=scores(chunk.true_RUL,chunk.prediction)
        results.append({'model':model,'features':feature,'n_engines':len(chunk),**metric})
    result_df=pd.DataFrame(results).sort_values(['model','features'])
    result_df.to_csv(out/'test_metrics.csv',index=False)
    # Paired engine-level bootstrap: confidence interval for the difference in MAPE
    # percentage points; compare predictions on exactly the same 100 test engines.
    piv=t.pivot(index='engine_id',columns=['model','features'],values='prediction')
    true=t.drop_duplicates('engine_id').set_index('engine_id').loc[piv.index,'true_RUL'].to_numpy()
    valid=true>0; rng=np.random.default_rng(2026)
    impacts=[]
    comparisons=[(('MLP','cycle'),('MLP','sensors')),
                 (('MLP','cycle'),('MLP','sensors_cycle')),
                 (('MLP','sensors'),('MLP','sensors_cycle')),
                 (('Ridge','cycle'),('MLP','sensors_cycle'))]
    for (m1,g1),(m2,g2) in comparisons:
        err1=100*np.abs(piv[(m1,g1)].to_numpy()[valid]-true[valid])/true[valid]
        err2=100*np.abs(piv[(m2,g2)].to_numpy()[valid]-true[valid])/true[valid]
        diff=err1-err2
        draws=diff[rng.integers(0,len(diff),size=(10000,len(diff)))].mean(axis=1)
        impacts.append({'reference':f'{m1}:{g1}','alternative':f'{m2}:{g2}',
            'mape_reduction_pp':float(diff.mean()),
            'paired_bootstrap_ci95_low_pp':float(np.quantile(draws,0.025)),
            'paired_bootstrap_ci95_high_pp':float(np.quantile(draws,0.975)),
            'n_nonzero_engines':int(valid.sum())})
    pd.DataFrame(impacts).to_csv(out/'sensor_impact_bootstrap.csv',index=False)
    plot_results(t,v,h,out)
    settings={'data':'NASA C-MAPSS FD001','official_test_rows':len(test),'train_rows_total':len(train),
              'features':GROUPS,'ridge_alpha_grid':RIDGE_ALPHAS,'mlp_architecture':[64,32],
              'mlp_activation':'ReLU','optimizer':'Adam','lr':0.001,'weight_decay':0.0001,
              'max_epochs':args.epochs,'patience':args.patience,'seeds':args.seeds,
              'splits':splits,'test_seed':42,'test_protocol':'one final row per each engine; 100 predictions per model/feature group',
              'test_tuning':False,'mape_definition':'mean absolute percentage error only where y_true>0; zero-denominator rows excluded',
              'test_raw_predictions':'no nonnegative clipping; this is a regression performance comparison'}
    (out/'protocol.json').write_text(json.dumps(settings,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nOFFICIAL TEST (100 last rows, seed 42):\n',result_df[['model','features','MAE','RMSE','MAPE_nonzero_pct']].round(3).to_string(index=False),flush=True)
    print('Saved:',out.resolve())

if __name__=='__main__':main()
