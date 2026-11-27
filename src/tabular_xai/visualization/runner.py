"""Private, deterministic article outputs from verified completed runs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from ..analysis.runner import _verify
from ..analysis.ale_comparison import curve_issue
from ..data.loader import sha256_file
from ..config import load_config
from ..experiment.artifacts import new_run, write_json
from ..utils.reproducibility import artifact_hashes, environment

MODELS={'elastic_net':'Elastic Net','random_forest':'Random Forest','xgboost':'XGBoost'}

def save(fig, folder, name):
    try:
        fig.tight_layout()
        fig.savefig(folder/f'{name}.png',dpi=300,bbox_inches='tight')
        fig.savefig(folder/f'{name}.pdf',bbox_inches='tight')
    finally: plt.close(fig)


def latex_escape(value):
    replacements={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(replacements.get(c,c) for c in str(value))


def write_table(frame,path):
    frame.to_csv(path.with_suffix('.csv'),index=False)
    def cell(v):
        if pd.isna(v): return '--'
        if isinstance(v,(float,np.floating)): return f'{v:.4f}'
        return latex_escape(v)
    lines=[r'\begin{tabular}{'+'l'*len(frame.columns)+'}',r'\hline',' & '.join(map(latex_escape,frame.columns))+r' \\',r'\hline']
    lines+=[' & '.join(cell(v) for v in row)+r' \\' for row in frame.itertuples(index=False,name=None)]
    lines += [r'\hline',r'\end{tabular}']
    path.with_suffix('.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def heatmap(matrix, labels, title, folder, name, limits=None):
    fig,ax=plt.subplots(figsize=(max(5,len(labels)*.85),max(4,len(labels)*.7)))
    im=ax.imshow(np.ma.masked_invalid(matrix),cmap='coolwarm' if limits==(-1,1) else 'viridis',vmin=limits[0] if limits else None,vmax=limits[1] if limits else None)
    ax.set_xticks(range(len(labels)),labels,rotation=45,ha='right'); ax.set_yticks(range(len(labels)),labels)
    for i,j in np.ndindex(matrix.shape):
        v=matrix[i,j]; ax.text(j,i,'—' if not np.isfinite(v) else (f'{v:.2f}' if limits else str(int(v))),ha='center',va='center',fontsize=8,color='white' if np.isfinite(v) and im.norm(v)<.35 else 'black')
    ax.set_title(title); fig.colorbar(im,ax=ax); save(fig,folder,name)


def run_visualization(predictive_run,xai_run,analysis_run):
    pred,xai,analysis=map(lambda p:Path(p).resolve(),(predictive_run,xai_run,analysis_run))
    pm,xm,am=map(_verify,(pred,xai,analysis))
    ph,xh,ah=[sha256_file(p/'manifest.json') for p in (pred,xai,analysis)]
    if xm['source_manifest_sha256']!=ph or am['predictive_manifest_sha256']!=ph or am['xai_manifest_sha256']!=xh or len({m['dataset_sha256'] for m in (pm,xm,am)})!=1 or len({m['mode'] for m in (pm,xm,am)})!=1: raise ValueError('Visualization provenance mismatch')
    cfg=load_config(pred/'config.yaml'); fmt=cfg['output'].get('table_format','parquet'); classes=json.loads((pred/'classes.json').read_text()); labels=list(map(str,classes)); n=len(labels)
    dest=new_run(pred.parent/'visualization'); figs=dest/'figures'; tables=dest/'tables'; figs.mkdir(); tables.mkdir()
    meta=dict(status='running',mode=pm['mode'],dataset_sha256=pm['dataset_sha256'],predictive_manifest_sha256=ph,xai_manifest_sha256=xh,analysis_manifest_sha256=ah)
    write_json(dest/'manifest.json',meta)
    def csv(root,name): return pd.read_csv(root/f'{name}.csv',dtype={'feature':str},keep_default_na=False,na_values=[''] )
    def read(root,name): return pd.read_parquet(root/f'{name}.parquet') if fmt=='parquet' else csv(root,name)
    try:
        write_json(dest/'environment.json',environment()); write_json(dest/'classes.json',classes)
        g=csv(pred,'summary_global'); c=csv(pred,'summary_class'); oof=read(pred,'predictions'); freq=csv(analysis,'selection_frequency'); agr=csv(analysis,'rank_agreement_summary'); stability=csv(analysis,'rank_stability_summary'); imp=csv(analysis,'importance_stability'); ale=read(xai,'ale')
        # Legacy XAI runs may contain invalid original-scale grids.
        if not ale.empty:
            valid=[g for _,g in ale.groupby(['model','outer_fold','feature','class_index']) if curve_issue(g)=='ok']
            ale=pd.concat(valid,ignore_index=True) if valid else ale.iloc[:0].copy()
        for root,names in [(pred,['summary_global','summary_class','pooled_global','pooled_class']),(analysis,['selection_frequency','rank_agreement_summary','rank_stability_summary','importance_stability','ale_agreement_summary','ale_stability_summary','friedman','wilcoxon_holm'])]:
            for name in names: write_table(csv(root,name),tables/name)
        wide=g.assign(display=g.apply(lambda r:f"{r['mean']:.3f} ± {r['std']:.3f}",axis=1)).pivot(index='metric',columns='model',values='display').reset_index(); write_table(wide,tables/'performance_compact')
        fig,ax=plt.subplots(figsize=(9,4)); metrics=list(g.metric.unique()); pos=np.arange(len(metrics)); width=.24
        for i,m in enumerate(MODELS):
            s=g[g.model==m].set_index('metric').reindex(metrics); ax.bar(pos+(i-1)*width,s['mean'],width,yerr=s['std'].fillna(0),label=MODELS[m],capsize=2)
        ax.set_xticks(pos,metrics,rotation=30,ha='right'); ax.set_ylabel('Outer-fold mean ± SD'); ax.legend(); save(fig,figs,'performance')
        for m,part in oof.groupby('model'):
            cm=confusion_matrix(part.y_true,part.y_pred,labels=range(n)).astype(float); heatmap(cm,labels,MODELS[m]+' — pooled OOF counts',figs,f'confusion_{m}')
            for kind in ('roc','pr'):
                fig,ax=plt.subplots(figsize=(6,4.5))
                for k,label in enumerate(labels):
                    y=(part.y_true==k).astype(int); p=part[f'probability_{k}'];
                    if kind=='roc': x,z,_=roc_curve(y,p); score=roc_auc_score(y,p)
                    else: z,x,_=precision_recall_curve(y,p); score=average_precision_score(y,p)
                    ax.plot(x,z,label=f'{label} ({score:.3f})')
                if kind=='roc': ax.plot([0,1],[0,1],linestyle='--',color='gray')
                ax.set(xlabel='False positive rate' if kind=='roc' else 'Recall',ylabel='True positive rate' if kind=='roc' else 'Precision',title=MODELS[m]+' — pooled OOF '+kind.upper(),xlim=(0,1),ylim=(0,1.03)); ax.legend(fontsize=8); save(fig,figs,f'{kind}_{m}')
        def bars(frame,value,error,title,name,limit=15):
            if frame.empty:return
            s=frame.sort_values(value,ascending=False).head(limit).iloc[::-1]; fig,ax=plt.subplots(figsize=(7,max(3,.32*len(s)+1.4))); ax.barh(s.feature,s[value],xerr=s[error].fillna(0) if error else None); ax.axvline(0,color='gray',linewidth=.7); ax.set_title(title); save(fig,figs,name)
        bars(freq,'selection_frequency',None,'Selection frequency','selection_frequency')
        for (m,method,k),part in imp[imp.true_class_index==-1].groupby(['model','method','class_index']):
            bars(part,'mean','std',f'{MODELS[m]} — {method.upper()} — '+('global' if k==-1 else labels[k])+ ' (selected folds only)',f'{method}_{m}_class_{k}')
        global_agr=agr[(agr.class_index==-1)&(agr.true_class_index==-1)]; keys=[(m,t) for t in ('pfi','shap') for m in MODELS]; keylabels=[MODELS[m]+' '+t.upper() for m,t in keys]
        for metric,part in global_agr.groupby('metric'):
            mat=np.full((len(keys),len(keys)),np.nan)
            for r in part.itertuples():
                i=keys.index((r.model_a,r.method_a)); j=keys.index((r.model_b,r.method_b)); mat[i,j]=mat[j,i]=r.mean
            heatmap(mat,keylabels,f'Global agreement — {metric} (mean valid folds)',figs,f'agreement_{metric}',(-1,1) if metric in ('spearman','kendall') else (0,1))
        # Plot fold-pair stability as distributions, never independent replicates.
        raw=csv(analysis,'rank_stability'); raw=raw[(raw.class_index==-1)&(raw.true_class_index==-1)]
        for metric in ['spearman','kendall']:
            groups=[(MODELS[m]+' '+t.upper(),p[metric].dropna().to_numpy()) for (m,t),p in raw.groupby(['model','method'])]; groups=[(l,v) for l,v in groups if len(v)]
            if groups:
                fig,ax=plt.subplots(figsize=(8,4)); ax.boxplot([v for _,v in groups]); ax.set_xticks(range(1,len(groups)+1),[l for l,_ in groups],rotation=35,ha='right'); ax.set_ylim(-1.05,1.05); ax.set_title('Descriptive fold-pair stability — '+metric); save(fig,figs,'stability_'+metric)
        eligible=set(ale.feature); shap=imp[(imp.method=='shap')&(imp.class_index==-1)&(imp.true_class_index==-1)].groupby('feature')['mean'].mean(); shortlist=freq[freq.feature.isin(eligible)].assign(shap=lambda d:d.feature.map(shap)).sort_values(['selection_frequency','shap','feature'],ascending=[False,False,True]).head(cfg['explainability']['ale']['max_article_features']); write_table(shortlist,tables/'ale_shortlist')
        for fi,feature in enumerate(shortlist.feature):
            for k in range(n):
                part=ale[(ale.feature==feature)&(ale.class_index==k)]; fig,ax=plt.subplots(figsize=(6,4));
                for (m,f),p in part.groupby(['model','outer_fold']):
                    p=p.sort_values('grid_index'); ax.plot(p.feature_value,p.effect,marker='.',label=f'{MODELS[m]} / {f}',alpha=.75)
                ax.axhline(0,color='gray',linewidth=.7); ax.set(xlabel=feature,ylabel='Centered probability effect',title=f'ALE — {labels[k]} (native fold support)'); ax.legend(fontsize=6,ncol=2); save(fig,figs,f'ale_{fi:02d}_class_{k}')
        # Individual SHAP values are private. No pooling of incompatible feature codes.
        for m in MODELS:
            folder=xai/'folds'/'00'/m; md=json.loads((folder/'shap_metadata.json').read_text()); features=md['features']
            with np.load(folder/'shap_values.npz',allow_pickle=False) as z:
                values=z['values']; base=z['base_values']; predicted=z['predicted']; rows=z['row_positions']; feature_values=z['feature_values'] if 'feature_values' in z.files else None
            roles=json.loads((folder/'features.json').read_text())
            for k in range(n):
                order=np.argsort(-np.abs(values[:,:,k]).mean(axis=0),kind='stable')[:15][::-1]; rng=np.random.default_rng(42); fig,ax=plt.subplots(figsize=(7,max(3,.35*len(order)+1.5)))
                colored=False
                for j,f in enumerate(order):
                    jitter=j+rng.uniform(-.15,.15,len(values))
                    if feature_values is not None and roles[features[f]]['role']!='categorical':
                        col=feature_values[:,f]; lo,hi=np.min(col),np.max(col)
                        ax.scatter(values[:,f,k],jitter,c=(col-lo)/(hi-lo) if hi>lo else np.full(len(col),.5),cmap='coolwarm',vmin=0,vmax=1,s=8,alpha=.6); colored=True
                    else: ax.scatter(values[:,f,k],jitter,color='gray',s=8,alpha=.5)
                if colored:
                    cb=fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0,1),cmap='coolwarm'),ax=ax,ticks=[0,1]); cb.ax.set_yticklabels(['Low','High']); cb.set_label('Within-feature relative value')
                ax.set_yticks(range(len(order)),[features[f] for f in order]); ax.axvline(0,color='gray'); ax.set(xlabel='SHAP probability contribution',title=f'{MODELS[m]} — fold 0 — {labels[k]} (attribution distribution)'); save(fig,figs,f'shap_distribution_{m}_{k}')
            # Deterministic example: lowest row position, predicted class; aggregate omitted features.
            i=int(np.argmin(rows)); k=int(np.argmax(predicted[i])); v=values[i,:,k]; order=np.argsort(-np.abs(v),kind='stable')[:12]; names=[features[j] for j in order]; vals=list(v[order]); rest=np.delete(v,order)
            if len(rest): names.append('Other features'); vals.append(float(rest.sum()))
            start=float(base[i,k]); fig,ax=plt.subplots(figsize=(7,max(3,.35*len(vals)+1.8))); current=start
            for j,d in enumerate(vals): ax.barh(j,abs(d),left=min(current,current+d),color='tab:red' if d>=0 else 'tab:blue'); current+=d
            ax.set_yticks(range(len(names)),names); ax.invert_yaxis(); ax.axvline(start,linestyle='--',color='gray'); ax.axvline(predicted[i,k],color='black'); ax.set(xlabel='Probability',title=f'{MODELS[m]} — baseline {start:.3f} → prediction {predicted[i,k]:.3f}'); save(fig,figs,f'shap_waterfall_{m}')
        (dest/'README.md').write_text(f'# Private article outputs\n\nMode: {pm["mode"]}. Debug outputs are not scientific results.\n\nOOF curves pool predictions across external folds; fold-level means are separate. Error bars are sample SD, not confidence intervals. ALE lines show each fold on native support. SHAP distribution plots show fold 0 with within-feature relative colors for numeric/ordinal values when available; nominal or legacy values are gray; waterfall uses lowest row position and predicted class. All files require privacy review before publication. Statistical tests are exploratory.\n',encoding='utf-8')
        meta['status']='complete'
    except BaseException as exc:
        meta.update(status='failed',error_type=type(exc).__name__); raise
    finally:
        meta['artifacts']=artifact_hashes(dest); write_json(dest/'manifest.json',meta)
    return dest
