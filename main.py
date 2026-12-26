import numpy as np
import pandas as pd
from pathlib import Path
from scipy.linalg import helmert
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, silhouette_score, precision_score, recall_score
from sklearn.base import clone
import argparse

T = ['attr','sinc','intel','fun','amb','shar']
P = [t+'1_1' for t in T]
S = [t+'3_1' for t in T[:5]]

def load(path):
    d=pd.read_csv(path,encoding='latin1')
    d=d.loc[~d.wave.between(6,9)].copy()
    p=d.groupby('iid')[P+S+['age','wave']].first()
    p=p.loc[p[P].notna().all(axis=1)&p[P].ge(0).all(axis=1)&p[P].sum(axis=1).gt(0)].copy()
    p[P]=p[P].div(p[P].sum(axis=1),axis=0)
    d=d.loc[d.iid.isin(p.index)&d.pid.isin(p.index)&(d.iid<d.pid)].drop_duplicates(['wave','iid','pid']).reset_index(drop=True)
    assert (d.match==d.dec*d.dec_o).all()
    return p,d

def features(p,d):
    a=p.loc[d.iid].reset_index(drop=True); b=p.loc[d.pid].reset_index(drop=True)
    pre=pd.DataFrame({'age_gap':abs(a.age-b.age),'mean_age':(a.age+b.age)/2,'interest_corr':d.int_corr})
    for c in P+S:
        pre[c+'_mean']=(a[c]+b[c])/2; pre[c+'_gap']=abs(a[c]-b[c])
    post=pre.copy()
    for t in T:
        post[t+'_mean']=(d[t]+d[t+'_o'])/2; post[t+'_min']=np.minimum(d[t],d[t+'_o'])
    def weighted(w,r):
        den=(w*np.isfinite(r)).sum(axis=1)
        return np.divide(np.nansum(w*r,axis=1),den,out=np.full(len(w),np.nan),where=den>0)
    def compat(ra,rb,n):
        x=weighted(a[P].to_numpy()[:,:n],ra); y=weighted(b[P].to_numpy()[:,:n],rb)
        return np.column_stack([(x+y)/2,np.minimum(x,y)])
    return pre,post,compat(b[S].to_numpy(),a[S].to_numpy(),5),compat(d[T].to_numpy(),d[[t+'_o' for t in T]].to_numpy(),6)

def clusters(p,waves,fold,diag,out):
    train=p.wave.isin(waves).to_numpy()
    # Remove the exact sum-to-one constraint with five orthonormal contrasts.
    x=p[P].to_numpy()@helmert(6).T
    x=StandardScaler().fit(x[train]).transform(x); xt=x[train]
    gs=[]; hs=[]
    for k in range(2,7):
        for cov in ['diag','full']:
            g=GaussianMixture(n_components=k,covariance_type=cov,n_init=5,reg_covar=1e-4,random_state=42).fit(xt)
            diag.append(dict(fold=fold,method='GMM',k=k,setting=cov,aic=g.aic(xt),bic=g.bic(xt),converged=g.converged_))
            if g.converged_: gs.append(g)
        for link in ['ward','average','complete']:
            lab=AgglomerativeClustering(n_clusters=k,linkage=link).fit_predict(xt); s=silhouette_score(xt,lab)
            hs.append((s,k,link,lab)); diag.append(dict(fold=fold,method='hierarchical',k=k,setting=link,silhouette=s))
    g=min(gs,key=lambda m:m.bic(xt)); ga=min(gs,key=lambda m:m.aic(xt))
    _,k,link,lab=max(hs,key=lambda z:z[0]); centers=np.array([xt[lab==j].mean(axis=0) for j in range(k)])
    # Hierarchical clustering has no predict method; assign new users to nearest centroid.
    assigned=((x[:,None,:]-centers[None,:,:])**2).sum(axis=2).argmin(axis=1); assigned[train]=lab
    for eps in [.5,1,1.5,2]:
        z=DBSCAN(eps=eps,min_samples=5).fit_predict(xt); keep=z!=-1; n=len(set(z[keep])); s=silhouette_score(xt[keep],z[keep]) if 2<=n<keep.sum() else np.nan
        diag.append(dict(fold=fold,method='DBSCAN',k=n,setting=str(eps),silhouette=s,noise_fraction=1-keep.mean()))
    soft=g.predict_proba(x)
    if fold==1:
        w=soft[train]; pd.DataFrame(w.T@p.loc[train,P].to_numpy()/w.sum(axis=0)[:,None],columns=T).to_csv(out/'cluster_profiles.csv',index=False)
        import matplotlib.pyplot as plt
        from scipy.cluster.hierarchy import linkage,dendrogram
        from sklearn.manifold import TSNE
        fig,ax=plt.subplots(figsize=(10,4)); dendrogram(linkage(xt,method=link),truncate_mode='lastp',p=25,ax=ax); fig.tight_layout(); fig.savefig(out/'dendrogram.png'); plt.close(fig)
        emb=TSNE(perplexity=25,init='pca',learning_rate='auto',random_state=42).fit_transform(xt)
        fig,ax=plt.subplots(); ax.scatter(*emb.T,c=soft[train].argmax(axis=1),cmap='tab10'); ax.set_title('Training participants: GMM groups'); fig.savefig(out/'tsne.png'); plt.close(fig)
    return {n:pd.DataFrame(v,index=p.index) for n,v in [('hard',np.eye(k)[assigned]),('soft',soft),('gmm_hard',np.eye(g.n_components)[soft.argmax(axis=1)]),('soft_aic',ga.predict_proba(x))]}

def pair_clusters(d,m):
    a=m.loc[d.iid].to_numpy(); b=m.loc[d.pid].to_numpy()
    return np.column_stack([(a+b)/2,abs(a-b),(a*b).sum(axis=1)])

def run(path,out):
    out.mkdir(parents=True,exist_ok=True)
    p,d=load(path); pre,post,ce,cp=features(p,d); y=d.match.to_numpy(); groups=d.wave.to_numpy()
    print(f'{len(p)} participants; {len(d)} dates; {len(set(groups))} waves; match rate {y.mean():.3f}',flush=True)
    models={'dummy':DummyClassifier(strategy='prior'),'logistic':LogisticRegression(max_iter=2000),'logistic_L1':LogisticRegression(penalty='l1',solver='liblinear',max_iter=2000),'logistic_balanced':LogisticRegression(class_weight='balanced',max_iter=2000),'linear_SVM':SVC(kernel='linear'),'RBF_SVM':SVC(),'RBF_balanced':SVC(class_weight='balanced')}
    rows=[]; diag=[]
    for fold,(tr,te) in enumerate(GroupKFold(5).split(pre,y,groups),1):
        print('Fold',fold,flush=True); memberships=clusters(p,np.unique(groups[tr]),fold,diag,out)
        for scenario,base,extra in [('pre',pre,ce),('post',post,cp)]:
            variants={'baseline':base.to_numpy(),'compatibility':np.column_stack([base,extra])}
            for n,m in memberships.items(): variants[n]=np.column_stack([base,pair_clusters(d,m)])
            variants['soft_compatibility']=np.column_stack([variants['soft'],extra])
            for variant,x in variants.items():
                for name,est in models.items():
                    if variant!='baseline' and name not in ['logistic','RBF_SVM']: continue
                    model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),clone(est)); model.fit(x[tr],y[tr]); pred=model.predict(x[te]); score=model.decision_function(x[te]) if hasattr(model,'decision_function') else model.predict_proba(x[te])[:,1]
                    rows.append(dict(fold=fold,scenario=scenario,features=variant,model=name,average_precision=average_precision_score(y[te],score),roc_auc=roc_auc_score(y[te],score),f1=f1_score(y[te],pred,zero_division=0),precision=precision_score(y[te],pred,zero_division=0),recall=recall_score(y[te],pred,zero_division=0)))
    r=pd.DataFrame(rows); r.to_csv(out/'fold_results.csv',index=False); pd.DataFrame(diag).to_csv(out/'clustering_diagnostics.csv',index=False)
    s=r.groupby(['scenario','features','model'])[['average_precision','roc_auc','f1','precision','recall']].agg(['mean','std']); s.columns=['_'.join(c) for c in s.columns]; s=s.reset_index().sort_values(['scenario','average_precision_mean'],ascending=[True,False]); s.to_csv(out/'summary.csv',index=False); print(s[['scenario','features','model','average_precision_mean','roc_auc_mean','f1_mean']].to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data',default='Speed Dating Data.csv'); parser.add_argument('--out',default='results'); args=parser.parse_args(); run(args.data,Path(args.out))
