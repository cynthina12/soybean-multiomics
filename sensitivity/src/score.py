from shared_sens import *
import pandas as pd,numpy as np
from scipy.stats import pearsonr
from v4.common.config import ART
from v4.m3_symbolic.m3_sym_gxe import eval_env_predictions
V=EXP/'v5'
D=W/'models'
ref=V/'allele_evidence/outputs'
grid3=grid(3)
def check_seal():
    manifest=(L/'models.sha256').read_text().splitlines()
    assert len(manifest)==1965
    for row in manifest:
        a,b=row.split('  ',1)
        assert sha(ROOT/b)==a
    stamp('sealed predictions checked')
    (L/'score.utc').write_text(time.strftime('%FT%T+00:00',time.gmtime())+'\n')
def overlap(x,y):
    return len(x&y)/len(x|y) if x|y else 1.
def model_stats():
    reports=[]; full_terms=[]; switch={}
    for p in sorted(D.glob('*/complete.json')):
        key=p.parent.name
        pop,tr,prot,k=key.split('__')
        base_sets=None
        for tag in grid3:
            d=json.loads((p.parent/(tag+'.json')).read_text())
            assert d['setting']==tag and d['key']==key
            genes={a['gene'] for a in d['dosages']}
            used={z for term in d['terms'] for z in term['genes']}
            assert used<=genes
            linear={t['formula'] for t in d['terms'] if not t['n_ops']}
            nonlinear={t['formula'] for t in d['terms'] if t['n_ops']}
            vs=[genes,used,linear,nonlinear]
            if tag=='base':base_sets=vs
            c=grid3[tag];n=len(set(d['ld_groups']))
            assert len(genes)==c['S2'] and n>=c['S4']
            assert len(linear)<=c['S5'] and len(nonlinear)<=c['S6']
            prefix=dict(setting=tag,population=pop,trait=tr,protocol=prot,fold=int(k))
            row=dict(**prefix,n_candidates=len(genes),n_ld=n,n_used=len(used),n_linear=len(linear),
                     n_nonlin=len(nonlinear),n_3var=sum(t['arity']==3 for t in d['terms']),
                     n_priority=d['sources'].count('LD-TCR'),candidate_J=overlap(genes,base_sets[0]),
                     used_J=overlap(used,base_sets[1]),linear_J=overlap(linear,base_sets[2]),
                     nonlinear_J=overlap(nonlinear,base_sets[3]),reused=d['reused'] or '',
                     candidate_genes='|'.join(sorted(genes)),used_genes='|'.join(sorted(used)))
            reports.append(row)
            if prot=='full':
                for t in d['terms']:
                    full_terms.append(dict(**prefix,formula=t['formula'],n_inputs=t['arity'],n_ops=t['n_ops'],
                                       coefficient=t['coef'],genes='|'.join(t['genes'])))
            if key=='grin__OIL__full__0':switch[tag]=(d['GmST05_joint'],d['fraction_lower'])
    assert len(reports)==132*len(grid3) and len(switch)==13
    df=pd.DataFrame(reports)
    df.to_csv(R/'S_models.csv',index=False)
    pd.DataFrame(full_terms).to_csv(R/'S_full_terms.csv',index=False)
    return df,switch

def pairs(explicit):
    df=pd.read_csv(ref/'star_genes.csv')
    df=df.loc[((df.trait=='FLOWERDATE') & (df.gene=='E1/E2/E3')) | df.trait.isin(['MATDATE','HEIGHT','OIL']) |
              ((df.trait=='PROTEIN') & (df.gene!='GmST05'))].copy()
    assert len(df)==14
    byid=pd.read_csv(ref/'star_accessions.csv.gz')
    byid['E1/E2/E3']=byid.E1+' '+byid.E2+' '+byid.E3
    allrows=[]
    for tr,idx in df.groupby('trait'):
        ph=pd.read_csv(EXP/f'artifacts/pheno_mean_{tr}.csv.gz')[['acc','y']]
        a=byid.loc[byid.trait==tr].merge(ph.reset_index(),on='acc',validate='1:1',how='left')
        np.testing.assert_allclose(a.observed,a.y,atol=1e-10,rtol=0)
        pred=explicit[tr][a['index'].to_numpy()]
        np.testing.assert_allclose(a.explicit,pred[:,0],atol=1e-7,rtol=0)
        for z in idx.itertuples():
            label=a['group' if z.gene=='GmSWEET39' else z.gene]
            lo,hi=label==z.start,label==z.end
            assert lo.sum()==z.n_start and hi.sum()==z.n_end
            sd=a.y[hi].mean()-a.y[lo].mean()
            assert abs(sd-z.obs_diff)<1e-10
            contrast=pred[hi].mean(0)-pred[lo].mean(0)
            assert abs(contrast[0]-z.oof_diff)<1e-7
            for tag,val in zip(grid3,contrast):
                allrows.append(dict(setting=tag,trait=tr,gene=z.gene,start=z.start,end=z.end,n_start=z.n_start,
                                    n_end=z.n_end,observed=sd,oof=val,concordant=int(val*sd>0),d_vs_frozen=val-contrast[0]))
    res=pd.DataFrame(allrows)
    assert len(res)==14*len(grid3)
    res.to_csv(R/'S_directions.csv',index=False)
    return res
def performance():
    old=pd.read_csv(V/'results/fold_scores.csv').query("version=='v5' and model=='SymGxE'").set_index(['protocol','trait','fold'])
    rows=[];predmap={}
    for key in sorted(k.name for k in D.glob('*__full__0')):
        pop,tr=key.split('__')[:2]
        with np.load(ART/f'm3/{pop}/{tr}.npz') as f:
            y=f['y'];e=f['env']
            for prot in (['G'] if pop=='grin' else ['S1_RIL','S2_Family','S3_UnseenYear']):
                group=f['fold_'+prot]
                if prot=='G':predmap[tr]=np.full((len(y),13),np.nan)
                for k in np.unique(group[group>=0]):
                    out=D/f'{pop}__{tr}__{prot}__{k}'
                    ix=np.flatnonzero(group==k)
                    with np.load(out/'test.npz') as dd:
                        np.testing.assert_array_equal(dd['idx'],ix)
                        if prot=='G':predmap[tr][ix]=np.column_stack([dd[tag] for tag in grid3])
                        for tag in grid3:
                            z=eval_env_predictions(y[ix],dd[tag],None if pop=='grin' else e[ix])
                            if tag=='base':assert abs(z['r_within_env']-old.loc[(prot,tr,k),'r_within_env'])<1e-8
                            rows.append(dict(setting=tag,population=pop,protocol=prot,trait=tr,fold=k,n=len(ix),r=z['r_within_env'],
                                             n_env=z['n_eval_env'],n_constant=z['n_constant_env']))
    folds=pd.DataFrame(rows)
    assert len(folds)==117*13 and all(np.isfinite(v).all() for v in predmap.values())
    folds.to_csv(R/'S_folds.csv',index=False)
    traits=folds.groupby(['setting','protocol','trait'],as_index=False,sort=False).r.mean()
    traits=traits.merge(traits[traits.setting=='base'][['protocol','trait','r']].rename(columns={'r':'r0'}),
                        on=['protocol','trait'],validate='m:1')
    traits['delta_r']=traits.r-traits.r0
    traits.to_csv(R/'S_traits.csv',index=False)
    summ=traits.groupby(['setting','protocol'],sort=False,as_index=False).agg(
        r=('r','mean'),delta_r=('delta_r','mean'),max_abs_trait_delta=('delta_r',lambda x:float(np.abs(x).max())))
    current=pd.read_csv(V/'results/v4_v5.csv').query("model=='SymGxE'").set_index('protocol')
    for t in summ.query("setting=='base'").itertuples():assert abs(t.r-current.loc[t.protocol,'r_v5'])<1e-8
    return summ,pairs(predmap)

def run():
    check_seal()
    model,switch=model_stats()
    summary,contrasts=performance()
    summary.to_csv(R/'S_protocols.csv',index=False)
    reports=[]
    for tag,c in grid3.items():
        fold=model.query("setting==@tag and protocol!='full'")
        full=model.query("setting==@tag and protocol=='full'")
        tests=summary.query("setting==@tag").set_index('protocol')
        cnt=contrasts.query("setting==@tag")
        assert len(fold)==117 and len(full)==15 and len(tests)==4 and len(cnt)==14
        reports.append(dict(setting=tag,**c,**{k:tests.loc[k,'r'] for k in ['G','S1_RIL','S2_Family','S3_UnseenYear']},
                        n_concordant=cnt.concordant.sum(),GmST05_delta=switch[tag][0],fraction_lower=switch[tag][1],
                        mean_candidate_J=fold.candidate_J.mean(),mean_gene_J=fold.used_J.mean(),
                        mean_linear_J=fold.linear_J.mean(),mean_nonlinear_J=fold.nonlinear_J.mean(),
                        candidate_changes=(fold.candidate_J<1).sum(),full_linear=full.n_linear.sum(),full_nonlin=full.n_nonlin.sum(),
                        full_three_inputs=full.n_3var.sum(),mean_ld=fold.n_ld.mean(),min_ld=fold.n_ld.min()))
    assert reports[0]['n_concordant']==12
    pd.DataFrame(reports).to_csv(R/'S_summary.csv',index=False)
    stamp('All 117 folds and 14 reference contrasts match the archived center.')
if __name__=='__main__':run()
