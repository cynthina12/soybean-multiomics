from shared_sens import *
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.stats import rankdata
from v4.m2_ranking import m2_ld_tcr as m,loci
from v4.common.config import ART, RES
from v4.common.graph import gene_table,load_graph
D=W/'ranking'
D.mkdir(exist_ok=True)
spec=grid(2)
gt=gene_table()
priors=m.load_multimodal_priors(gt)
groups=m.unique_gene_sets(m.load_gene_sets(gt))[0]
assert len(groups)==875
idx={g:i for i,g in enumerate(gt.id)}
archive=pd.read_csv(RES/'candidates/reference_evidence.csv')
module_inputs={p:pd.read_csv(RES/f'm2_set_scores_{p}.csv.gz') for p in ['GRIN','SoyNAM']}
tasks=[(p,t) for p,lst in [('GRIN',m.GRIN_TRAITS),('SoyNAM',m.NAM_TRAITS)] for t in lst]
def top(x,k=20):
    cut=np.partition(x,-k)[-k]
    w=(x>cut).astype(float)
    w[x==cut]=(k-w.sum())/(x==cut).sum()
    assert np.isclose(w.sum(),k)
    return w
def jacc(w,w0):
    return float(np.minimum(w,w0).sum()/np.maximum(w,w0).sum())
def prioritize(c):
    loc=shadow(loci.locus_groups,[('p[j] - 1500000, p[j] + 1500001','p[j] - rad, p[j] + rad + 1'),
        ('r * r >= 0.50','r * r >= threshold')],rad=round(1e6*c['G3']),threshold=c['G2'])
    return shadow(loci.prioritize,locus_groups=loc)

channels=shadow(m.rank_gene_sets_all_methods,[('    weighted = assoc * np.minimum(1.0, count / 2.0)',
    '    return list(members),assoc,count,independent_view,network_view')],_ks_scores=lambda *x:{})
def fuse(c,state):
    keys,assoc,count,ind,net=state
    a=assoc*np.where(count==1,c['M2'],np.minimum(1.,count/2.))
    def vote(x):
        return c['M1']/(c['M1']+rankdata(-np.asarray(x)))
    return c['M3']*vote(a[:,0])+vote(a[:,1])+vote(a[:,2])+vote(ind)+vote(net)
def run(job):
    pop,tr=job; low=pop.lower()
    dest=D/f'{pop}_{tr}.json'
    if dest.is_file():return dest.name
    ctx=m.TRAIT_CTX[tr]
    network=graphs[ctx]
    df=archive.query('population==@pop and trait==@tr').copy()
    ids=np.array([idx[x] for x in df.gene],dtype=int)
    baseline=module_inputs[pop].query('trait==@tr').set_index('set_id').sort_index()
    ref=baseline.reference_positive.to_numpy(bool)
    npos=int(ref.sum())
    ok=npos>=2 and npos<len(ref)
    np.testing.assert_array_equal(ref,[bool(set(ids).intersection(groups[g])) for g in baseline.index])
    with np.load(ART/f'gwas/{low}/gwas_{tr}.npz') as f:
        z,p,sample,tests,zs,keep,zw=[f[k] for k in ('z_hcaf','p_hcaf','sample_idx','tested_hcaf','z_snp','tested_snp','z_win')]
    z=z.astype(float); p=p.astype(float)
    with np.load(ART/f'm2/scores_{low}_{tr}.npz') as f:
        archived_rank=dict(f)
    form={}; result=[]; pairs=[]; lists=[]
    for tag,c in spec.items():
        if not tag.startswith('M'):
            if c['G1'] not in form:
                form[c['G1']]=m.compute_ld_tcr_scores(z,m.diffusion_operator(ctx),priors[ctx],gt,
                                             restart=round(1.-c['G1'],9),iters=20)
            direct,std,trans,local,source=form[c['G1']]
            rec=prioritize(c)(low,sample,gt,loci.anchor(low,ctx),zs,keep,z,zw,direct,source,priors[ctx],trans)
            gene=rec['ld_tcr']
            ranks=rankdata(-gene)
            state=channels(z,p,gene,std,trans,network,groups,tested_hcaf=tests,ld_group=rec['ld_group'])
            assert list(baseline.index)==state[0]
            if tag=='base':
                for name in ('ld_group','marker','source','ld_tcr'):
                    np.testing.assert_array_equal(rec[name],archived_rank[name])
                np.testing.assert_array_equal(ranks[ids],df['rank'].to_numpy())
                base_state=state
                w0=top(gene)
                groups0=rec['ld_group']
            w=top(gene)
            result.append(dict(target='gene',setting=tag,population=pop,trait=tr,references=len(ids),
                tested=len(gene),hits20=int((ranks[ids]<=20).sum()),mrr=float((1/ranks[ids]).mean()),
                J20=jacc(w,w0),retained20=float(np.minimum(w,w0).sum()),ld_groups=len(np.unique(rec['ld_group'])),
                group_id_change=int((rec['ld_group']!=groups0).sum())))
            for gi,s in zip(ids,df.symbol):
                pairs.append(dict(setting=tag,population=pop,trait=tr,gene=gt.id.iat[gi],symbol=s,rank=ranks[gi]))
            for gi in np.flatnonzero(w>0):
                lists.append(dict(target='gene',setting=tag,population=pop,trait=tr,id=gt.id.iat[gi],
                             rank=ranks[gi],inclusion=w[gi],positive=bool(gi in ids)))
        else:
            state=base_state
        vals=fuse(c,state)
        if tag=='base':
            np.testing.assert_allclose(vals,baseline.LD_TCR_Set.to_numpy(),rtol=0,atol=2e-14)
            u0=top(vals)
        if ok:
            r=rankdata(-vals)
            u=top(vals)
            auc=1-(r[ref].sum()-npos*(npos+1)/2)/(npos*(len(ref)-npos))
            result.append(dict(target='module',setting=tag,population=pop,trait=tr,references=npos,
                tested=len(ref),hits20=float(u[ref].sum()),auroc=float(auc),J20=jacc(u,u0),
                retained20=float(np.minimum(u,u0).sum())))
            for j in np.flatnonzero(u>0):
                lists.append(dict(target='module',setting=tag,population=pop,trait=tr,id=state[0][j],
                                 rank=r[j],inclusion=u[j],positive=ref[j]))
    save_json(dest,dict(scores=result,reference=pairs,lists=lists))
    return dest.name

def aggregate():
    files=[json.loads((D/f'{p}_{t}.json').read_text()) for p,t in tasks]
    get=lambda label:pd.DataFrame([row for f in files for row in f[label]])
    scores=get('scores'); ref=get('reference'); lists=get('lists')
    assert len(ref)==140*7
    assert len(scores)==15*7+13*13
    scores.to_csv(R/'GM_traits.csv',index=False)
    ref.to_csv(R/'G_reference_ranks.csv',index=False)
    lists.to_csv(R/'GM_top20.csv',index=False)
    for target,prefix in [('gene','G'),('module','M')]:
        tab=scores[scores.target==target]
        out=[]
        for (setting,pop),q in tab.groupby(['setting','population'],sort=False):
            d=dict(setting=setting,population=pop,n_traits=len(q),pairs=q.references.sum(),hits20=q.hits20.sum(),
                   J20=q.J20.mean(),minJ20=q.J20.min(),retained20=q.retained20.mean())
            if target=='gene':
                reps=ref.query('setting==@setting and population==@pop')
                d.update(mrr=(1./reps['rank']).mean(),groups_changed=q.group_id_change.sum())
                if setting=='base':
                    old=pd.read_csv(RES/'m2_known_genes_summary.csv').query("method=='LD_TCR' and population==@pop").iloc[0]
                    assert len(reps)==old.n_pairs_total and abs(d['mrr']-old.gw_mrr)<1e-12
            else:
                d.update(auroc=q.auroc.mean())
                if setting=='base':
                    old=pd.read_csv(RES/'m2_pathway_ranking_summary.csv').query("method=='LD_TCR_Set' and population==@pop").iloc[0]
                    assert len(q)==old.traits_eval and abs(d['auroc']-old.mean_auroc)<1e-12
            if setting=='base':
                compare=pd.read_csv(RES/'comparison/shortlist_hits.csv')
                method='v4_LD_TCR' if prefix=='G' else 'v4_LD_TCR_Set'
                actual=compare.query('method==@method and population==@pop').iloc[0].hits20
                assert abs(d['hits20']-actual)<1e-10
            out.append(d)
        pd.DataFrame(out).to_csv(R/(prefix+'_summary.csv'),index=False)
if __name__=='__main__':
    graphs={ctx:load_graph('hcaf',ctx) for ctx in set(m.TRAIT_CTX.values())}
    for ctx in graphs:m.diffusion_operator(ctx)
    with ProcessPoolExecutor(max_workers=int(os.getenv('RANK_JOBS','12'))) as pool:
        for t in as_completed([pool.submit(run,task) for task in tasks]):stamp(t.result())
    aggregate()
    stamp('all 140 reference pairs and 13 eligible module profiles checked')
