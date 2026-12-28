from shared_sens import *
import gc, numpy as np, pandas as pd
from scipy import sparse
from concurrent.futures import ProcessPoolExecutor
from v4.common.config import ART, RES, CONTEXTS, FUSION, VIEWS
from v4.common.graph import gene_ids, load_graph
from v4.m1_fusion import step2_multimodal_fusion as f, step3_evaluate_fusion as ev, expression as ex
from v4.m1_fusion.preserve import protect,evidence

D=W/'fusion'; D.mkdir(exist_ok=True)
def build(tag):
    cfg=grid(1)[tag]; dest=D/tag; dest.mkdir(exist_ok=True)
    if (dest/'done.json').exists():return
    stamp(tag,'start')
    which=ART/'m1'
    n=len(gene_ids())
    views={v:sparse.load_npz(which/f'raw_views/{v}.npz').astype('f').astype('d').tocsr() for v in VIEWS}
    probs=f.calibrate_view_probabilities(views)
    lovo=shadow(f.compute_lovo_reliability,[
        ('0.65 * np.minimum(s1, 1.0) + 0.35 * np.minimum(s2, 1.0)','p1 * np.minimum(s1, 1.0) + p2 * np.minimum(s2, 1.0)')],
        p1=cfg['H1'],p2=round(1-cfg['H1'],8),log=lambda *a:None)
    fuse=shadow(f.fuse_hcaf_noisy_or,[('0.30 * np.log1p','b * np.log1p'),('0.85 * lin_sum.tocsr()','sharp_coef * lin_sum.tocsr()')],b=cfg['H2'],sharp_coef=cfg['H3'])
    pi,info=lovo(probs)
    if tag=='base':np.testing.assert_array_equal(pi.astype('f'),np.load(which/'pi_hcaf.npy'))
    raw=fuse(probs,pi,info["lovo_edge_support"],prune_k=65)
    extra,_=evidence(views,pi,info['lovo_edge_support'])
    ppi=views['ppi']
    del views,probs
    with np.load(FUSION/'cell_profiles.npz',allow_pickle=True) as cp:
        sc=np.log1p(np.nan_to_num(cp['values'].astype(float)))
        sc_names=list(map(str,cp['states']))
    with np.load(which/'gene_epi_137states.npz',allow_pickle=True) as data:
        atac=data['atac'];atac_names=list(map(str,data['states']))
    all_expr=f.load_bulk_context_expr('all',n)
    single=ex.single_cell()
    rows=[]
    for ctx in CONTEXTS:
        profile,has,mean=all_expr if ctx=='all' else f.load_bulk_context_expr(ctx,n)
        g,mm=f.multimodal_context_activity(ctx,mean,all_expr[2],sc,sc_names,atac,atac_names)
        np.testing.assert_array_equal(g.astype('f'),np.load(which/f'g_activity_{ctx}.npy'))
        consensus=f.apply_context_gating(raw,g,profile,has,mm,ctx)
        A=protect(consensus,extra).astype('f').astype('d')
        B=consensus.astype('f').astype('d')
        orig=load_graph('hcaf',ctx)
        if tag=='base':
            assert (orig!=A).nnz==0 and (load_graph('consensus',ctx)!=B).nnz==0
        both=orig.multiply(A).nnz
        row=dict(setting=tag,context=ctx,edges=A.nnz//2,active=(A.getnnz(1)>0).sum(),
                 ppi_retained=A.multiply(ppi).nnz/ppi.nnz,edge_J=both/(orig.nnz+A.nnz-both),
                 **{v+'_mean_weight':info['mean_weight_where_present'][v] for v in VIEWS})
        if ctx in ('all','seed'):
            sparse.save_npz(dest/f'hcaf__{ctx}.npz',A.astype('f'),compressed=False)
            score=ex.expression_weights(A,B,[all_expr[0],profile,single]).astype('f').astype('d')
            if tag=='base':assert (score!=load_graph('expression',ctx)).nnz==0
            fn=ev.eval_seed_multiomics if ctx=='seed' else ev.eval_libault_14tissue
            scores=shadow(fn,load_graph=lambda *args:score,log=lambda *args:None)(compare={('expression',ctx):None})
            for key in (['mean_r','mean_r_cond_centred','metabolome_sig_cosine'] if ctx=='seed' else ['mean_r']):
                row[key]=float(scores[key].iat[0])
            if tag=='base':
                reference=pd.read_csv(RES/'comparison'/('expression_seed.csv' if ctx=='seed' else 'expression_atlas.csv')).set_index('graph')
                for key in ('mean_r','mean_r_cond_centred','metabolome_sig_cosine'):
                    if key in row: assert abs(reference.loc['expression__'+ctx,key]-row[key])<1e-10
            del score
        rows.append(row)
        stamp(tag,ctx,'checked')
    save_json(dest/'done.json',rows)

def pathway(tag):
    dest=D/tag
    if (dest/'path.done').exists():return
    def load(name,ctx):
        return load_graph(name,ctx) if name!='hcaf' else sparse.load_npz(dest/f'hcaf__{ctx}.npz').astype('d')
    call=shadow(ev.eval_pathway_benchmark,RES=dest,load_graph=load,
        available_graphs=lambda only_hcaf:[('hcaf','all'),('hcaf','seed')],WORKERS=int(os.getenv('PER_NET','2')))
    df=call()
    assert len(df)==2 and (df.pathways==152).all()
    if tag=='base':
        old=pd.read_csv(RES/'m1_benchmark1_pathway_rows.csv')
        cur=pd.read_csv(dest/'m1_benchmark1_pathway_rows.csv')
        keys=['graph','pathway','repeat']
        join=cur.merge(old,on=keys,suffixes=('_new','_old'),validate='1:1')
        assert len(join)==912
        for metric in ['auroc_matched','recall50','held','train_n']:
            np.testing.assert_allclose(join[metric+'_new'],join[metric+'_old'],atol=1e-11,rtol=0)
    (dest/'path.done').write_text('ok')
    stamp(tag,'pathway evaluation complete')

def summary():
    rows=[];items=[];agg=[]
    for tag in grid(1):
        dest=D/tag
        tmp=pd.DataFrame(json.loads((dest/'done.json').read_text()))
        rows.append(tmp)
        frame=pd.read_csv(dest/'m1_benchmark1_pathway_rows.csv')
        items.append(frame.assign(setting=tag))
        path=pd.read_csv(dest/'m1_benchmark1_pathway.csv').set_index('graph')
        t=tmp.set_index('context')
        agg.append(dict(setting=tag,**grid(1)[tag],auc_all=path.loc['hcaf__all','auroc_matched'],auc_seed=path.loc['hcaf__seed','auroc_matched'],
             seed_r=t.loc['seed','mean_r'],seed_adjusted=t.loc['seed','mean_r_cond_centred'],seed_cosine=t.loc['seed','metabolome_sig_cosine'],
             atlas_r=t.loc['all','mean_r'],min_edge_J=t.edge_J.min(),min_active=t.active.min()))
    pd.concat(rows).to_csv(R/'H_networks.csv',index=False)
    pd.concat(items)[['setting','graph','pathway','repeat','held','train_n','auroc_matched','recall50']].to_csv(R/'H_pathways.csv',index=False)
    pd.DataFrame(agg).to_csv(R/'H_summary.csv',index=False)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.getenv('NET_JOBS','7'))) as pool:
        list(pool.map(build,grid(1)))
    with ProcessPoolExecutor(max_workers=int(os.getenv('PATH_JOBS','7'))) as pool:
        list(pool.map(pathway,grid(1)))
    summary()
