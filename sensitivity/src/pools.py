from shared_sens import *
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np, pandas as pd
from functools import lru_cache
from v4.common.config import ART, GENO
from v4.common.graph import gene_table,load_graph
from v4.m2_ranking import m2_ld_tcr as rank, loci
from v4.m3_symbolic import shortlist as sl, equations as eq
from v4.m3_symbolic.scan import fingerprint
V=EXP/'v5/artifacts'
D=W/'pools'; D.mkdir(exist_ok=True)
spec=grid(3)
def names():
    keys=json.loads((V/'inputs/index.json').read_text())
    assert len(keys)==len(set(keys))==132 and sum('__full__' in k for k in keys)==15
    return keys
def read(key):
    return json.loads((V/'inputs'/(key+'.json')).read_text())
@lru_cache(None)
def setup():
    gt=gene_table()
    return gt,rank.load_multimodal_priors(gt)
@lru_cache(None)
def raw(pop):
    return (np.load(GENO/'dosage.npy',mmap_mode='r').T if pop=='grin' else
            np.load(ART/'soynam/geno_29k_lifted.npy',mmap_mode='r'))
@lru_cache(None)
def line_ids(trait):
    return pd.read_csv(EXP/f'artifacts/pheno_mean_{trait}.csv.gz',usecols=['gidx']).gidx.to_numpy(int)
def map_ids(pop,tr,local):
    return line_ids(tr)[local] if pop=='grin' else local

def select(c,ranked,direct,w,z,keep):
    n,q,minimum=c['S2'],c['S3'],c['S4']
    spare=n-minimum
    gp=shadow(loci.gene_pool,[('alt[:5]','alt[:spare]'),('budget - 5','budget - spare')],spare=spare)
    pool=shadow(sl.combined_pool,[('quota = budget // 3','quota = preset'),('len(counts) >= 5','len(counts) >= spare'),
        ('budget - 5','budget - spare')],gene_pool=gp,preset=q,spare=spare)
    genes,sources=pool(ranked,direct,w,z,keep,budget=n)
    assert len(genes)==len(set(genes))==n
    groups=list(map(int,ranked['ld_group'][genes]))
    assert max(Counter(groups).values())<=2 and len(set(groups))>=minimum
    return list(map(int,genes)),sources,groups

def prepare(key):
    dst=D/(key+'.json')
    if dst.exists():return key
    meta=read(key)
    pop,tr,ctx=meta['pop'],meta['trait'],meta['context']
    stem=ART/f'm3/{pop}/{tr}'
    full=meta['protocol']=='full'
    src=(stem.with_suffix('.json') if full else stem.parent/f"{tr}_folds"/f"{meta['protocol']}_{meta['fold']}.json")
    assert sha(src)==meta['map_hash']
    record=json.loads(src.read_text())
    rec=record['eq'] if full else record
    direct=rec['direct_order']
    assert len(direct)>=30
    gt,priors=setup()
    with np.load(V/'inputs'/(key+'.npz')) as d:
        u=np.unique(d['id'])
        assert fingerprint(d['idx'],d['y'])==meta['train_hash']
    sample=map_ids(pop,tr,u)
    source=ART/meta['rank_source']
    assert sha(source)==meta['rank_hash']
    with np.load(source) as scan:
        z,keep=scan['z_snp'],scan['tested_snp']
        if full:
            with np.load(ART/f'm2/scores_{pop}_{tr}.npz') as m:
                ranked={k:m[k] for k in ('ld_tcr','ld_group','marker')}
        else:
            np.testing.assert_array_equal(u,scan['sample_idx'])
            assert str(scan['hash_train'])==meta['train_hash']
            ranked=rank.rank_panel(pop,tr,scan,None,priors[ctx],gt,sample)
    w=loci.anchor(pop,ctx).copy()
    w.data[~keep[w.indices]]=0
    w.eliminate_zeros()
    sel={k:select(c,ranked,direct,w,z,keep) for k,c in spec.items() if k=='base' or k[:2] in ('S2','S3','S4')}
    genes,ss,gp=sel['base']
    assert genes==[m['gene_idx'] for m in meta['dosages']] and gp==meta['ld_groups'] and ss==rec['candidate_sources'],key
    union=sorted(set(i for ids,_,_ in sel.values() for i in ids))
    cols=np.unique(np.concatenate([w.indices[w.indptr[g]:w.indptr[g+1]] for g in union]))
    g=raw(pop)[np.ix_(sample,cols)]
    means=np.full(len(z),np.nan)
    means[cols]=np.where(g>=0,g,0).sum(0)/(g>=0).sum(0)
    maps={j:dict(gene_idx=j,gene=gt.id.iat[j],markers=eq._dosage_spec(w,j,z,means)) for j in union}
    for m in meta['dosages']:
        assert maps[m['gene_idx']]['markers']==m['markers'],(key,m['gene'])
    save_json(dst,dict(maps=maps,selection=sel))
    return key
if __name__=='__main__':
    keys=names()
    setup()
    for ctx in ('seed','flower','shoot'):rank.diffusion_operator(ctx)
    with ProcessPoolExecutor(max_workers=int(os.getenv('POOL_JOBS','14'))) as pool:
        futures=[pool.submit(prepare,k) for k in keys]
        for j,ft in enumerate(as_completed(futures)):stamp(j+1,ft.result())
    stamp('132 candidate pools match archived definitions')
