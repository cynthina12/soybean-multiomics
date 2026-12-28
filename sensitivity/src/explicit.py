from shared_sens import *
import numpy as np
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import pools as p
from v4.common.graph import load_graph
from v5.m3_symbolic import fit as f, trees as t, inputs as inp

D=W/'models'
D.mkdir(exist_ok=True)
spec=grid(3)
@lru_cache(None)
def graph(ctx):
    return load_graph('hcaf',ctx)
def support(A,gi,w):
    S=A[gi]
    direct=S[:,gi].toarray()
    deg=np.maximum(S.sum(1).A.ravel(),1e-12)
    hop=(S@S.T).toarray()/deg[:,None]/deg[None,:]
    np.fill_diagonal(hop,0)
    return w*direct/max(1e-9,direct.max())+round(1-w,8)*hop/max(1e-9,hop.max())

def fit_functions(n,lin,non,search_cache,identity):
    basis=shadow(t.basis,[('X[:, :25]','X[:, :N]')],N=n)
    inner=shadow(t.search,[('labels[:25], range(25)','labels[:N], range(N)')],N=n,basis=basis)
    def search(*args):

        if identity not in search_cache:
            search_cache[identity]=inner(*args)
        return search_cache[identity]
    grammar=types.SimpleNamespace(**dict(vars(t),basis=basis,search=search))
    stage=shadow(f.path,[('[(np.arange(25), 12), (np.arange(25, M.shape[1]), 8)]',
                         '[(np.arange(N), cap1), (np.arange(N,M.shape[1]),cap2)]')],N=n,cap1=lin,cap2=non)
    fit=shadow(f.fit_arrays,[('labels[:25], range(25)','labels[:N], range(N)'),
          ('terms = labels[:25]','terms = labels[:N]'),('z.shape[1] > 25','z.shape[1] > N')],N=n,T=grammar,path=stage)
    base=shadow(f.base,[('X.shape[1] == 25','X.shape[1] == N'),('X[:, 25:]','X[:, N:]'),
           ('doc["center"][25:]','doc["center"][N:]'),('doc["scale"][25:]','doc["scale"][N:]')],N=n)
    predict=shadow(f.predict,[('z[:, 25:]','z[:, N:]'),('X[:, 25:]','X[:, N:]')],N=n)
    return fit,base,predict

def design(maps,ts,tr,pop,swap=None):
    site=p.map_ids(pop,tr,ts['id'])
    raw=p.raw(pop)
    cols=np.unique([m['column'] for g in maps for m in g['markers']])
    native=np.unique(site)
    ix=np.searchsorted(native,site)

    out=np.empty((len(native),len(maps)))
    for j,g in enumerate(maps):
        z=g['markers']
        c=[a['column'] for a in z]
        x=raw[np.ix_(native,c)].astype('d')
        if swap is not None:
            for l,m in enumerate(c):
                if m in (9644,9645,9646):x[:,l]=swap
        a=np.where(x<0,np.array([r['impute'] for r in z]),x)
        b=np.where([r['flip'] for r in z],2.-a,a)
        out[:,j]=b@np.array([r['weight'] for r in z])
    return np.ascontiguousarray(np.column_stack([out[ix],ts['X'][:,25:]]))

def build(key):
    loc=D/key
    loc.mkdir(exist_ok=True)
    if (loc/'complete.json').exists():return key+' cached'
    start=time.time()
    meta=p.read(key)
    pop,tr=meta['pop'],meta['trait']
    ctx=meta['context']; full=meta['protocol']=='full'
    prepared=json.loads((p.D/(key+'.json')).read_text())
    with np.load(p.V/'inputs'/(key+'.npz')) as a:
        train=dict(a)
    if not full:
        with np.load(p.V/'inputs'/(key+'.test.npz')) as a:
            assert set(a.files)=={'idx','X','id','env'}
            test=dict(a)
        assert not np.intersect1d(train['idx'],test['idx']).size
    original=json.loads((p.V/'models'/(key+'__0.json')).read_text())
    seed=t.SEED
    assert seed==original['seed']
    matrices={}; cache={}; fits={}; out={}; checks={}
    for tag,c in spec.items():
        gi,ss,gp=prepared['selection'].get(tag,prepared['selection']['base'])
        maps=[prepared['maps'][str(i)] for i in gi]
        labels=[g['gene'] for g in maps]+meta['names'][25:]
        n=len(maps)
        assert n==c['S2']
        ident=(tuple(gi),c['S1'])
        fid=(*ident,c['S5'],c['S6'])
        if fid in fits:
            alias=fits[fid]
            doc=json.loads((loc/(alias+'.json')).read_text())
            doc.update(setting=tag,reused=alias,ld_groups=gp,sources=ss)
            save_json(loc/(tag+'.json'),doc)
            if not full:out[tag]=out[alias]
            continue
        if tuple(gi) not in matrices:
            X=design(maps,train,tr,pop)
            U=None if full else design(maps,test,tr,pop)
            if tag=='base':
                np.testing.assert_allclose(X,train['X'],rtol=0,atol=2e-15)
                if not full:np.testing.assert_allclose(U,test['X'],rtol=0,atol=2e-15)
                X=train['X']
                if not full:U=test['X']
            matrices[tuple(gi)]=X,U
        X,U=matrices[tuple(gi)]
        A=support(graph(ctx),gi,c['S1'])
        if tag=='base':np.testing.assert_array_equal(A,train['support'])
        fit,base,predict=fit_functions(n,c['S5'],c['S6'],cache,ident)
        doc,C=fit(X,train['y'],train['env'],train['fam'],train['id'],train['pcs'],A,labels,seed)
        doc.update(names=labels,weather_columns=meta['weather_columns'],dosages=maps,ld_groups=gp,
                   key=key,setting=tag,sources=ss,reused=None)
        doc.update(base(doc,X,train['y'],C))
        if not full:
            pred=predict(doc,U)[0]
            assert len(pred)==meta['n_test'] and np.isfinite(pred).all()
            out[tag]=pred
        elif key=='grin__OIL__full__0':
            y0,y2=[predict(doc,design(maps,train,tr,pop,swap=s))[0] for s in (0,2)]
            doc['GmST05_joint']=float((y2-y0).mean())
            doc['fraction_lower']=float((y2<y0).mean())
        if tag=='base':
            assert [m['formula'] for m in doc['terms']]==[m['formula'] for m in original['terms']],key
            dcoef=float(np.max(np.abs(np.array([m['coef'] for m in doc['terms']])-[m['coef'] for m in original['terms']])))
            assert dcoef<1e-8,(key,dcoef)
            checks['coefficient_error']=dcoef
            if not full:
                with np.load(p.V/'predictions'/(key+'.npz')) as a:
                    np.testing.assert_array_equal(a['idx'],test['idx'])
                    err=float(np.abs(a['explicit']-pred).max())
                    assert err<1e-7,(key,err)
                    checks['prediction_error']=err
            if 'GmST05_joint' in doc:assert abs(doc['GmST05_joint']+1.13189302463)<1e-8
        save_json(loc/(tag+'.json'),doc)
        fits[fid]=tag
        t.clear()
    assert len(out)==(0 if full else 13)
    if not full:np.savez(loc/'test.npz',idx=test['idx'],**out)
    save_json(loc/'complete.json',dict(key=key,**checks,unique_searches=len(cache),unique_fits=len(fits)))
    return f'{key} {len(cache)} searches {len(fits)} fits {time.time()-start:.1f}s'

def run():
    keys=sorted(p.names(),key=lambda k: (not k.startswith('soynam'),k))
    assert all((p.D/(key+'.json')).exists() for key in keys)
    for ctx in ('seed','flower','shoot'):graph(ctx)
    with ProcessPoolExecutor(max_workers=int(os.getenv('FIT_JOBS','32'))) as pool:
        jobs=[pool.submit(build,key) for key in keys]
        for i,j in enumerate(as_completed(jobs),1):stamp(i,j.result())
    files=sorted(q for q in D.glob('*/*') if q.is_file())
    assert len(files)==132*14+117
    with (L/'models.sha256').open('w') as fh:
        for q in files:print(sha(q)+'  '+str(q.relative_to(ROOT)),file=fh)
    (L/'models_sealed.utc').write_text(time.strftime('%FT%T+00:00',time.gmtime())+'\n')
    stamp('complete, sealed')
if __name__=='__main__':run()
