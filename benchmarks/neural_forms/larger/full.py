"""Exploratory complete census on animal masks. No new significance tests."""
from scan6 import *
from connectivity import load
from san.hasa import compile_polynomial,decode_written,expand_polynomial

full=ct.CDLL(str(Path(__file__).resolve().with_name('census6.so')))
full.full.argtypes=[U,ct.c_uint64,ct.c_int,I,F,I,U,U,I]
full.full.restype=ct.c_uint64


def census(w,ids,types):
    c=csc_matrix(w)
    c.sort_indices()
    d=np.diff(c.indptr).astype('int64')
    n=int((d*(d-1)*(d-2)//6).sum())
    x=np.empty(n,np.uint64)
    if lib.keys(w.shape[1],c.indptr,c.indices,x,n)!=n:
        raise ArithmeticError("triple count")
    x.sort()
    lut=np.full(w.shape,-1,np.int32)
    s,t=np.nonzero(w)
    lut[s,t]=np.arange(len(s))
    region=np.where(types=='KC',1,np.where(types=='MBON',2,0)).astype(np.int32)
    count=np.zeros(12,np.uint64)
    byclass=np.zeros((4,14),np.uint64)
    best=np.zeros((6,8),np.int32)
    total=full.full(x,n,w.shape[1],lut,w[s,t].astype(float),region,count,byclass,best)
    assert total==byclass[:,0].sum()
    np.testing.assert_array_equal(count,byclass[:,1:13].sum(0))
    result=dict(total=total,near=count[:6].tolist(),exact=count[6:].tolist(),
                byclass=byclass.tolist(),examples={})
    for j,(strength,near,*nodes) in enumerate(best):
        if not strength:continue
        m=w[np.ix_(nodes[:3],nodes[3:])]
        p={tuple(int(z==r or z==3+k) for z in range(6)):int(m[r,k])
           for r in range(3) for k in range(3)}
        r=compile_polynomial(p)
        g=decode_written(r.code,r.language)
        assert expand_polynomial(g)==p
        result['examples'][FORMS[j]]=dict(ids=ids[nodes].astype(str).tolist(),classes=types[nodes].tolist(),
            matrix=m.tolist(),also_near=int(near),rank=r.ranks[(0,1,2)],expr=g.to_math_expression(),bits=r.chosen.bits,code=r.code)
    return result


if __name__=="__main__":
    folder,out=map(Path,sys.argv[1:])
    raw=json.loads((out/'networks.json').read_text())
    results={}
    for key in ['worm','fly']:
        w,ids,types,_=load(folder,key)
        results[key]=r=census(w,ids,types)
        assert r['total']==raw[key]['universe']
        if key=='worm':
            for k in ['near','exact']:assert r[k]==raw[key][k]
        print(key,r['total'],r['near'],r['exact'],r['byclass'],flush=True)
    (out/'census.json').write_text(json.dumps(results,indent=2)+'\n')
