from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json
import numpy as np
from connectivity import load

HF = "https://huggingface.co/EleutherAI/pythia-70m/resolve/"
FINAL = HF+"a39f36b100fe8a5377810d56c3f4789b9c53ac42/"
INIT = HF+"87c8ac0ba129db9b084502d341c6ca8dec0fa01f/"
RNN="https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/da18eb429d0d0584a29fe5ed7faace241a5eae88/connectome/run/models/"
HASH={}
HASH["fly8101.npz"]="91add57bc3d0333b698a8021b19a03fc1fe6771edcfad58b7ddecb38aace9dd1"
HASH["fly8102.npz"]="36aa1b708e5f6cd8f33b6ffce2cb075cb341b6710dbfd1b4d1e76f9dfbfba535"
HASH["fly8103.npz"]="af9fb406eb43c31e7367eb2a9094495c20007e03333dbdb2f8adf3b4a490b8fb"
HASH["fly8104.npz"]="1c3fe52777523160f1c2fe5cc749f98740eb83f1b4ab26f17189e4fea36a08a7"
HASH["fly8105.npz"]="b800772c15e331dc74ed6d12a08e1baf8776c3bef1dc4f96a8e72414d3b4c290"
HASH["fly8106.npz"]="2d4a68b371fae5cb156bc81769d1faf1b65bbfbe37652d622c09f1b9fa58dd48"
HASH["initial0.part"]="a10d7029c1cd30a0f021e1ba96f0b89c9d5ac95cf8d76a39d852b0942de3821c"
HASH["initial214469096.part"]="7fbc892725d0c8bb125c8e933ef88f1446094abef4fceca0c00bc65a552d8881"
HASH["initial227078632.part"]="aeaf9d3b038f394c3b780af53b9ce850ef7ddf5bb6bd9b08b1f0fcdc59444f5b"
HASH["initial239688168.part"]="7b43e37abeea9527fc06b99889d7babe9ca220035ed204aaee92b04971857d96"
HASH["initial252297704.part"]="cc46c0b4554eef9c94c3dd1708b135cbb26057fadef8281aecbb1eb7e1f2a47a"
HASH["initial264907240.part"]="768d26f897b08469ceddcd5fc11da4b0d10a4095eccf61e94cdfeb7e94c34252"
HASH["initial277516776.part"]="59032932a00fa232af9a6d62b3e5755d5f717b9f742441beb0391dee05c5b350"
HASH["tokens.json"]="c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
HASH["final.safetensors"]="ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"


def fetch(folder):
    folder.mkdir(exist_ok=True,parents=True)
    for key, digest in HASH.items():
        f=folder/key
        if not f.exists():
            if key.startswith("fly"):
                url=RNN+key
            elif key=="tokens.json":
                url=FINAL+"tokenizer.json"
            else:
                url=(INIT if key.startswith("initial") else FINAL)+"model.safetensors"
            if key.endswith(".part"):
                a=int(key[7:-5])
                n=4194304 if a else 32768
                ranges=[(a,a+n)]
            elif key=="final.safetensors":
                ranges=[(j,min(166029852,j+8000000)) for j in range(0,166029852,8000000)]
            else:
                ranges=[None]
            pieces=[]
            for bounds in ranges:
                req=Request(url)
                if bounds:
                    req.add_header("Range","bytes=%d-%d"%(bounds[0],bounds[1]-1))
                with urlopen(req,timeout=90) as stream:
                    part=stream.read()
                    if bounds and len(part)!=bounds[1]-bounds[0]:
                        raise ValueError("wrong byte range")
                    pieces.append(part)
            content=b"".join(pieces)
            if hashlib.sha256(content).hexdigest()!=digest:
                raise ValueError(key)
            f.write_bytes(content)
        if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
            raise ValueError(key)


def header(p):
    with open(p,'rb') as f:
        n=int.from_bytes(f.read(8),'little')
        return json.loads(f.read(n)),n+8


def final_weights(folder):
    p=folder/'final.safetensors'
    h,offset=header(p)
    return {k:np.memmap(p,'<f2','r',offset=offset+v["data_offsets"][0],
                        shape=tuple(v["shape"])) for k,v in h.items()
            if v.get("dtype")=="F16"}


def strongest(w,density,seed):
    v=np.abs(w.ravel())
    m=round(w.size*density)
    cut=np.partition(v,-m)[-m]
    assert cut>0 and np.isfinite(w).all()
    keep=v>cut
    ties=np.flatnonzero(v==cut)
    keep[np.random.default_rng(seed).choice(ties,m-keep.sum(),replace=False)]=True
    assert int(keep.sum())==m
    return np.where(keep.reshape(w.shape),w,0.)


def matrices(folder):
    fetch(folder)
    for i,name in enumerate(["worm","fly"]):
        w,ids,types,_=load(folder,name)
        yield name,i,w,ids,types
    for i in range(6):
        seed=8101+i
        rng=np.random.default_rng(seed)
        def draw(m,n):
            return (rng.normal(size=(m,n))/np.sqrt(m)).astype('f')
        draw(8,468)
        one,w,two=draw(468,468),draw(468,482),draw(482,482)
        with np.load(folder/f"fly{seed}.npz") as f:
            np.testing.assert_array_equal(one,f["initial1"])
            np.testing.assert_array_equal(two,f["initial2"])
            for q,arr in enumerate([w,f["bridge"]]):
                idx=10+2*i+q
                yield f'rnn{seed}_'+('trained' if q else 'initial'),idx,strongest(arr,.06,[76100,idx]),None,None
    h,base=header(folder/'initial0.part')
    trained=final_weights(folder)
    for i in range(6):
        key=f'gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight'
        assert h[key]["dtype"]=="F32" and h[key]["shape"]==[2048,512]
        offset=base+h[key]["data_offsets"][0]
        w=np.fromfile(folder/f"initial{offset}.part",dtype="<f4").reshape(2048,512)
        for q,arr in enumerate([w,trained[key].astype('f')]):
            idx=30+2*i+q
            yield f'lm{i}_'+('trained' if q else 'initial'),idx,strongest(arr.T,.03,[76100,idx]),None,None
