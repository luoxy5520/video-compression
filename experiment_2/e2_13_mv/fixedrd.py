from tilebase import *
import tilebase,test_mv as mv
import subprocess,json,sys,os,zlib
sys.path.insert(0,str(ROOT.parent/'e2_12_content'))
import measure
from evaluate import quantize,load,save,estimate
from concurrent.futures import ProcessPoolExecutor
budgets=[35000,80000,150000,220000,270000]
test=sys.argv[1]=='test'
out=ROOT/('test214' if test else 'dev214')
items=json.loads((ROOT.parent/'e2_11_rans/inputs.json').read_text())
if test:
    items=[dict(sample=r['id']+'_'+k,path=str(ROOT/'ind214'/(r['id']+'_'+k+'.pt'))) for r in csv.DictReader(open(ROOT/'locked214.csv')) for k in r['seeds'].split('|')]
    assert len(items)==24
def location(item):
    d=out/item['sample']
    d.mkdir(exist_ok=True,parents=True)
    return d
def baseline(q,h,est):
    opts=[]
    for mode in MODES:
        a=transform(q,mode)
        opts.append((estimate(a),mode,a))
    _,mode,a=min(opts,key=lambda r:r[0])
    side=zlib.compress(mv.search(q).tobytes(),9)
    ids=np.frombuffer(zlib.decompress(side),'u1').reshape(4,15,26)
    res=mv.compensate(q,ids)
    _,m,b=min([(estimate(transform(res,k)),k,transform(res,k)) for k in ('channel_i8','space_x')],key=lambda r:r[0])
    if est:return min(estimate(a),estimate(b)+len(side)+8)
    def pack(k,v):return b'E210'+bytes([MODES.index(k),1])+h[6:78]+compress(v)[0]
    return min(pack(mode,a),struct.pack('<4sI',b'E213',len(side))+side+pack(m,b),key=len)
def lat(job):
    item,budget=job
    d=location(item)
    x=load(item)
    peak=np.abs(x).max(axis=(1,2,3),keepdims=True).astype('<f4')
    def trial(k,r):
        q=quantize(x,peak,r)
        h=struct.pack('<4sBBd',b'E210',0,1,r)+peak.tobytes()
        return baseline(q,h,False) if k=='B' else tilebase.encode(q,h)
    r0=1.
    for k in ['B','T']:
        p=d/f'{budget}{k}.bin'
        if p.exists() and p.with_suffix('.json').exists():
            r0=json.loads(p.with_suffix('.json').read_text())['ratio']
            continue
        lo,hi=.245,64.
        best=None
        if not test:
            st=(ROOT/'selected'/item['sample']/(str(budget)+'.bin')).read_bytes()
            offset=0 if st[:4]==b'E210' else 8+struct.unpack_from('<I',st,4)[0]
            r0=struct.unpack_from('<d',st,offset+6)[0]
            if k=='B':best=r0,st
        for it in range(17):
            if best and len(best[1])>=budget*.999: break
            r=r0 if it==0 and (not test or k!='B') else (lo*hi)**.5
            buf=trial(k,r)
            if len(buf)<=budget:
                hi=r
                if not best or r<best[0]:best=r,buf
            else:lo=r
            if it==0 and (not test or k!='B'):
                if len(buf)<=budget:lo=max(.245,r*.55)
                else:hi=min(64.,r*1.65)
        assert best
        r0,buf=best
        p.write_bytes(buf)
        q,z=tilebase.unpack(p.read_bytes()) if k=='T' else (mv.unpack(p) if buf[:4]==b'E213' else decode(p))
        assert np.array_equal(q,quantize(x,peak,r0)) and np.array_equal(z,q*step_for(peak,r0))
        np.save(p.with_suffix('.npy'),z)
        save(p.with_suffix('.json'),dict(ratio=r0,size=len(buf)))
    print('latent',p,flush=True)
def hsearch(item):
    d=location(item)
    raw=(d/'ref.yuv').read_bytes()
    cache={}
    def get(crf):
        if crf not in cache:
            cache[crf]=subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','yuv420p','-s','832x480','-r','16','-i','pipe:0','-c:v','libx264','-preset','medium','-crf',str(crf),'-g','17','-bf','2','-refs','3','-threads','4','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-color_range','tv','-f','h264','pipe:1'],input=raw,capture_output=True,check=True).stdout
        return cache[crf]
    for budget in budgets:
        p=d/f'{budget}H.264'
        if p.with_suffix('.json').exists(): continue
        lo,hi=0.,51.
        for _ in range(12):
            mid=round((lo+hi)/2,3)
            n=len(get(mid))
            if n>budget:lo=mid
            else:hi=mid
            if budget*.999<=n<=budget:break
        if not any(len(v)<=budget for v in cache.values()):get(51.)
        crf=min(cache,key=lambda c:(len(cache[c])>budget,abs(len(cache[c])-budget)))
        p.write_bytes(cache[crf])
        save(p.with_suffix('.json'),dict(crf=crf,size=p.stat().st_size))
    print('h264',d,flush=True)
def gpu():
    e=measure.base.b.QualityEvaluator(measure.WanVAE(vae_pth=measure.base.CHECKPOINT+'/Wan2.1_VAE.pth',device='cuda:0'))
    for item in items:
        d=location(item)
        ref=e.decode(torch.from_numpy(load(item)))
        np.save(d/'ref.npy',ref)
        raw=subprocess.run('ffmpeg -v error -f rawvideo -pix_fmt rgb24 -s 832x480 -r 16 -i pipe:0 -vf scale=in_range=full:out_range=limited:out_color_matrix=bt709 -pix_fmt yuv420p -f rawvideo pipe:1'.split(),input=ref.tobytes(),capture_output=True,check=True).stdout
        (d/'ref.tmp').write_bytes(raw)
        (d/'ref.tmp').replace(d/'ref.yuv')
        print('ref',d,flush=True)
    pending=[(location(i),str(b)+k) for i in items for b in budgets for k in 'BTH']
    while pending:
        progressed=False
        for d,name in pending.copy():
            dst=d/(name+'.score')
            if not (d/(name+'.json')).exists(): continue
            if not dst.exists():
                ref=np.load(d/'ref.npy')
                if name.endswith('H'):
                    a=measure.h264(d/(name+'.264'),ref,e.to_yuv_y(ref).reshape(17,480,832),e)
                    a['psnr_y']=a['y_native']
                else:a=e.compare(ref,e.decode(torch.from_numpy(np.load(d/(name+'.npy')))))
                save(dst,a)
            pending.remove((d,name))
            progressed=True
        if not progressed:time.sleep(2)
    print('scored',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[2]=='gpu':gpu()
    elif sys.argv[2]=='lat':
        with ProcessPoolExecutor(7) as pool:list(pool.map(lat,[(i,b) for i in items for b in budgets]))
    else:
        with ProcessPoolExecutor(4) as pool:
            jobs=[]
            for i in items:
                while not (location(i)/'ref.yuv').exists():time.sleep(2)
                jobs.append(pool.submit(hsearch,i))
            for j in jobs:j.result()
