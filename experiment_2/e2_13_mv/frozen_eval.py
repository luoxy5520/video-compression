from fixedrd import *
import v214
def testv(job):
    item,budget=job
    d=location(item)
    p=d/f'{budget}V.bin'
    old=d/f'{budget}B.bin'
    x=load(item)
    peak=np.abs(x).max(axis=(1,2,3),keepdims=True).astype('<f4')
    ratio=json.loads(old.with_suffix('.json').read_text())['ratio']
    def trial(r):
        q=quantize(x,peak,r)
        return v214.pack(q,struct.pack('<4sBBd',b'E210',0,1,r)+peak.tobytes())
    z=trial(ratio)
    base=old.read_bytes()
    candidate=min(z,base,key=len)
    best=ratio,candidate
    if len(z)<budget*.999:
        low,high=.245,ratio
        for _ in range(14):
            r=(low*high)**.5
            buf=trial(r)
            if len(buf)<=budget:
                best=r,buf
                high=r
                if len(buf)>=budget*.999: break
            else:low=r
    r,buf=best
    p.write_bytes(buf)
    q,y=v214.unpack(p.read_bytes()) if buf[:4]==b'E21V' else (mv.unpack(p) if buf[:4]==b'E213' else decode(p))
    assert np.array_equal(q,quantize(x,peak,r)) and np.array_equal(y,q*step_for(peak,r))
    np.save(p.with_suffix('.npy'),y)
    save(p.with_suffix('.json'),dict(size=len(buf),ratio=r,raw=len(z),fallback=len(candidate),base=len(base)))
def cpujob(job):
    if test:lat(job)
    testv(job)
    print(job[0]['sample'],job[1],flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[2]=='v':
        with ProcessPoolExecutor(8) as pool:
            jobs=[]
            for item in items:
                if test:
                    while not Path(item['path']).with_suffix('.json').exists():time.sleep(3)
                jobs.extend(pool.submit(cpujob,(item,k)) for k in budgets)
            for job in jobs:job.result()
    elif sys.argv[2]=='h':
        with ProcessPoolExecutor(3) as pool:
            jobs=[]
            for item in items:
                while not (location(item)/'ref.yuv').exists():time.sleep(3)
                jobs.append(pool.submit(hsearch,item))
            for job in jobs:job.result()
    elif sys.argv[2]=='gpu':
        e=measure.base.b.QualityEvaluator(measure.WanVAE(vae_pth=measure.base.CHECKPOINT+'/Wan2.1_VAE.pth',device='cuda:0'))
        @torch.no_grad()
        def compare(ref,img):
            def pack(a):return torch.from_numpy(a.copy()).permute(0,3,1,2).cuda().float()/127.5-1
            value=e.lpips(pack(ref),pack(img)).mean().item()
            return dict(lpips=value,psnr_y=float(10*np.log10(255**2/max(1e-30,np.mean((e.to_yuv_y(ref)-e.to_yuv_y(img))**2)))),dists=None,psnr_rgb=None)
        e.compare=compare
        stages=['dev','test'] if not test else ['test']
        hold=[dict(sample=r['id']+'_'+k,path=str(ROOT/'ind214'/(r['id']+'_'+k+'.pt'))) for r in csv.DictReader(open(ROOT/'locked214.csv')) for k in r['seeds'].split('|')]
        pending=[(ROOT/'test214'/i['sample'],i,'BTHV') for i in hold]
        if not test: pending+=[(out/i['sample'],i,'V') for i in items]
        while pending:
            moved=False
            for d,i,ks in pending.copy():
                if not Path(i['path']).exists(): continue
                if ks!='V' and not Path(i['path']).with_suffix('.json').exists(): continue
                d.mkdir(exist_ok=True,parents=True)
                if not (d/'ref.yuv').exists():
                    ref=e.decode(torch.from_numpy(load(i)))
                    np.save(d/'ref.npy',ref)
                    raw=subprocess.run('ffmpeg -v error -f rawvideo -pix_fmt rgb24 -s 832x480 -r 16 -i pipe:0 -vf scale=in_range=full:out_range=limited:out_color_matrix=bt709 -pix_fmt yuv420p -f rawvideo pipe:1'.split(),input=ref.tobytes(),capture_output=True,check=True).stdout
                    (d/'ref.tmp').write_bytes(raw)
                    (d/'ref.tmp').replace(d/'ref.yuv')
                ref=None
                done=True
                for b in budgets:
                    for k in ks:
                        name=str(b)+k
                        target=d/(name+'.score')
                        if target.exists():continue
                        if not (d/(name+'.json')).exists():
                            done=False
                            continue
                        if ref is None:ref=np.load(d/'ref.npy')
                        if k=='H':
                            a=measure.h264(d/(name+'.264'),ref,e.to_yuv_y(ref).reshape(17,480,832),e)
                            a['psnr_y']=a['y_native']
                        else:a=compare(ref,e.decode(torch.from_numpy(np.load(d/(name+'.npy')))))
                        save(target,a)
                        moved=True
                if done:
                    pending.remove((d,i,ks))
                    print(d.name,'scored',flush=True)
            if not moved:time.sleep(3)
