from pathlib import Path
import json,csv,sys,hashlib
out=csv.writer(sys.stdout)
out.writerow('split sample group budget codec bytes ratio crf psnr lpips raw fallback refbytes sha256'.split())
groups=dict(list(csv.reader(open('folds.csv')))[1:])
for split in sys.argv[1:]:
    folders=sorted(Path(split+'214').glob('*'))
    assert len(folders)==dict(dev=18,test=24)[split]
    for d in folders:
        for b in (35000,80000,150000,220000,270000):
            for k in 'BTHV':
                p=d/(str(b)+k)
                score=json.loads(p.with_suffix('.score').read_text())
                info=json.loads(p.with_suffix('.json').read_text())
                data=p.with_suffix('.264' if k=='H' else '.bin').read_bytes()
                assert len(data)==info['size']
                out.writerow([split,d.name,groups.get(d.name,d.name[:3]),b,k,len(data),info.get('ratio',''),info.get('crf',''),score['psnr_y'],score['lpips'],info.get('raw',''),info.get('fallback',''),info.get('base',''),hashlib.sha256(data).hexdigest()])
