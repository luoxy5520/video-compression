"""Select by complete byte count. Existing stream magic signals the mode."""
from test_mv import ROOT, decode, unpack, np
import csv
import statistics as stats

def read_stream(path):
    return unpack(path) if path.read_bytes()[:4]==b'E213' else decode(path)

if __name__=='__main__':
    rows=list(csv.DictReader((ROOT/'mv.csv').open()))
    assert len(rows)==90
    gains=[]
    for r in rows:
        key=r['sample']+'/'+r['budget']+'.bin'
        base=ROOT.parent/'e2_11_rans'/'results'/key
        mv=ROOT/'streams'/key
        dst=ROOT/'selected'/key
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(min(base.read_bytes(),mv.read_bytes(),key=len))
        assert all(np.array_equal(x,y) for x,y in zip(read_stream(dst),decode(base)))
        gains.append(100*(1-dst.stat().st_size/base.stat().st_size))
    print(stats.mean(gains),max(gains),sum(g>0 for g in gains))
