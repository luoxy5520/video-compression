"""Read-only artifact audit, including original R1 at all three grids."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
E25=ROOT.parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');args=p.parse_args()
    markers=sorted((ROOT/'results/samples').glob('*/k*/complete.json'))
    if args.require_complete:assert len(markers)==36
    differences=[];stream_count=0;arms_count=0;cases=set()
    for marker in markers:
        folder=marker.parent;meta=json.loads(marker.read_text());sid=meta['sample'];k=meta['k']
        assert (sid,k) not in cases;cases.add((sid,k))
        assert meta['original_state_history_gate'] and meta['arms']==12
        keep=json.loads((folder/'true_keep_tail.json').read_text())
        assert keep['latent_exact'] and keep['latent_mse']==0 and keep['lpips']==0
        for state in ('true','sync'):
            for hist in ('keep','reset'):
                for grid in ('tail','2','4'):
                    stem=f'{state}_{hist}_{grid}'
                    assert (folder/f'{stem}.pt').is_file()
                    row=json.loads((folder/f'{stem}.json').read_text())
                    assert (row['sample'],row['k'],row['state'],row['history'],row['grid'])==(sid,k,state,hist,grid)
                    arms_count+=1
        for grid in ('tail','2','4'):
            n=21-k if grid=='tail' else int(grid)
            current=json.loads((folder/f'sync_reset_{grid}.json').read_text())
            old=json.loads((E25/'results/refine'/sid/f'R1_clean_skip_k{k}_b0_n{n}_sync.json').read_text())
            dl=abs(current['lpips']-old['lpips']);dy=abs(current['psnr_y']-old['psnr_y'])
            assert dl<=1e-5 and dy<=1e-4,(sid,k,grid,dl,dy)
            differences.append(dict(sample=sid,k=k,grid=grid,lpips_abs_difference=dl,psnr_y_abs_difference=dy))
        streams=folder/'streams';rate=json.loads((streams/'rates.json').read_text())
        assert len(rate['marginal'])==28
        for row in rate['marginal']:
            assert row['independent_process_decode']
            path=streams/f'{row["name"]}_b{row["bits"]}.lvc1'
            assert path.stat().st_size==row['bytes'];stream_count+=1
        assert (streams/'history.unipc').stat().st_size==rate['history_bytes']
        assert (streams/'history.decoded.npz').is_file()
        for row in rate['joint']:
            size=sum((streams/f'{name}_b{row["bits"]}.lvc1').stat().st_size for name in ('clean','correction'))
            header=(streams/f'joint_b{row["bits"]}.header').stat().st_size
            assert size+header==row['bytes']
            assert row['with_preserved_history_bytes']==row['bytes']+rate['history_bytes']
    if args.require_complete:
        assert len({sid for sid,k in cases})==18 and arms_count==432
        allowed={g['sample'] for g in json.loads((E25/'results/gate0_repro.json').read_text()) if g['source']['role']=='historical_development'}
        assert {sid for sid,k in cases}==allowed
    result=dict(complete=len(markers)==36,sample_split_blocks=len(markers),arms=arms_count,rate_streams=stream_count,
                real_file_sizes_verified=True,original_state_history_exact=len(markers),
                original_r1_checks=len(differences),max_original_r1_lpips_difference=max((r['lpips_abs_difference'] for r in differences),default=0),
                max_original_r1_psnr_y_difference=max((r['psnr_y_abs_difference'] for r in differences),default=0),
                original_r1_differences=differences)
    (ROOT/'results/AUDIT.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='original_r1_differences'}))

if __name__=='__main__':main()
