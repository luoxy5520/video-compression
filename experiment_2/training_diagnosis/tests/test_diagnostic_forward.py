"""Diagnosis math must match the unchanged historical codec and symbol rules."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common import *
class DiagnosticForward(unittest.TestCase):
    def test_training_forward_matches_default(self):
        torch.manual_seed(3);m=Intra('I3').train();x=torch.randn(2,16,60,104)
        torch.manual_seed(4);expected,r=m(x)
        torch.manual_seed(4);got=forward(m,x,'noise')
        self.assertTrue(torch.equal(expected,got['rec']));self.assertAlmostEqual(r.item(),got['rate'].item(),places=5)
    def test_hard_and_ste_forward_same_but_gradients_differ(self):
        torch.manual_seed(3);m=Intra('I3').eval();x=torch.randn(2,16,61,105)
        hard=forward(m,x,'hard');ste=forward(m,x,'ste')
        self.assertTrue(torch.equal(hard['rec'],ste['rec']));self.assertTrue(torch.equal(hard['yh'],ste['yh']))
        self.assertEqual(float((hard['yh']-hard['yh'].round()).abs().max()),0)
        m.zero_grad();ste['dist'].backward();self.assertGreater(sum(p.grad.norm().item() for p in m.ga.parameters()),0)

class ResumeAndTemporal(unittest.TestCase):
    def test_dynamic_cdf_restore(self):
        from diagnostic_codec import Codec
        source=Codec('R3');source.eb._quantized_cdf.resize_(32,40);source.eb._quantized_cdf.fill_(7)
        target=Codec('R3');restore_state(target,source.state_dict())
        self.assertTrue(torch.equal(target.eb._quantized_cdf,source.eb._quantized_cdf))
    def test_integral_mean_changes_cdf_not_canonical_symbols(self):
        import tempfile
        from temporal_entropy_model import Temporal
        for mode in ('TP1','TP2','TP2Z'):
            torch.manual_seed(7);m=Temporal(dict(variant='R3',step=.1,limit=255),mode).eval();m.base.update()
            with torch.no_grad():m.predictor[-1].bias[:32].fill_(1.6)
            x=torch.randn(3,16,12,16)
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'stream';m.compress_video(x,path,'test-model');q,z=m.decompress_video(path,'test-model');fixed=m.fixed_sequence(x)
                self.assertTrue(torch.equal(q,torch.cat([v[0] for v in fixed])))
                self.assertTrue(torch.equal(z,torch.cat([m.base.gs(v[0]) for v in fixed])))
                original=path.read_bytes()
                for bad in (b'',original[:7],original[:-1],original[:-1]+bytes([original[-1]^1])):
                    path.write_bytes(bad)
                    with self.assertRaises(ValueError):m.decompress_video(path,'test-model')

class EscapeSymbols(unittest.TestCase):
    def test_canonical_extreme_symbols_with_integer_cdf_offset(self):
        from diagnostic_codec import Codec
        m=Codec('R3');m.update();q=torch.zeros(1,32,2,2);q[:,:,0,0]=255;q[:,:,1,1]=-255;means=torch.full_like(q,2.);indexes=m.gc.build_indexes(torch.full_like(q,.11));strings=m.gc.compress(q,indexes,means=means);self.assertTrue(torch.equal(m.gc.decompress(strings,indexes,means=means),q))

class IndexLookup(unittest.TestCase):
    def test_exact_scale_boundaries_and_noncontiguous_input(self):
        from diagnostic_codec import Codec
        from index_lookup import bucketize_indexes
        m=Codec('R3');m.update();table=m.gc.scale_table
        values=torch.cat([table,torch.nextafter(table,torch.full_like(table,-float('inf'))),torch.nextafter(table,torch.full_like(table,float('inf'))),torch.tensor([-float('inf'),-1.,0.,.11,1000.,float('inf'),float('nan')])])
        self.assertTrue(torch.equal(m.gc.build_indexes(values),bucketize_indexes(m.gc,values)))
        scales=torch.linspace(.01,500,192).reshape(12,16).t()
        self.assertFalse(scales.is_contiguous());self.assertTrue(torch.equal(m.gc.build_indexes(scales),bucketize_indexes(m.gc,scales)))
    def test_optional_lookup_preserves_complete_stream(self):
        import tempfile
        from temporal_entropy_model import Temporal
        from index_lookup import install_bucketize
        torch.manual_seed(73);m=Temporal(dict(variant='R3',step=.1,limit=255),'TP2').eval();m.base.update();x=torch.randn(3,16,12,16)
        with tempfile.TemporaryDirectory() as d:
            baseline=Path(d)/'baseline';fast=Path(d)/'fast';m.compress_video(x,baseline,'same-model');q,z=m.decompress_video(baseline,'same-model');install_bucketize(m);m.compress_video(x,fast,'same-model');q2,z2=m.decompress_video(fast,'same-model')
            self.assertEqual(baseline.read_bytes(),fast.read_bytes());self.assertTrue(torch.equal(q,q2));self.assertTrue(torch.equal(z,z2))

class QuantizationScale(unittest.TestCase):
    def test_reference_step_one_preserves_old_stream(self):
        import tempfile
        from temporal_entropy_model import Temporal
        torch.manual_seed(81);old=Temporal(dict(variant='R3',step=.1,limit=255),'TP2').eval();old.base.update();new=Temporal(dict(variant='R3',step=.1,limit=255,reference_step=.1),'TP2').eval();restore_state(new,old.state_dict());x=torch.randn(3,16,12,16)
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a';b=Path(d)/'b';old.compress_video(x,a,'same');new.compress_video(x,b,'same');self.assertEqual(a.read_bytes(),b.read_bytes())
    def test_scaled_integer_means_preserve_symbols_and_reconstruction(self):
        import tempfile
        from temporal_entropy_model import Temporal
        torch.manual_seed(82);plain=Temporal(dict(variant='R3',step=.025,limit=255),'TP2').eval();plain.base.update()
        with torch.no_grad():plain.predictor[-1].bias[:32].fill_(400)
        normalized=Temporal(dict(variant='R3',step=.025,limit=255,reference_step=.1),'TP2').eval();restore_state(normalized,plain.state_dict());x=torch.randn(3,16,12,16)
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a';b=Path(d)/'b';plain.compress_video(x,a,'same');normalized.compress_video(x,b,'same');q,z=plain.decompress_video(a,'same');q2,z2=normalized.decompress_video(b,'same');self.assertTrue(torch.equal(q,q2));self.assertTrue(torch.equal(z,z2));self.assertTrue(torch.equal(q,torch.cat([f[0] for f in normalized.fixed_sequence(x)])))

if __name__=='__main__':unittest.main()
