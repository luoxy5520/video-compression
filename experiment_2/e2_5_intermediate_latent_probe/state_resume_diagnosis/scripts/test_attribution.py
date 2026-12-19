"""Closed-form interaction example, independent of Wan dependencies."""
import itertools
import unittest
from attribution import shapley_contrasts

class AttributionTest(unittest.TestCase):
    def test_pair_interaction_is_split_symmetrically(self):
        factors=('state','history','grid');values={}
        for flags in itertools.product((False,True),repeat=3):
            active=frozenset(k for k,b in zip(factors,flags) if b)
            values[active]=(.7+.5*('state' in active)+.2*('history' in active)
                            +.3*('grid' in active)+.4*({'state','history'}<=active))
        result=shapley_contrasts(values,factors)
        for factor,want in zip(factors,(.7,.4,.3)):
            self.assertAlmostEqual(result['contributions'][factor],want)
        self.assertAlmostEqual(sum(result['contributions'].values()),1.4)

if __name__=='__main__':unittest.main()
