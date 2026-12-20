"""Regression checks for proposal safety and benchmark coverage."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from measure_metal import checked
from surface_boxes import peaks, refine


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((32,32), np.float32)
        self.m[12:18,12:18] = 5
        self.box = [.23,.23,.70,.70]

    def test_tighten_one_isolated_peak(self):
        result = refine(self.box, self.m)
        np.testing.assert_allclose(result,[12/32,12/32,18/32,18/32],atol=.02)
        self.assertEqual(refine(result,self.m),result)

    def test_keep_ambiguous_or_unrelated_boxes(self):
        outside = [0,0,.2,.2]
        self.assertEqual(refine(outside,self.m),outside)
        self.m[8:10,8:10] = 5
        self.assertEqual(refine(self.box,self.m),self.box)

    def test_flat_map_has_no_candidates(self):
        self.assertEqual(peaks(np.zeros_like(self.m)),[])

    def test_reject_incomplete_duplicate_or_failed_predictions(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'pred.jsonl'
            for rows in [[],[dict(id='a',boxes=[])]*2,[dict(id='a',boxes=[],error='timeout')]]:
                p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                with self.assertRaises(AssertionError):
                    checked(p,{'a'})


if __name__=='__main__':
    unittest.main()
