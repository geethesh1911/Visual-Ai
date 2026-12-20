"""Regression checks for proposal safety and benchmark coverage."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from measure_metal import checked
from surface_boxes import decide, peaks, refine
from local_focus import focus, window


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

    def test_explain_unchanged(self):
        box = [0,0,.5,.5]
        cases = [
            ([], 'no_peak'),
            ([(1, [.6,.6,.8,.8])], 'outside'),
            ([(1, [.3,.3,.6,.6])], 'overlap'),
            ([(1, [.1,.1,.11,.11])], 'too_small'),
            ([(1, [0,0,.48,.48])], 'too_large'),
            ([(1, [.1,.1,.3,.3]), (.72, [.3,.3,.45,.45])], 'multiple')
        ]
        for candidates, reason in cases:
            self.assertEqual(decide(box, candidates), (box, reason))

    def test_global_peak_can_differ_from_selected_candidate(self):
        selected = [.1,.1,.3,.3]
        candidates = [(1, [.6,.6,.8,.8]), (.8, selected)]
        self.assertEqual(decide([0,0,.5,.5], candidates), (selected, 'suggestion'))

    def test_focus_projection_and_fallback(self):
        image = np.zeros((400,800,3), np.uint8)
        start = [.45,.4,.55,.6]
        cache = {}
        self.assertEqual(window(image.shape, start), (300,100,500,300))
        refined = focus(image, start, lambda _: [(1,[.25,.25,.75,.75])], cache)
        np.testing.assert_allclose(refined, [.4375,.375,.5625,.625])
        self.assertEqual(focus(image, start, None, cache), refined)
        self.assertEqual(focus(image, start, lambda _: [], {}), start)
        self.assertIsNone(focus(image, None, None, {}))
        self.assertEqual(window(image.shape, [0,0,.01,.01]), (0,0,112,112))

    def test_reject_incomplete_duplicate_or_failed_predictions(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'pred.jsonl'
            for rows in [[],[dict(id='a',boxes=[])]*2,[dict(id='a',boxes=[],error='timeout')]]:
                p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                with self.assertRaises(AssertionError):
                    checked(p,{'a'})


if __name__=='__main__':
    unittest.main()
