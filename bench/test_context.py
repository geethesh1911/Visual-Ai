"""Regression tests for work-PC input handling and spatial weighting."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from context_review import jobs
from part_context import context_map, contextualize, proposals


class ContextTests(unittest.TestCase):
    def test_uniform_features_and_uniform_heatmap(self):
        grid = np.ones((32,32,384), 'f')
        np.testing.assert_array_equal(context_map(grid), 1)
        image = np.zeros((128,128,3), 'uint8')
        m = np.zeros((32,32), 'f')
        result = proposals(image, m, contextualize(m, context_map(grid)), None)
        self.assertIsNone(result['result'])

    def test_foreground_can_reach_edge(self):
        grid = np.zeros((32,32,384), 'f')
        grid[5:-5,5:-5,0] = 1
        grid[0,0,0] = 1
        c = context_map(grid)
        self.assertAlmostEqual(c[0,0], 1., places=5)
        self.assertEqual(c[-1,-1], 0.)

    def test_weak_result_skips_extra_crop(self):
        m = np.full((32,32), -6, 'f')
        m[0:3,0:3] = 4
        m[14:17,14:17] = 2
        c = np.ones_like(m)
        c[:3,:3] = 0
        image = np.zeros((512,512,3), 'uint8')
        infer = Mock(return_value=[])
        r = proposals(image, m, contextualize(m,c), infer)
        infer.assert_not_called()
        self.assertGreater(r['result'][0], r['raw'][2])
        m[14:17,14:17] = 8
        r = proposals(image, m, contextualize(m,c), infer)
        infer.assert_called_once()
        self.assertEqual(r['seed'], r['result'])

    def test_unique_kept_names_and_grouping(self):
        triage = [dict(path=n,decision='keep') for n in ['a.png','b.png','1/c.png','2/c.png']]
        triage.append(dict(path='d.png',decision='junk'))
        boxes = [dict(image_name=n,box_info='boxes',x0=0,y0=0,x1=x,y1=1)
                 for n,x in [('A.png',1),('a.png',1),('a.png',.5),('b.png',2),
                             ('c.png',1),('d.png',1)]]
        paired = list(jobs(triage,boxes,False))
        self.assertEqual(paired, [(Path('a.png'),[[0,0,1,1],[0,0,.5,1]])])
        self.assertEqual(list(jobs(triage,boxes,True)), paired+[(Path('b.png'),[])])


if __name__ == '__main__':
    unittest.main()
