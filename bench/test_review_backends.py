"""Run with just the work-PC dependencies. Compare full maps when ORT is present."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from plant_review import logits, session
from surface_boxes import peaks


class BackendTests(unittest.TestCase):
    def test_missing_runtime(self):
        path = SCRIPTS / 'surface.onnx'
        frame = np.random.default_rng(124).integers(256, size=(448,448,3), dtype='uint8')
        with patch.dict(sys.modules, {'onnxruntime': None}):
            result = logits(session(path), frame)
        # Reference values from the original ONNX Runtime CPU export.
        expected = [[-8.68406, -6.04963, -5.44613, -6.51740],
                    [-9.03039, -7.03076, -5.25140, -7.80934],
                    [-7.79369, -7.71914, -7.74323, -7.11858],
                    [-7.06724, -6.70180, -7.23278, -6.94935]]
        np.testing.assert_allclose(result[::10,::10], expected, atol=.002)
        self.assertEqual(peaks(result)[0][1], [.375, .3203125, .50390625, .453125])
        try:
            import onnxruntime
        except ImportError:
            return
        reference = logits(session(path, 'onnx'), frame)
        np.testing.assert_allclose(result, reference, atol=.002)


if __name__ == '__main__':
    unittest.main()
