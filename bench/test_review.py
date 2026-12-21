"""Offline regression checks for localization, input grouping and scoring."""

import csv
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from boxes import context_map, contextualize, decide, focus, peaks, proposals, window
from context_review import jobs, main
from score import checked

from model import MODEL, SurfaceNumpy, rgb_input


class ContextTests(unittest.TestCase):
    def test_uniform_features_and_uniform_heatmap(self):
        grid = np.ones((32, 32, 384), "f")
        np.testing.assert_array_equal(context_map(grid), 1)
        image = np.zeros((128, 128, 3), "uint8")
        m = np.zeros((32, 32), "f")
        result = proposals(image, m, contextualize(m, context_map(grid)), None)
        self.assertIsNone(result["result"])

    def test_foreground_can_reach_edge(self):
        grid = np.zeros((32, 32, 384), "f")
        grid[5:-5, 5:-5, 0] = 1
        grid[0, 0, 0] = 1
        c = context_map(grid)
        self.assertAlmostEqual(c[0, 0], 1.0, places=5)
        self.assertEqual(c[-1, -1], 0.0)

    def test_weak_result_skips_extra_crop(self):
        m = np.full((32, 32), -6, "f")
        m[0:3, 0:3] = 4
        m[14:17, 14:17] = 2
        c = np.ones_like(m)
        c[:3, :3] = 0
        image = np.zeros((512, 512, 3), "uint8")
        infer = Mock(return_value=[])
        r = proposals(image, m, contextualize(m, c), infer)
        infer.assert_not_called()
        self.assertGreater(r["result"][0], r["raw"][2])
        m[14:17, 14:17] = 8
        r = proposals(image, m, contextualize(m, c), infer)
        infer.assert_called_once()
        self.assertEqual(r["seed"], r["result"])

    def test_unique_kept_names_and_grouping(self):
        triage = [dict(path=n, decision="keep") for n in ["a.png", "b.png", "1/c.png", "2/c.png"]]
        triage.append(dict(path="d.png", decision="junk"))
        boxes = [
            dict(image_name=n, box_info="boxes", x0=0, y0=0, x1=x, y1=1)
            for n, x in [
                ("A.png", 1),
                ("a.png", 1),
                ("a.png", 0.5),
                ("b.png", 2),
                ("c.png", 1),
                ("d.png", 1),
            ]
        ]
        paired = list(jobs(triage, boxes, False))
        self.assertEqual(paired, [(Path("a.png"), [[0, 0, 1, 1], [0, 0, 0.5, 1]])])
        self.assertEqual(list(jobs(triage, boxes, True)), paired + [(Path("b.png"), [])])


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((32, 32), np.float32)
        self.m[12:18, 12:18] = 5
        self.box = [0.23, 0.23, 0.70, 0.70]

    def test_tighten_one_isolated_peak(self):
        result = decide(self.box, peaks(self.m))[0]
        np.testing.assert_allclose(result, [12 / 32, 12 / 32, 18 / 32, 18 / 32], atol=0.02)
        self.assertEqual(decide(result, peaks(self.m))[0], result)

    def test_keep_ambiguous_or_unrelated_boxes(self):
        outside = [0, 0, 0.2, 0.2]
        self.assertEqual(decide(outside, peaks(self.m))[0], outside)
        self.m[8:10, 8:10] = 5
        self.assertEqual(decide(self.box, peaks(self.m))[0], self.box)

    def test_flat_map_has_no_candidates(self):
        self.assertEqual(peaks(np.zeros_like(self.m)), [])

    def test_explain_unchanged(self):
        box = [0, 0, 0.5, 0.5]
        cases = [
            ([], "no_peak"),
            ([(1, [0.6, 0.6, 0.8, 0.8])], "outside"),
            ([(1, [0.3, 0.3, 0.6, 0.6])], "overlap"),
            ([(1, [0.1, 0.1, 0.11, 0.11])], "too_small"),
            ([(1, [0, 0, 0.48, 0.48])], "too_large"),
            ([(1, [0.1, 0.1, 0.3, 0.3]), (0.72, [0.3, 0.3, 0.45, 0.45])], "multiple"),
        ]
        for candidates, reason in cases:
            self.assertEqual(decide(box, candidates), (box, reason))

    def test_global_peak_can_differ_from_selected_candidate(self):
        selected = [0.1, 0.1, 0.3, 0.3]
        candidates = [(1, [0.6, 0.6, 0.8, 0.8]), (0.8, selected)]
        self.assertEqual(decide([0, 0, 0.5, 0.5], candidates), (selected, "suggestion"))

    def test_focus_projection_and_fallback(self):
        image = np.zeros((400, 800, 3), np.uint8)
        start = [0.45, 0.4, 0.55, 0.6]
        cache = {}
        self.assertEqual(window(image.shape, start), (300, 100, 500, 300))
        refined = focus(image, start, lambda _: [(1, [0.25, 0.25, 0.75, 0.75])], cache)
        np.testing.assert_allclose(refined, [0.4375, 0.375, 0.5625, 0.625])
        self.assertEqual(focus(image, start, None, cache), refined)
        self.assertEqual(focus(image, start, lambda _: [], {}), start)
        self.assertIsNone(focus(image, None, None, {}))
        self.assertEqual(window(image.shape, [0, 0, 0.01, 0.01]), (0, 0, 112, 112))

    def test_reject_incomplete_duplicate_or_failed_predictions(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "pred.jsonl"
            for rows in [[], [dict(id="a", boxes=[])] * 2, [dict(id="a", boxes=[], error="timeout")]]:
                p.write_text("".join(json.dumps(r) + "\n" for r in rows))
                with self.assertRaises(ValueError):
                    checked(p, {"a"})


class ReviewTests(unittest.TestCase):
    def test_saved_comparison(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "image.png"
            cv2.imencode(".png", np.zeros((32, 32, 3), "uint8"))[1].tofile(str(photo))
            triage = root / "triage.csv"
            with triage.open("w", newline="") as f:
                csv.writer(f).writerows([["path", "decision"], [photo, "keep"]])
            pred = root / "predictions.csv"
            pred.write_text("image_name,box_info,x0,y0,x1,y1\nimage.png,boxes,0,0,.2,.2\n")
            argv = [
                "review",
                "--triage",
                str(triage),
                "--pred",
                str(pred),
                "--out",
                str(root),
                "--focus",
                "--blind",
                "--no-open",
            ]
            with patch.object(sys, "argv", argv), patch("context_review.SurfaceNumpy") as model:
                model.return_value.locate.return_value = dict(
                    raw=[0, 0, 0.2, 0.2], result=[0.6, 0.6, 0.8, 0.8], zoom=False
                )
                main()
                self.assertEqual(model.return_value.locate.call_args.args[1], [[0, 0, 0.2, 0.2]])
            html = next(root.glob("*/compare.html"))
            data = json.loads(html.read_text(encoding="utf8").split("const data=")[1].split(";")[0])
            self.assertTrue(data["blind"])
            self.assertTrue(data["items"][0]["apart"])
            self.assertTrue((html.parent / data["items"][0]["img"]).is_file())

    def test_optional_comparisons_leave_result_unchanged(self):
        m = np.zeros((32, 32), "f")
        m[12:16, 12:16] = 6
        image = np.zeros((512, 512, 3), "uint8")
        infer = Mock(return_value=[])
        base = proposals(image, m, m, infer)
        infer.reset_mock()
        output = proposals(image, m, m, infer, [base["raw"]])
        self.assertEqual(output["result"], base["result"])
        self.assertEqual(output["guided"], [base["raw"]])
        self.assertEqual(output["tightened"], [base["raw"]])
        infer.assert_called_once()

    def test_export_parity(self):
        frame = np.random.default_rng(124).integers(256, size=(448, 448, 3), dtype="uint8")
        rgb = rgb_input(frame)
        result, _ = SurfaceNumpy().predict_context(rgb)
        # Reference values from the original ONNX Runtime CPU export.
        expected = [
            [-8.68406, -6.04963, -5.44613, -6.51740],
            [-9.03039, -7.03076, -5.25140, -7.80934],
            [-7.79369, -7.71914, -7.74323, -7.11858],
            [-7.06724, -6.70180, -7.23278, -6.94935],
        ]
        np.testing.assert_allclose(result[::10, ::10], expected, atol=0.002)
        self.assertEqual(peaks(result)[0][1], [0.375, 0.3203125, 0.50390625, 0.453125])
        try:
            import onnxruntime
        except ImportError:
            return

        reference = onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"]).run(
            None, {"rgb": rgb}
        )[0]
        np.testing.assert_allclose(result, reference, atol=0.002)


if __name__ == "__main__":
    unittest.main()
