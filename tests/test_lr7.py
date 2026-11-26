import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lr7"))

from fusion import fuse_dataset, union_nms_dataset
from metrics import average_precision, cache_matches, map_from_cache, paired_bootstrap
from spatial_factor import apply_factor, distance_to_context, load_spatial
from analyze import mcnemar_image_presence


class Lab7Checks(unittest.TestCase):
    def setUp(self):
        self.truth = {"1": [{"box": [0, 0, 10, 10], "label": 1}],
                      "2": [{"box": [20, 20, 30, 30], "label": 1}]}
        self.first = [{"image_id": "1", "boxes": [[0, 0, 10, 10]],
                       "scores": [.9], "labels": [1]},
                      {"image_id": "2", "boxes": [], "scores": [], "labels": []}]
        self.second = [{"image_id": "1", "boxes": [[1, 1, 11, 11]],
                        "scores": [.8], "labels": [1]},
                       {"image_id": "2", "boxes": [[20, 20, 30, 30]],
                        "scores": [.7], "labels": [1]}]

    def test_wbf_respects_singleton_penalty_and_nms(self):
        fused, features = fuse_dataset([self.first, self.second], [0.5, 0.5])
        self.assertEqual([len(p["scores"]) for p in fused], [1, 1])
        self.assertAlmostEqual(fused[0]["scores"][0], .85)
        self.assertAlmostEqual(fused[1]["scores"][0], .35)
        self.assertEqual(features["2"][0], [0.0, .7])
        self.assertEqual([len(p["scores"]) for p in union_nms_dataset([self.first, self.second])], [1, 1])

    def test_ap_cache_and_paired_bootstrap(self):
        self.assertAlmostEqual(average_precision(self.first, self.truth), 51 / 101)
        self.assertAlmostEqual(average_precision(self.second, self.truth), 1.0)
        _, cache_a = cache_matches(self.second, self.truth)
        _, cache_b = cache_matches(self.first, self.truth)
        self.assertGreater(map_from_cache(cache_a), map_from_cache(cache_b))
        result = paired_bootstrap(cache_a, cache_b, n=50, seed=2, metric="ap50")
        self.assertGreater(result["delta"], 0)
        self.assertEqual(result["unit"], "image")

    def test_spatial_distance_and_score(self):
        annotation = {"roads": [[[0, 0], [10, 0]]], "buildings": []}
        self.assertAlmostEqual(distance_to_context([4, 8, 6, 12], annotation), 10)
        weighted = apply_factor(self.first, {"1": annotation, "2": annotation},
                                {"1": (100, 100), "2": (100, 100)}, weight=.5)
        product = apply_factor(self.first, {"1": annotation, "2": annotation},
                               {"1": (100, 100), "2": (100, 100)}, mode="product")
        self.assertTrue(0 <= weighted[0]["scores"][0] <= 1)
        self.assertTrue(0 <= product[0]["scores"][0] <= 1)

    def test_mcnemar_uses_paired_image_outcome(self):
        a = [{"image_id": "a", "scores": [.8]}, {"image_id": "b", "scores": []},
             {"image_id": "c", "scores": [.8]}]
        b = [{"image_id": "a", "scores": []}, {"image_id": "b", "scores": [.8]},
             {"image_id": "c", "scores": [.8]}]
        truths = {"a": [{"box": [0, 0, 1, 1]}],
                  "b": [{"box": [0, 0, 1, 1]}],
                  "c": [{"box": [0, 0, 1, 1]}]}
        result = mcnemar_image_presence(a, b, truths, .5, .5)
        self.assertEqual(result["combined_only"], 1)
        self.assertEqual(result["baseline_only"], 1)
        self.assertEqual(result["p_exact"], 1.0)


if __name__ == "__main__":
    unittest.main()
