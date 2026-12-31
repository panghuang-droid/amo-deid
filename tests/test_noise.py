"""检测噪声注入测试：确定性、比率、偏移合法、不读取金标准。"""

from __future__ import annotations

import unittest

from amo_deid.detector import Detection
from amo_deid.noise import NoiseConfig, inject_noise

TEXT = ("Anna Novak, MRN-4471203, presented with BP 140/90 and stage 3 "
        "changes; vitamin B12 was continued.")

DETECTIONS = [
    Detection("NAME", "Anna Novak", 0, 10, 0.9),
    Detection("MRN", "MRN-4471203", 12, 23, 0.85),
]


class NoiseTest(unittest.TestCase):
    def test_zero_rates_keep_detections(self):
        result = inject_noise("d1", TEXT, DETECTIONS, NoiseConfig())
        self.assertEqual(result, DETECTIONS)

    def test_full_fn_drops_everything(self):
        result = inject_noise("d1", TEXT, DETECTIONS, NoiseConfig(fn_rate=1.0))
        self.assertEqual(result, [])

    def test_fp_adds_offsets_consistent_with_text(self):
        result = inject_noise("d1", TEXT, DETECTIONS, NoiseConfig(fp_rate=1.0))
        self.assertGreater(len(result), len(DETECTIONS))
        for detection in result:
            self.assertEqual(
                TEXT[detection.start:detection.end], detection.text)

    def test_fp_does_not_overlap_existing(self):
        result = inject_noise("d1", TEXT, DETECTIONS, NoiseConfig(fp_rate=1.0))
        spans = [(d.start, d.end) for d in result]
        spans.sort()
        for (_, end_a), (start_b, _) in zip(spans, spans[1:]):
            self.assertLessEqual(end_a, start_b)

    def test_deterministic(self):
        config = NoiseConfig(fp_rate=0.5, fn_rate=0.5, seed=3)
        first = inject_noise("d1", TEXT, DETECTIONS, config)
        second = inject_noise("d1", TEXT, DETECTIONS, config)
        self.assertEqual(first, second)

    def test_different_seed_may_differ(self):
        config_a = NoiseConfig(fp_rate=0.5, fn_rate=0.5, seed=1)
        config_b = NoiseConfig(fp_rate=0.5, fn_rate=0.5, seed=2)
        a = [(d.start, d.type) for d in inject_noise("d1", TEXT, DETECTIONS,
                                                    config_a)]
        b = [(d.start, d.type) for d in inject_noise("d1", TEXT, DETECTIONS,
                                                    config_b)]
        self.assertNotEqual(a, b)

    def test_invalid_rates_rejected(self):
        with self.assertRaises(ValueError):
            inject_noise("d1", TEXT, DETECTIONS, NoiseConfig(fp_rate=1.5))


if __name__ == "__main__":
    unittest.main()
