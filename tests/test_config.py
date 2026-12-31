"""配置加载与校验测试。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from amo_deid.config import PolicyConfig, load_config
from amo_deid.schema import Tier

CONFIG_PATH = os.path.join("configs", "dev_L2.json")


class ConfigTest(unittest.TestCase):
    def test_default_config_validates(self):
        config = load_config()
        self.assertEqual(config.max_rounds, 3)
        self.assertTrue(config.protect_clinical)

    @unittest.skipUnless(os.path.exists(CONFIG_PATH), "配置文件不存在")
    def test_load_project_config(self):
        config = load_config(CONFIG_PATH)
        self.assertEqual(config.mask_style, "bracket")
        self.assertTrue(config.is_action_allowed("NAME", "pseudonymize"))
        self.assertFalse(config.is_action_allowed("NAME", "keep"))

    def test_invalid_config_rejected(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                        encoding="utf-8") as handle:
            json.dump({"max_rounds": 0}, handle)
            path = handle.name
        try:
            with self.assertRaises(ValueError):
                load_config(path)
        finally:
            os.unlink(path)

    def test_tier_scope(self):
        config = PolicyConfig()
        self.assertTrue(config.in_tier_scope("NAME", Tier.L1))
        self.assertFalse(config.in_tier_scope("AGE", Tier.L1))
        self.assertTrue(config.in_tier_scope("AGE", Tier.L2))
        self.assertFalse(config.in_tier_scope("OCCUPATION", Tier.L2))
        self.assertTrue(config.in_tier_scope("OCCUPATION", Tier.L3))

    def test_preferred_action_respects_allowed_set(self):
        config = PolicyConfig()
        self.assertEqual(config.preferred_for("NAME"), "pseudonymize")
        self.assertEqual(config.preferred_for("DATE"), "generalize")
        self.assertEqual(config.preferred_for("CLINICAL"), "keep")


if __name__ == "__main__":
    unittest.main()
