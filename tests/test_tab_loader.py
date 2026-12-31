import copy
import json
import os
import tempfile
import unittest

from amo_deid.config import PolicyConfig
from amo_deid.schema import Tier
from amo_deid.tab_loader import (TAB_IDENTIFIER_TYPES, TabTypeMapper,
                                 get_type_mapper, load_tab, map_tab_entity,
                                 summarize, validate_tab_file)

DEV_PATH = os.path.join("data", "TAB_repo", "echr_dev.json")
TYPE_MAP_PATH = os.path.join("configs", "tab_type_map_v1.json")


@unittest.skipUnless(os.path.exists(DEV_PATH), "TAB dev 文件不存在")
class TabLoaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load_tab(DEV_PATH)
        with open(DEV_PATH, "r", encoding="utf-8") as handle:
            raw_docs = json.load(handle)
        cls.raw_by_id = {doc["doc_id"]: doc for doc in raw_docs}
        cls.summary = summarize(cls.docs)

    def test_counts_match_field_audit(self):
        summary = self.summary
        self.assertEqual(summary["n_docs"], 127)
        self.assertEqual(summary["mentions"], 29435)
        self.assertEqual(summary["documents_by_split"], {"dev": 127})
        self.assertEqual(summary["multi_annotator_docs"], 102)
        self.assertEqual(summary["entity_type_counts"], {
            "CODE": 2525, "ORG": 6462, "DEM": 1851, "PERSON": 4679,
            "DATETIME": 9793, "LOC": 1961, "QUANTITY": 748, "MISC": 1416})
        self.assertEqual(summary["identifier_type_counts"], {
            "DIRECT": 1450, "QUASI": 18823, "NO_MASK": 9162})
        self.assertEqual(summary["unmapped_types"], {
            "MISC": 1416, "QUANTITY": 748})
        self.assertEqual(summary["docs_with_protected_person"], 127)
        self.assertEqual(summary["protected_person_task_meta_mismatch"], 0)

    def test_every_mention_preserves_raw_fields_and_offsets(self):
        for doc in self.docs:
            raw = self.raw_by_id[doc["doc_id"]]
            self.assertEqual(doc["task"], raw["task"])
            self.assertEqual(doc["meta"], raw["meta"])
            self.assertEqual(doc["quality_checked"], raw["quality_checked"])
            self.assertEqual(set(doc["annotations"].keys()),
                             set(raw["annotations"].keys()))
            total = 0
            for annotator, ann in raw["annotations"].items():
                raw_mentions = ann["entity_mentions"]
                normalized = doc["annotations"][annotator]["entity_mentions"]
                self.assertEqual(len(normalized), len(raw_mentions))
                for raw_m, norm_m in zip(raw_mentions, normalized):
                    total += 1
                    for key, value in raw_m.items():
                        self.assertIn(key, norm_m)
                        self.assertEqual(norm_m[key], value,
                                         "原始字段值被修改：{}".format(key))
                    text = doc["text"]
                    self.assertEqual(
                        text[norm_m["start_offset"]:norm_m["end_offset"]],
                        norm_m["span_text"])
                    self.assertIn(norm_m["identifier_type"],
                                  TAB_IDENTIFIER_TYPES)
                    self.assertEqual(
                        norm_m["mask_required"],
                        norm_m["identifier_type"] in ("DIRECT", "QUASI"))
                    self.assertEqual(
                        norm_m["is_direct"],
                        norm_m["identifier_type"] == "DIRECT")
            self.assertEqual(total, len(doc["mentions"]))
            self.assertEqual(total, sum(doc["identifier_type_counts"].values()))

    def test_mask_requirement_from_annotation_not_semantic_type(self):
        # 同一语义类型同时出现 DIRECT / QUASI / NO_MASK，且 mask_required 随标注变化
        by_type = self.summary["identifier_type_by_entity_type"]
        for entity_type in ("PERSON", "ORG", "LOC", "DEM", "DATETIME", "CODE"):
            self.assertIn(entity_type, by_type)
            self.assertGreaterEqual(len(by_type[entity_type]), 2,
                                    entity_type)
        person = by_type["PERSON"]
        self.assertIn("DIRECT", person)
        self.assertIn("QUASI", person)
        self.assertIn("NO_MASK", person)
        sample = []
        for doc in self.docs:
            for mention in doc["mentions"]:
                if mention["entity_type"] == "PERSON" and \
                        len(sample) < 2000:
                    sample.append(mention)
        self.assertTrue(any(m["identifier_type"] == "DIRECT" and
                            m["mask_required"] for m in sample))
        self.assertTrue(any(m["identifier_type"] == "QUASI" and
                            m["mask_required"] for m in sample))
        self.assertTrue(any(m["identifier_type"] == "NO_MASK" and
                            not m["mask_required"] for m in sample))

    def test_org_never_hospital_and_dem_subclasses(self):
        self.assertEqual(
            map_tab_entity("ORG", "Republic of Turkey", "NO_MASK")[
                "internal_type"], "ORGANIZATION")
        self.assertEqual(
            map_tab_entity("ORG", "Ministry of Justice", "QUASI")[
                "internal_type"], "ORGANIZATION")
        self.assertEqual(
            map_tab_entity("DEM", "40 years old", "QUASI"), {
                "raw_type": "DEM", "identifier_type": "QUASI",
                "mask_required": True, "is_direct": False,
                "internal_type": "AGE", "mapping_status": "mapped",
                "dem_subtype": "AGE",
                "mapping_note": "dem_subtype:AGE"})
        self.assertEqual(
            map_tab_entity("DEM", "journalist", "QUASI")["internal_type"],
            "OCCUPATION")
        self.assertEqual(
            map_tab_entity("DEM", "Polish", "QUASI")["internal_type"],
            "DEMOGRAPHIC")
        self.assertEqual(
            map_tab_entity("DEM", "lymphatic drainage", "QUASI")[
                "dem_subtype"], "HEALTH_OR_PHYSICAL")
        self.assertEqual(
            map_tab_entity("DEM", "brother", "QUASI")["dem_subtype"],
            "FAMILY_OR_SOCIAL_ROLE")
        self.assertEqual(
            map_tab_entity("DEM", "unexpected phrase here", "QUASI")[
                "dem_subtype"], "OTHER_DEMOGRAPHIC")

        seen_internal = set()
        seen_subtypes = set()
        for doc in self.docs:
            for mention in doc["mentions"]:
                if mention["entity_type"] == "ORG":
                    self.assertEqual(mention["internal_type"], "ORGANIZATION")
                    self.assertNotEqual(mention["internal_type"], "HOSPITAL")
                if mention["entity_type"] == "DEM":
                    self.assertIsNotNone(mention["dem_subtype"])
                    self.assertIn(mention["internal_type"],
                                  {"AGE", "OCCUPATION", "DEMOGRAPHIC"})
                    seen_internal.add(mention["internal_type"])
                    seen_subtypes.add(mention["dem_subtype"])
        # 不是统一映射：DEM 至少覆盖三种内部类型与多种子类
        self.assertEqual(seen_internal, {"AGE", "OCCUPATION", "DEMOGRAPHIC"})
        self.assertGreaterEqual(len(seen_subtypes), 4)

        config = PolicyConfig()
        self.assertEqual(config.risk_class_of("ORGANIZATION"), "quasi")
        self.assertEqual(config.risk_class_of("DEMOGRAPHIC"), "quasi")
        self.assertTrue(config.in_tier_scope("ORGANIZATION", Tier.L2))
        self.assertTrue(config.in_tier_scope("DEMOGRAPHIC", Tier.L2))

    def test_unmapped_types_explicit_and_preserved(self):
        docs_with_misc = 0
        for doc in self.docs:
            has_unmapped = any(
                m["mapping_status"] == "unmapped" for m in doc["mentions"])
            if has_unmapped:
                docs_with_misc += 1
                self.assertTrue(doc["unmapped_types"])
                self.assertGreater(doc["unmapped_mention_count"], 0)
                for unmapped_type in doc["unmapped_types"]:
                    self.assertIn(unmapped_type, {"MISC", "QUANTITY"})
            unmapped_mentions = [
                m for m in doc["mentions"]
                if m["mapping_status"] == "unmapped"]
            self.assertEqual(len(unmapped_mentions),
                             doc["unmapped_mention_count"])
            for mention in unmapped_mentions:
                self.assertIsNone(mention["internal_type"])
                self.assertIn(mention["entity_type"],
                              {"MISC", "QUANTITY"})
        self.assertEqual(docs_with_misc, 117)
        self.assertEqual(self.summary["unmapped_types"],
                         {"MISC": 1416, "QUANTITY": 748})
        unmapped_by_id = self.summary["unmapped_by_identifier_type"]
        self.assertGreater(unmapped_by_id["MISC"].get("QUASI", 0), 0)
        self.assertGreater(unmapped_by_id["QUANTITY"].get("QUASI", 0), 0)

    def test_coreference_confidential_and_protected_person_preserved(self):
        self.assertGreater(self.summary["mentions_with_related_mentions"], 0)
        self.assertGreater(self.summary["coreference_edges"], 0)
        statuses = self.summary["confidential_status_counts"]
        for required in ("HEALTH", "ETHNIC", "POLITICS", "BELIEF", "SEX",
                         "NOT_CONFIDENTIAL"):
            self.assertGreater(statuses.get(required, 0), 0, required)
        coref_docs = 0
        for doc in self.docs:
            mention_ids = {m["entity_mention_id"] for m in doc["mentions"]}
            for edge in doc["coreference_edges"]:
                coref_docs += 1
                self.assertIn(edge["entity_mention_id"], mention_ids)
            protected = doc["protected_person"]
            self.assertTrue(protected["from_task"])
            self.assertTrue(protected["from_meta_applicant"])
            self.assertTrue(protected["match"])
        self.assertGreater(coref_docs, 0)
        first = self.docs[0]
        self.assertEqual(first["protected_person"]["from_meta_applicant"],
                         "Cengiz Polat")
        self.assertIn("Cengiz Polat", first["task"])
        self.assertIsInstance(first["quality_checked"], list)

    def test_validation_and_invalid_inputs(self):
        audit = validate_tab_file(DEV_PATH)
        self.assertEqual(audit["n_docs"], 127)
        self.assertEqual(audit["n_mentions"], 29435)
        self.assertEqual(audit["problems"], {})
        self.assertEqual(audit["entity_type_counts"]["ORG"], 6462)

        with self.assertRaises(ValueError):
            map_tab_entity("PERSON", "John", "INVALID")
        self.assertEqual(
            map_tab_entity("NEW_UNKNOWN_TYPE", "x", "QUASI")[
                "mapping_status"], "unmapped")
        with open(TYPE_MAP_PATH, "r", encoding="utf-8") as handle:
            spec = json.load(handle)
        bad = copy.deepcopy(spec)
        bad["entity_type_rules"]["ORG"]["internal_type"] = "HOSPITAL"
        with self.assertRaises(ValueError):
            TabTypeMapper(bad)
        bad2 = copy.deepcopy(spec)
        bad2["entity_type_rules"]["ORG"]["internal_type"] = "ORGANIZATION"
        bad2["entity_type_rules"]["ORG"]["pattern_rules"] = [
            {"internal_type": "HOSPITAL", "regex": "x"}]
        with self.assertRaises(ValueError):
            TabTypeMapper(bad2)
        self.assertEqual(get_type_mapper().version, "tab-type-map-v1")

        # 偏移与 span_text 不一致的文档必须报错，不得静默接受
        raw = copy.deepcopy(self.raw_by_id[self.docs[0]["doc_id"]])
        first_ann = next(iter(raw["annotations"].values()))
        first_ann["entity_mentions"][0]["span_text"] = "corrupted"
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8")
        try:
            json.dump([raw], handle, ensure_ascii=False)
        finally:
            handle.close()
        try:
            with self.assertRaises(ValueError):
                load_tab(handle.name)
        finally:
            os.unlink(handle.name)

    def test_source_file_untouched_after_load(self):
        with open(DEV_PATH, "rb") as handle:
            before = handle.read()
        load_tab(DEV_PATH, limit=3)
        with open(DEV_PATH, "rb") as handle:
            after = handle.read()
        self.assertEqual(before, after)

    def test_doc_ids_filter_and_missing_id_error(self):
        first_id = self.docs[0]["doc_id"]
        subset = load_tab(DEV_PATH, doc_ids=[first_id])
        self.assertEqual([doc["doc_id"] for doc in subset], [first_id])
        with self.assertRaises(ValueError):
            load_tab(DEV_PATH, doc_ids=["not-a-doc-id"])


if __name__ == "__main__":
    unittest.main()
