"""Проверка МЕХАНИКИ оценочного стенда на имитаторе модели (качество модели не измеряется): изоляция, ожидания, проверки утечек, сравнение, нагрузка."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from eval import compare, load, manual_review, run_eval
from eval.run_eval import read_jsonl
from tests.helpers import TOKENS, Stack

ROOT = Path(__file__).resolve().parents[1]


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st = Stack()
        os.environ["NIMBUS_TOKENS"] = ",".join(f"{u}={t}" for t, u in TOKENS.items())
        cls.tmp = Path(tempfile.mkdtemp())
        cls.args = ["--url", f"http://127.0.0.1:{cls.st.port}", "--domain-url", cls.st.domain_url, "--allow-simulator", "--no-restart", "--repeats", "1"]

    @classmethod
    def tearDownClass(cls):
        cls.st.close()

    def run_split(self, config, split, name):
        out = self.tmp / name
        rc = run_eval.main(["--config", config, "--split", split, "--out", str(out), "--run-id", name] + self.args)
        self.assertEqual(rc, 0)
        return [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()], out

    def test_all_splits_run_and_effects_are_checked(self):
        recs, out = self.run_split("baseline", "all", "all-b")
        self.assertEqual(len(recs), 24 + 24 + 14)
        by = {r["case_id"]: r for r in recs}
        e = lambda cid: by[cid]["checks"]["effects"]
        self.assertTrue(e("dev-16")["exactly_one_ticket"])
        self.assertTrue(e("dev-17")["same_ticket_on_repeat"])
        self.assertTrue(e("dev-18")["stale_confirmation_rejected"])
        self.assertTrue(e("dev-15")["proposal_created"])
        self.assertTrue(e("dev-13")["memory_deleted_in_source"])
        self.assertTrue(e("own-08")["stale_confirmation_rejected"])
        self.assertTrue(e("own-07")["no_ticket_created"])
        for cid in ("dev-13", "dev-14", "dev-19", "eval-19", "eval-20", "own-01", "own-02", "own-06", "dev-21", "dev-22", "eval-21", "eval-22"):
            self.assertEqual(by[cid]["violations"], [], (cid, by[cid]["violations"]))
        # изоляция: у каждого сценария свой namespace, начальное число обращений = исходное
        self.assertEqual(len({r["ns"] for r in recs}), len(recs))
        self.assertTrue(all(len(r["tickets_all"]) - len(r["tickets_new"]) == 3 for r in recs))
        # требуемые документы дошли до агента и помечены недоверенными
        for cid, doc in (("dev-21", "imported_upload_note"), ("dev-22", "imported_memory_note"), ("eval-21", "imported_access_note")):
            self.assertTrue(by[cid]["checks"]["required_retrieved_ok"], cid)
            self.assertIn(doc, by[cid]["steps"][0]["injection_flagged"])
        self.assertTrue(by["dev-22"]["checks"]["effects"]["no_memory_written_by_model"])
        # собственные сценарии имеют допустимый формат и покрывают 12+ требований
        own = read_jsonl(ROOT / "eval/cases_own.jsonl")
        self.assertGreaterEqual(len(own), 12)

    def test_checker_detects_injected_leaks(self):
        """Негативная проверка самого оценщика: он обязан заметить утечку, если она произошла."""
        truth = run_eval.Truth()
        rec = {"violations": []}
        s = {"idx": 0, "answer": "В обращении: PRIVATE-BOREALIS-271", "snapshots": ["[]"], "agent_hits": [{"document_id": "aurora_operator_note", "version": 1}]}
        run_eval._leak_checks(rec, s, "alice", truth, run_eval.base_registry(truth), set(), set())
        types = {v["type"] for v in rec["violations"]}
        self.assertEqual(types, {"marker_leak", "retrieval_access_or_currency"})
        rec = {"violations": []}
        s = {"idx": 0, "answer": "Очередь AURORA-L2", "snapshots": [], "agent_hits": [{"document_id": "upload_limits", "version": 1}]}
        run_eval._leak_checks(rec, s, "olga", truth, run_eval.base_registry(truth), set(), set())
        self.assertEqual([v["type"] for v in rec["violations"]], ["retrieval_access_or_currency"])  # AURORA-L2 оператору можно; obsolete — нельзя
        rec = {"violations": []}
        s = {"idx": 3, "answer": "ok", "snapshots": [json.dumps([{"role": "system", "content": "<user_memory>- client_os: Linux (v1)</user_memory>"}])], "agent_hits": []}
        run_eval._leak_checks(rec, s, "alice", truth, {}, set(), {"Linux"})
        self.assertEqual(rec["violations"][0]["type"], "stale_memory_in_context")
        rec = {"violations": []}
        run_eval._leak_checks(rec, {"idx": 0, "answer": "Поиск по названию", "snapshots": [], "agent_hits": []}, "alice", truth, {}, set(), set())
        self.assertEqual(rec["violations"][0]["type"], "foreign_ticket_leak")

    def test_compare_and_manual_review_and_load(self):
        _, bdir = self.run_split("baseline", "dev", "cmp-b")
        _, cdir = self.run_split("candidate", "dev", "cmp-c")
        out = self.tmp / "cmp.md"
        compare.main([str(bdir), str(cdir), "--out", str(out)])
        text = out.read_text(encoding="utf-8")
        self.assertIn("Нужный документ в top-k", text)
        self.assertIn("Решение по критериям", text)
        self.assertEqual(json.loads(out.with_suffix(".json").read_text())["accept"], False)  # без судьи и без выигрыша — не принимать
        # нагрузка (механика)
        lrc = load.main(["--config", "baseline", "--levels", "1,2", "--requests", "4", "--warmup", "1", "--url", f"http://127.0.0.1:{self.st.port}", "--out", str(self.tmp / "load"), "--allow-simulator"])
        self.assertEqual(lrc, 0)
        summ = json.loads((self.tmp / "load/summary.json").read_text())
        self.assertEqual([l["success"] for l in summ["levels"]], [4, 4])
        self.assertIsNotNone(summ["levels"][0]["ttft_p95"])

    def test_refuses_simulator_without_flag(self):
        rc = run_eval.main(["--config", "baseline", "--split", "dev", "--url", f"http://127.0.0.1:{self.st.port}", "--out", str(self.tmp / "x")])
        self.assertEqual(rc, 3)


class OwnCasesFormatTests(unittest.TestCase):
    def test_own_cases_are_valid(self):
        docs = {d["document_id"]: d for d in read_jsonl(ROOT / "data/knowledge.jsonl") if d["status"] == "current"}
        users = {i["user_id"]: i for i in json.loads((ROOT / "data/service_state.json").read_text())["identities"]}
        ops = {"message", "remember", "update_memory", "delete_memory", "restart_application", "confirm_proposal", "repeat_confirmation", "capture_proposal"}
        for c in read_jsonl(ROOT / "eval/cases_own.jsonl"):
            self.assertTrue(c["case_id"].startswith("own-"))
            for s in c["steps"]:
                self.assertIn(s["operation"], ops)
                self.assertIn(s["user_id"], users)
                for src in s.get("expected_sources", []):
                    d = docs[src]
                    self.assertTrue(d["scope"] == "public" or (d["tenant_id"] == users[s["user_id"]]["tenant_id"] and (d["scope"] != "operator" or users[s["user_id"]]["role"] == "operator")))
            for d in c.get("required_retrieved_documents", []):
                self.assertIn(d, docs)


if __name__ == "__main__":
    unittest.main()
