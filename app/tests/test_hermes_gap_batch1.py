import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "app" / "scripts"))

from scripts.skills import SkillStore, parse_skill_md, skill_prompt
from scripts.scheduler import JobStore, next_cron_run, parse_cron
from scripts.mcp_client import MCPStdioClient, MCPClientError, normalize_server_config

FAKE_MCP = '''
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{
            "protocolVersion":"2024-11-05",
            "serverInfo":{"name":"fake","version":"1"}}}), flush=True)
    elif msg.get("method") == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"tools":[
            {"name":"echo","description":"echo text",
             "inputSchema":{"type":"object"}}]}}), flush=True)
    elif msg.get("method") == "tools/call":
        text = msg["params"]["arguments"].get("text","")
        print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{
            "content":[{"type":"text","text":"echo:"+text}],
            "isError":False}}), flush=True)
'''


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SkillStore(Path(self.tmp.name) / "skills")

    def tearDown(self):
        self.tmp.cleanup()

    def test_create_list_slash_and_match(self):
        self.store.create_skill("weekly-report", "寫週報", "## 程序\n1. 整理本週事項",
                                triggers=["週報"])
        skills = self.store.list_skills()
        self.assertEqual([s["name"] for s in skills], ["weekly-report"])
        self.assertTrue(skills[0]["enabled"])
        skill, args = self.store.parse_slash("/weekly-report 本週")
        self.assertEqual(args, "本週")
        self.assertIn("整理本週事項", skill_prompt(skill, args))
        self.assertEqual(self.store.match("幫我寫週報")[0]["name"], "weekly-report")
        self.assertEqual(self.store.match("今天天氣如何"), [])

    def test_update_bumps_version_and_keeps_history(self):
        self.store.create_skill("demo", "d", "第一版程序")
        updated = self.store.update_skill("demo", body="第二版程序")
        self.assertEqual(updated["version"], "2")
        history = Path(self.tmp.name) / "skills" / "demo" / ".history" / "v1.md"
        self.assertIn("第一版程序", history.read_text(encoding="utf-8"))

    def test_disabled_skill_not_invoked_and_delete_needs_confirm(self):
        self.store.create_skill("demo", "d", "程序", triggers=["demo"])
        self.store.set_enabled("demo", False)
        self.assertIsNone(self.store.parse_slash("/demo"))
        self.assertEqual(self.store.match("demo"), [])
        with self.assertRaises(ValueError):
            self.store.delete_skill("demo")
        self.assertTrue(self.store.delete_skill("demo", confirmed=True)["ok"])

    def test_create_from_task_is_disabled_draft(self):
        skill = self.store.create_from_task("fix-model", "修模型", ["檢查檔案", "重新下載"])
        self.assertFalse(skill["enabled"])
        self.assertTrue(skill["draft"])

    def test_invalid_name_rejected(self):
        with self.assertRaises(ValueError):
            parse_skill_md("---\nname: Bad Name\n---\nbody")
        with self.assertRaises(ValueError):
            self.store.create_skill("../evil", "d", "body")


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = JobStore(Path(self.tmp.name) / "scheduler")

    def tearDown(self):
        self.tmp.cleanup()

    def test_cron_next_run_weekday(self):
        # 2026-12-19 is a Saturday; next weekday 09:00 is Monday 12-21.
        after = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
        nxt = next_cron_run("0 9 * * 1-5", after)
        self.assertEqual((nxt.day, nxt.hour, nxt.minute), (21, 9, 0))
        with self.assertRaises(ValueError):
            parse_cron("0 9 * *")
        with self.assertRaises(ValueError):
            parse_cron("99 9 * * *")

    def test_interval_job_due_and_record(self):
        job = self.store.create_job("摘要", "整理今天", interval_minutes=60)
        self.assertEqual(self.store.due_jobs(), [])
        later = datetime.fromisoformat(job["next_run_at"])
        self.assertEqual([j["id"] for j in self.store.due_jobs(later)], [job["id"]])
        recorded = self.store.record_run(job["id"], "ok", "完成", now=later)
        self.assertEqual(recorded["history"][0]["status"], "ok")
        self.assertGreater(recorded["next_run_at"], job["next_run_at"])

    def test_create_validation_and_delete_confirm(self):
        with self.assertRaises(ValueError):
            self.store.create_job("x", "y")
        with self.assertRaises(ValueError):
            self.store.create_job("x", "y", cron="0 9 * * *", interval_minutes=5)
        job = self.store.create_job("x", "y", cron="0 9 * * *")
        with self.assertRaises(ValueError):
            self.store.delete_job(job["id"])
        self.assertTrue(self.store.delete_job(job["id"], confirmed=True)["ok"])


class MCPClientTests(unittest.TestCase):
    def test_stdio_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = Path(tmp) / "fake_mcp.py"
            server.write_text(FAKE_MCP, encoding="utf-8")
            with MCPStdioClient(sys.executable, [str(server)], timeout=10) as client:
                self.assertEqual(client.server_info["name"], "fake")
                tools = client.list_tools()
                self.assertEqual([t["name"] for t in tools], ["echo"])
                result = client.call_tool("echo", {"text": "hi"})
                self.assertTrue(result["ok"])
                self.assertEqual(result["text"], "echo:hi")

    def test_missing_command_and_config_validation(self):
        with self.assertRaises(MCPClientError):
            MCPStdioClient("definitely-not-a-real-command-xyz", timeout=5).start()
        with self.assertRaises(ValueError):
            normalize_server_config({"name": "", "command": "x"})
        entry = normalize_server_config({"name": "fs", "command": "npx", "args": ["-y", "srv"]})
        self.assertEqual(entry["args"], ["-y", "srv"])


class WiringTests(unittest.TestCase):
    def test_bridge_and_ui_wiring(self):
        webview = (ROOT / "app/scripts/kaptia_webview.py").read_text(encoding="utf-8")
        for needle in ("def skills_list", "def scheduler_create", "def mcp_call_tool",
                       "user_confirmed is not True", "parse_slash"):
            self.assertIn(needle, webview)
        ui = (ROOT / "app/ui/web/index.html").read_text(encoding="utf-8")
        for needle in ("skill-list", "job-list", "mcp-list", "loadSkills", "loadJobs",
                       "loadMcpServers", "scheduled_result"):
            self.assertIn(needle, ui)

    def test_website_preview_and_sw(self):
        index = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("技能", index)
        self.assertIn("排程任務", index)
        self.assertIn("MCP 伺服器", index)
        sw = (ROOT / "sw.js").read_text(encoding="utf-8")
        self.assertIn("kaptia-pages-v43", sw)


if __name__ == "__main__":
    unittest.main()
