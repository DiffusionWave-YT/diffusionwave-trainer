import json
import re
from pathlib import Path
import tempfile
import time
from threading import Event
import unittest
from unittest.mock import patch

from PIL import Image
from tornado.testing import AsyncHTTPTestCase

from trainer_app.server import application
from ideogram46_trainer.web import Trainer, config, pr


class WebTests(AsyncHTTPTestCase):
    def get_app(self):
        self.controller = Trainer()
        return application("secret-for-tests", self.controller)

    def setUp(self):
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for key, name in dict(
            ROOT="", RUNS="runs", LOCAL="configs/local", OUTPUT="output", PROFILES="profiles/ideogram4.6"
        ).items():
            self.enterContext(patch.object(pr, key, self.root / name))
        self.cfg = pr.defaults()
        self.enterContext(patch.object(Trainer, "process", side_effect=AssertionError("no subprocess")))

    def post(self, action, **kwargs):
        response = self.fetch(
            "/api/" + action,
            method="POST",
            body=json.dumps(kwargs),
            headers={"X-DW-Token": "secret-for-tests", "Content-Type": "application/json"},
        )
        self.assertEqual(response.code, 200, response.body)
        return json.loads(response.body)

    def wait(self):
        for _ in range(300):
            status = self.controller.status(0)
            if not status["busy"]:
                return status
            time.sleep(0.01)
        self.fail("Background task did not complete")

    def test_browser_auth_and_relative_assets(self):
        page = self.fetch("/")
        self.assertEqual(page.headers["Cache-Control"], "no-store")
        assets = re.findall(r'(?:src|href)="([^"]+\?rev=[a-f0-9]{16})"', page.body.decode())
        self.assertEqual([a.split("?")[0] for a in assets], ["app.css", "h3.js", "app.js"])
        self.assertNotIn(b"secret-for-tests", page.body)
        for asset in (*assets, "brand/spiral.svg"):
            self.assertEqual(self.fetch("/" + asset).code, 200)
        self.assertEqual(self.fetch("/api/init", method="POST", body="{}").code, 401)
        self.assertEqual(self.post("init")["cfg"], self.cfg)
        self.assertEqual(self.post("status")["job"], "")

    def test_browser_refreshes_cached_assets_when_code_changes(self):
        web = self.root / "web"
        web.mkdir()
        (web / "index.html").write_text('<script src="app.js?rev=__assets__"></script>')
        for name in ("app.js", "app.css", "h3.js"):
            (web / name).write_text("old")
        with patch("trainer_app.server.HERE", self.root):
            before = self.fetch("/").body
            self.assertEqual(self.fetch("/").body, before)
            (web / "app.js").write_text("new")
            self.assertNotEqual(self.fetch("/").body, before)

    def test_browser_session_local_and_jupyter(self):
        headers = {"X-DW-Client": "browser"}
        proxy = {"Host": "notebook.example", "Origin": "https://notebook.example",
                 "X-ProxyContextPath": "/user/test/proxy/7860/"}
        self.assertEqual(self.fetch("/session", method="POST", headers={**headers, **proxy}, body="").code, 401)
        self._app.settings["access"].jupyter = True
        for extra in ({}, {"Host": "localhost:7860", "Origin": "http://localhost:7860"},
                      proxy):
            result = self.fetch("/session", method="POST", headers={**headers, **extra}, body="")
            self.assertEqual(result.code, 200)
            session = json.loads(result.body)["session"]
            self.assertNotEqual(session, "secret-for-tests")
            self.assertEqual(result.headers["Cache-Control"], "no-store")
            status = self.fetch("/api/status", method="POST", body="{}", headers={"X-DW-Token": session})
            self.assertEqual(status.code, 200)
        for invalid in ({}, {**headers, "Sec-Fetch-Site": "cross-site"},
                        {**headers, "Origin": "https://other.example"}, {**headers, "Host": "other.example"}):
            result = self.fetch("/session", method="POST", headers=invalid, body="")
            self.assertIn(result.code, (401, 403))

    def test_remote_invites(self):
        access = self._app.settings["access"]
        access.local = False
        headers = {"X-DW-Client": "browser"}
        def connect(**extra):
            return self.fetch("/session", method="POST", headers={**headers, **extra}, body="")

        self.assertEqual(connect().code, 401)
        self.assertEqual(connect(**{"X-ProxyContextPath": "/proxy/7860"}).code, 401)
        result = connect(**{"X-DW-Token": "secret-for-tests"})
        ticket = json.loads(result.body)["ticket"]
        result = connect(**{"X-DW-Invite": ticket})
        self.assertEqual(result.code, 200)
        cookie = result.headers["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("Secure", cookie)
        self.assertEqual(connect(Cookie=cookie.split(";")[0]).code, 200)
        self.assertEqual(connect(**{"X-DW-Invite": ticket}).code, 401)
        ticket = access.invite()
        access.expires = 0
        self.assertEqual(connect(**{"X-DW-Invite": ticket}).code, 401)

    def test_profile_roundtrip_and_limits(self):
        c = dict(self.cfg, alpha=32, shift=1, rank=32)
        self.post("save", cfg=c, name="demo")
        data = self.post("open", name="demo.toml")
        self.assertIs(type(data["shift"]), float)
        self.assertEqual(data["rank"], 32)
        self.assertEqual(self.post("profiles"), ["demo.toml"])
        for key, value in [
            ("data", "../elsewhere"),
            ("cache", "../cache"),
            ("resume", "dataset/person"),
            ("lr", 0),
            ("blocks", [True]),
            ("include", ["../outside"]),
        ]:
            with self.assertRaises(ValueError):
                config(dict(c, **{key: value}))
        with self.assertRaises(ValueError):
            self.controller.api("save", dict(cfg=c, name="../bad"))
        with self.assertRaises(ValueError):
            self.controller.api("folders", dict(path=".."))
        self.assertFalse(self.controller.busy)

    def test_review_rechecks_and_schedule(self):
        folder = self.root / "dataset" / "person"
        folder.mkdir(parents=True)
        Image.new("RGB", (32, 48)).save(folder / "test.png")
        cfg = dict(self.cfg, include=["person"], steps=50, epochs=True, lora_every=10)
        with patch.object(pr, "validate_models"):
            self.post("review", cfg=cfg)
            self.assertEqual(self.wait()["result"], "issues")
            self.assertEqual(self.post("issues")["count"], 1)
            with self.assertRaises(ValueError):
                self.controller.api("settings", dict(cfg=cfg))
            (folder / "test.txt").write_text("sample")
            self.post("review", cfg=cfg)
            self.assertEqual(self.wait()["result"], "reviewed")
            summary = self.post("summary", cfg=cfg)
            self.assertEqual((summary["count"], summary["steps"], summary["saves"]), (1, 50, 5))
            self.assertEqual(summary["next_file"], "person_epoch_0000000010.safetensors")
            self.assertEqual(summary["directory"], "output/ideogram4.6/person/lora")
            self.assertEqual(summary["next_ema_file"], "")
            averaged = self.post("summary", cfg=dict(cfg, ema=True))
            self.assertEqual(averaged["next_ema_file"], "person_ema_epoch_0000000010.safetensors")
            self.assertEqual(self.post("summary", cfg=dict(cfg, data="dataset/other"))["count"], 0)
            self.assertTrue(self.post("settings", cfg=cfg))
            for action in ("cache", "train", "verify"):
                with self.assertRaises(ValueError):
                    self.controller.api(action, dict(cfg=cfg))
            with patch.object(pr, "validate_cache", return_value=True):
                self.post("cache", cfg=cfg, confirmed=True)
                self.assertEqual(self.wait()["result"], "cached")
                self.assertTrue(self.post("summary", cfg=cfg)["cached"])
            (folder / "test.txt").write_text("different")
            self.post("cache", cfg=cfg, confirmed=True)
            self.assertTrue(self.wait()["error"])
            self.assertFalse(self.post("summary", cfg=cfg)["cached"])

    def test_busy_state_survives_reconnecting(self):
        release = Event()
        with patch.object(Trainer, "execute", side_effect=lambda *a: release.wait(4)):
            try:
                self.post("review", cfg=self.cfg)
                self.assertTrue(self.post("init")["busy"])
                with self.assertRaises(ValueError):
                    self.controller.api("review", dict(cfg=self.cfg))
                self.assertTrue(self.post("control", command="cancel"))
                self.assertTrue(self.controller.cancel.is_set())
            finally:
                release.set()
            self.assertFalse(self.wait()["busy"])

    def test_controls_and_history(self):
        service = self.controller
        service.busy, service.job, service.active = True, "train", self.cfg
        service.control_file = self.root / "control"
        with self.assertRaises(ValueError):
            service.control("invalid")
        service.control("pause")
        self.assertEqual(service.control_file.read_text(), "pause")
        service.paused, service.pending = True, ""
        service.control("continue")
        self.assertFalse(service.paused)
        service.busy = False
        folder = self.root / "runs" / "sample"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        (folder / "metrics.jsonl").write_text('{"step":1,"loss":0.7}\npartial')
        self.assertEqual(self.post("history")[0]["name"], "sample")
        self.assertEqual(self.post("metrics", name="sample"), [dict(step=1, loss=0.7)])


if __name__ == "__main__":
    unittest.main()
