import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "minimal:enable_fonts" if os.name == "nt" else "offscreen"

from importlib.util import find_spec
from PIL import Image

if find_spec("PySide6") is None:
    raise unittest.SkipTest("Optional Qt desktop is not installed")
from PySide6.QtCore import QPoint, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QLineEdit, QListWidget,
                               QScrollArea, QSpinBox, QPushButton)
from trainer_app import launcher
from ideogram46_trainer.gui.i18n import set_language
from ideogram46_trainer.gui import project as pr
from ideogram46_trainer.gui.telemetry import GPU, cpu_percent, parse_gpu
from ideogram46_trainer.gui.widgets import ResourcePanel
from ideogram46_trainer.gui.window import Window, STYLE


class DesktopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        launcher.configure_app(cls.app)
        cls.app.setStyleSheet(STYLE)

    def setUp(self):
        self.enterContext(patch.dict("trainer_app.presets.PRESETS", clear=True))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        local = patch.object(pr, "LOCAL", self.root / "local")
        local.start()
        self.addCleanup(local.stop)
        profiles = patch.object(pr, "PROFILES", self.root / "profiles" / "ideogram4.6")
        profiles.start()
        self.addCleanup(profiles.stop)
        self.addCleanup(set_language, "es")
        self.cfg = pr.defaults()
        self.cfg.update(data=str(self.root / "data"), cache=str(self.root / "cache"),
                        models=str(self.root / "models"))
        for person in ("a", "b"):
            p = self.root / "data" / person
            p.mkdir(parents=True)
            Image.new("RGB", (32, 32 if person == "a" else 48)).save(p / "example.jpg")
            (p / "example.txt").write_text(f"person {person}", encoding="utf-8")
        models = Path(self.cfg["models"])
        models.mkdir()
        for name in (pr.QWEN, pr.VAE):
            (models / name).write_bytes(b"fixture")

    def test_brand_assets_and_application_font(self):
        from PySide6.QtGui import QFontDatabase, QIcon, QImageReader
        from trainer_app.brand import ASSETS, NAME, logo

        self.assertEqual(self.app.applicationName(), NAME)
        self.assertEqual(self.app.font().family(), "Manrope")
        self.assertTrue({"Regular", "SemiBold"}.issubset(QFontDatabase.styles("Manrope")))
        self.assertTrue((ASSETS / "Manrope-LICENCIA-OFL.txt").is_file())
        self.assertEqual(QImageReader(str(ASSETS / "waves.png")).size().toTuple(), (2560, 1440))
        self.assertFalse(logo().pixmap(32, 32).isNull())
        windows_icon = QIcon(str(ASSETS / "diffusionwave.ico"))
        self.assertTrue({16, 32, 48, 256}.issubset(s.width() for s in windows_icon.availableSizes()))

    def test_catalog_opens_only_selected_trainer_and_returns(self):
        with patch.object(launcher, "LOCAL", pr.LOCAL), patch.object(Window, "refresh_gpu") as poll, \
                patch.object(Window, "launch") as launch, patch.object(pr, "defaults", return_value=self.cfg):
            shell = launcher.Launcher()
            self.addCleanup(shell.close)
            shell.show()
            self.assertEqual([m.name for m in launcher.MODELS], ["Ideogram 4.6"])
            self.assertIsNone(shell.trainer)
            self.assertEqual(shell.windowTitle(), launcher.NAME)
            self.assertFalse(shell.centralWidget().findChild(launcher.CatalogCanvas).waves.isNull())
            poll.assert_not_called()
            for lang, title, width, height in ((1, "Open trainer", 1030, 645),
                                               (0, "Abrir entrenador", 3440, 1390)):
                shell.resize(width, height)
                shell.centralWidget().findChild(QComboBox).setCurrentIndex(lang)
                QTest.qWait(25)
                card = shell.centralWidget()
                self.assertEqual(card.findChild(QScrollArea).horizontalScrollBar().maximum(), 0)
                actions = card.findChildren(QPushButton, "primary")
                self.assertEqual(len(actions), 1)
                self.assertEqual(actions[0].text(), title)
                actions[0].click()
                QTest.qWait(25)
                trainer = shell.trainer
                self.assertIsInstance(trainer, Window)
                self.assertEqual(trainer.lang.currentIndex(), lang)
                self.assertEqual(trainer.page, 0)
                self.assertEqual(trainer.brand_title.text(), launcher.NAME)
                self.assertIsNone(shell.centralWidget().findChild(launcher.CatalogCanvas))
                self.assertEqual(trainer.width(), width)
                self.assertTrue(trainer.isVisible())
                back = trainer.toolbar.findChild(QPushButton, "mini")
                self.assertTrue(back.accessibleName())
                trainer.dirty = True
                with patch.object(trainer, "confirm", return_value=False):
                    back.click()
                    self.assertIs(shell.trainer, trainer)
                    self.assertFalse(shell.close())
                trainer.dirty = False
                back.click()
                self.assertIsNone(shell.trainer)
                self.assertFalse(trainer.poll.isActive())
            launch.assert_not_called()

    def test_live_resource_panel(self):
        self.assertIsNone(cpu_percent(None, (50, 100)))
        self.assertIsNone(cpu_percent((50, 100), (50, 100)))
        self.assertEqual(cpu_percent((50, 100), (107, 200)), 43)
        gpu = parse_gpu("NVIDIA GeForce RTX 5090, 32000, 8704, 23040, 86, 59.15\n")
        self.assertEqual(gpu.name, "RTX 5090")
        self.assertEqual(gpu.free, 8.5)
        bar = ResourcePanel(lambda: None)
        bar.display(43, 44, gpu)
        self.assertEqual(bar.device.text(), "RTX 5090")
        self.assertIn("8.5 / 31.2 GiB", bar.memory.text())
        self.assertEqual([label.text() for label, _ in bar.meters.values()],
                         ["86%", "72%", "59°C", "43%", "44%"])
        self.assertEqual([meter.value() for _, meter in bar.meters.values()], [86, 72, 59, 43, 44])
        partial = parse_gpu("RTX 5090, 32000, 8704, N/A, 0, [Not Supported]")
        self.assertEqual(partial.free, 8.5)
        bar.display(None, 50, partial)
        self.assertEqual([label.text() for label, _ in bar.meters.values()],
                         ["0%", "—", "—", "—", "50%"])
        self.assertEqual(parse_gpu("No devices were found"), GPU())
        bar.close()

    def test_sidebar_resources(self):
        with patch.object(Window, "refresh_gpu") as refresh, patch.object(pr, "defaults", return_value=self.cfg):
            win = Window()
            self.addCleanup(win.close)
            win.show()
            for width, height in ((1030, 645), (1150, 735), (1330, 865)):
                win.resize(width, height)
                QTest.qWait(30)
                self.assertEqual(len(win.findChildren(ResourcePanel)), 1)
                self.assertIs(win.resources.parentWidget(), win.sidebar)
                self.assertGreaterEqual(win.resources.y() - win.nav[7].geometry().bottom(), 10)
                self.assertLess(win.resources.geometry().bottom(), win.sidebar.height())
            refresh.reset_mock()
            win.resources.refresh.click()
            refresh.assert_called_once()

    def test_layout_in_both_languages(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(pr, "defaults", return_value=self.cfg), patch.object(pr, "RUNS", self.root):
            win = Window()
            self.addCleanup(win.close)
            win.show()
            win.profile_path = self.root / ("perfil-de-prueba-" * 5 + ".toml")
            win.models_ok = win.validated = win.configured = win.cached = True
            win.items = [{"refs": []}]
            win.checked = 1
            win.groups = {((1024, 1024),): 1}
            for lang in (0, 1):
                win.lang.setCurrentIndex(lang)
                for width, height in ((1030, 645), (1330, 865), (1482, 1060), (1920, 1080), (3440, 1390)):
                    win.resize(width, height)
                    for page in range(len(win.nav)):
                        win.go(page)
                        self.app.processEvents()
                        self.assertEqual(win.page, page)
                        area = win.center.layout().itemAt(0).widget()
                        for tab in area.findChildren(QPushButton, "tab") or [None]:
                            if tab:
                                tab.click()
                            self.app.processEvents()
                            if area.groups and not area.groups[0].monitor:
                                QTest.qWait(15)
                                active, = [group for group in area.groups if group.isVisible()]
                                rows = {}
                                for card in active.cards:
                                    rows[card.y()] = max(rows.get(card.y(), 0), card.y() + card.height())
                                context = (lang, width, page, tab.text() if tab else "")
                                bottom = 0
                                for top in sorted(rows):
                                    gap = active.layout().verticalSpacing() if bottom else 0
                                    self.assertEqual(top - bottom, gap, context)
                                    bottom = rows[top]
                                self.assertEqual(active.height(), bottom, context)
                            self.assertEqual(area.horizontalScrollBar().maximum(), 0, (lang, width, page))
                            self.assertEqual(area.widget().width(), area.viewport().width())
                            for btn in area.findChildren(QPushButton):
                                if btn.isVisible():
                                    self.assertGreaterEqual(btn.width() + 2, btn.sizeHint().width(), btn.text())
                                    self.assertTrue(btn.text() or btn.accessibleName())
                            self.assertLess(win.primary.geometry().bottom(), win.primary.parentWidget().height())
            launch.assert_not_called()

    def test_monitor_reflows_in_place(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch:
            win = Window()
            self.addCleanup(win.close)
            win.show()
            win.target_steps = 10
            win.metrics = [dict(step=1, loss=.5, grad_norm=.1, lr=.0001)]
            win.lines = ["test log"]
            for lang in (0, 1):
                win.lang.setCurrentIndex(lang)
                win.go(6)
                selector = win.center.findChild(QComboBox, "metric")
                selector.setCurrentIndex(1)
                chart, log = win.chart, win.log
                area = win.center.layout().itemAt(0).widget()
                for width, height in ((1030, 645), (1920, 1080), (3440, 1390), (2560, 1080), (1030, 645)):
                    win.resize(width, height)
                    QTest.qWait(25)
                    self.assertIs(win.chart, chart)
                    self.assertIs(win.log, log)
                    self.assertEqual(chart.values, [.0001])
                    self.assertEqual(log.topLevelItem(0).text(0), "test log")
                    self.assertEqual(win.center.width(), width - 226 - 292)
                    self.assertEqual(area.horizontalScrollBar().maximum(), 0)
                    plot, activity = chart.parentWidget(), log.parentWidget()
                    if width >= 2560:
                        self.assertLess(plot.geometry().right(), activity.x())
                        self.assertEqual(plot.height(), activity.height())
                        self.assertGreater(chart.height(), height // 2)
                        self.assertGreater(plot.width(), activity.width())
                    else:
                        self.assertLess(plot.geometry().bottom(), activity.y())
                        self.assertEqual(plot.width(), activity.width())
                    self.assertGreater(activity.geometry().right(), win.center.width() - 70)
                    if width >= 1920:
                        self.assertEqual(area.verticalScrollBar().maximum(), 0)
                        self.assertGreater(chart.height(), 300)
            launch.assert_not_called()

    def test_activity_log_formats_steps_and_filters_events(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(Window, "copy_profile"):
            win = Window()
            self.addCleanup(win.close)
            win.resize(1920, 1080)
            win.show()
            win.go(6)
            win.target_steps = 20
            metric = dict(step=10, loss=.123456789, lr=.0001, grad_norm=.125, seconds=2.,
                          position=35, epoch_size=35, epochs=2, batch=4, microbatch=2, vram=17.25)
            filename = "demo_epoch_0000000001.safetensors"
            win.job = "train"
            try:
                win.record(json.dumps(metric))
                win.record("Checkpoint guardado · paso 10")
                win.record("LoRA · C:\\output\\demo\\" + filename)
            finally:
                win.job = None
            self.app.processEvents()
            self.assertEqual(win.metrics, [metric])
            self.assertEqual(win.chart.values, [metric["loss"]])
            self.assertEqual(win.lines[0], json.dumps(metric))
            log = win.log
            self.assertFalse(log.isHeaderHidden())
            item = log.topLevelItem(0)
            self.assertEqual([item.text(i) for i in range(9)],
                             ["10", "1", "0.12346", "0.0001", "2.00", "2.00", "0.125", "4", "17.25"])
            self.assertIn("Microlote", item.toolTip(0))
            saved = log.topLevelItem(2)
            self.assertTrue(saved.isFirstColumnSpanned())
            self.assertIn(filename, saved.text(0))
            self.assertNotIn("C:", saved.text(0))
            self.assertIn("C:", saved.toolTip(0))
            log.events_only.click()
            self.assertTrue(item.isHidden())
            self.assertFalse(saved.isHidden())
            self.assertTrue(log.isHeaderHidden())
            win.record(json.dumps(dict(metric, step=11, position=39)))
            self.assertTrue(log.topLevelItem(3).isHidden())
            log.events_only.click()
            self.assertEqual(log.topLevelItem(3).text(1), "2")
            self.assertFalse(log.topLevelItem(3).isHidden())
            win.lang.setCurrentIndex(1)
            win.go(6)
            self.assertEqual(win.log.headerItem().text(2), "Loss")
            self.assertIn("Checkpoint saved", win.log.topLevelItem(1).text(0))
            self.assertIn("LoRA saved", win.log.topLevelItem(2).text(0))
            launch.assert_not_called()

    def test_activity_history_scroll_and_limit(self):
        rows = [json.dumps(dict(step=i, loss=.25, grad_norm=1)) for i in range(1, 501)]
        (self.root / "metrics.jsonl").write_text("\n".join(rows), encoding="utf-8")
        (self.root / "config.json").write_text('{"steps":500}', encoding="utf-8")
        with patch.object(Window, "refresh_gpu"):
            win = Window()
            self.addCleanup(win.close)
            win.show()
            win.view_metrics(self.root)
            log = win.log
            bar = log.verticalScrollBar()
            for width, height in ((3440, 1390), (1030, 645)):
                win.resize(width, height)
                QTest.qWait(30)
                self.assertEqual(bar.value(), bar.maximum())
                self.assertEqual(log.isColumnHidden(8), width == 1030)
            self.assertEqual(log.topLevelItem(499).text(0), "500")
            self.assertEqual(log.topLevelItem(499).text(1), "—")
            self.assertTrue(log.events_only.isHidden())
            bar.setValue(10)
            win.record("Warning: test")
            self.app.processEvents()
            self.assertEqual(bar.value(), 10)
            log.scrollToBottom()
            for _ in range(1000):
                win.record("PAUSED")
            self.app.processEvents()
            self.assertEqual(log.topLevelItemCount(), 1000)
            self.assertEqual(log.steps, 0)
            self.assertTrue(log.isHeaderHidden())
            self.assertIn("En pausa", log.topLevelItem(999).text(0))

    def test_form_columns_preserve_controls_on_resize(self):
        with patch.object(Window, "refresh_gpu"), patch.object(pr, "defaults", return_value=self.cfg):
            win = Window()
            self.addCleanup(win.close)
            win.show()
            win.models_ok = win.validated = True
            win.items = [{"refs": []}]
            win.go(5)
            area = win.center.layout().itemAt(0).widget()
            interval = area.findChild(QSpinBox, "lora_every")
            interval.setValue(7)
            win.dirty = False
            interval.setFocus()
            for width, columns in ((1030, 1), (1920, 2), (3440, 4), (1920, 2), (1030, 1)):
                win.resize(width, 900)
                QTest.qWait(25)
                self.assertEqual(len({card.x() for card in area.groups[0].cards}), columns)
                self.assertEqual(area.horizontalScrollBar().maximum(), 0)
                self.assertEqual(win.cfg["lora_every"], 7)
                self.assertFalse(win.dirty)
                self.assertIs(win.focusWidget(), interval)

    def test_output_toggles_and_pause_without_checkpoint(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch:
            win = Window()
            self.addCleanup(win.close)
            self.addCleanup(setattr, win, "dirty", False)
            win.show()
            win.models_ok = win.validated = True
            win.items = [{"refs": []}]
            win.cfg.update(epochs=True, steps=50)
            win.go(5)
            for language, width, height in ((0, 1030, 645), (1, 1920, 1080), (0, 3440, 1390)):
                win.lang.setCurrentIndex(language)
                win.resize(width, height)
                QTest.qWait(30)
                area = win.center.layout().itemAt(0).widget()
                enabled = area.findChild(QCheckBox, "save_checkpoints")
                prune = area.findChild(QCheckBox, "prune_checkpoints")
                keep = area.findChild(QSpinBox, "keep_checkpoints")
                final = area.findChild(QCheckBox, "stage_final")
                every = area.findChild(QCheckBox, "stage_every_save")
                self.assertTrue(enabled.isChecked())
                self.assertFalse(prune.isChecked() or keep.isVisible() or final.isChecked() or every.isVisible())
                prune.click()
                final.click()
                QTest.qWait(30)
                self.assertTrue(keep.isVisible() and every.isVisible())
                self.assertEqual(area.horizontalScrollBar().maximum(), 0)
                for card in area.groups[0].cards:
                    self.assertGreaterEqual(card.height(), card.minimumSizeHint().height())
                keep.setValue(3)
                every.click()
                path = self.root / "output.toml"
                pr.save(path, win.cfg)
                cfg = pr.read(path)
                self.assertEqual(cfg["keep_checkpoints"], 3)
                self.assertTrue(cfg["stage_every_save"] and cfg["prune_checkpoints"])
                enabled.click()
                self.assertFalse(keep.isVisible() or prune.isVisible() or every.isVisible())
                self.assertFalse(win.cfg["prune_checkpoints"] or win.cfg["stage_every_save"])
                self.assertTrue(win.cfg["stage_final"])
                final.click()
                enabled.click()
                win.dirty = False
            win.go(6)
            win.job = "train"
            win.job_checkpoints = False
            try:
                win.record("PAUSED_MEMORY")
                self.assertTrue(win.paused)
                self.assertTrue(win.action_buttons[0].isHidden())
                self.assertEqual(win.action_buttons[2].text(), "Detener")
                self.assertIn("solo en memoria", win.jobtitle.text())
                with patch.object(Window, "confirm", return_value=False) as confirm:
                    win.control("stop")
                    self.assertIn("No podrás reanudar", confirm.call_args.args[1])
                launch.assert_not_called()
            finally:
                win.job = None

    def test_history_new_stage_is_not_exact_resume(self):
        run = self.root / "source"
        cp = run / "checkpoints/step-00000020"
        cp.mkdir(parents=True)
        (run / "config.json").write_text("{}")
        pr.save(run / "profile.toml", self.cfg)
        (cp / "rank-00.pt").touch()
        (cp / "complete.json").write_text(json.dumps(dict(step=20, position=20, epoch_size=10,
            signature=dict(mode="lora", world=1, schema=1, weights="dit", rank=8, alpha=4., optimizer="AdamW-fp32"))))
        with patch.object(Window, "refresh_gpu"), patch.object(pr, "RUNS", self.root):
            win = Window()
            self.addCleanup(win.close)
            win.go(7)
            area = win.center.layout().itemAt(0).widget()
            next(b for b in area.findChildren(QPushButton) if b.text() == "Nueva etapa").click()
            self.assertEqual((win.page, win.cfg["resume"], win.cfg["rank"]), (0, "", 8))
            self.assertEqual(win.cfg["stage_source"], pr.relative(cp))
            area = win.center.layout().itemAt(0).widget()
            keep = next(b for b in area.findChildren(QCheckBox) if b.text() == "Conservar estado del optimizador")
            self.assertFalse(keep.isChecked())
            keep.click()
            self.assertTrue(win.cfg["keep_optimizer"])
            next(b for b in area.findChildren(QPushButton) if b.text() == "Comenzar desde cero").click()
            self.assertFalse(win.cfg["keep_optimizer"] or win.cfg["stage_source"])
            win.dirty = False

    def test_history_distinguishes_optional_validation_from_resume(self):
        from PySide6.QtWidgets import QLabel
        run = self.root / "example"
        run.mkdir()
        (run / "config.json").write_text('{"save_checkpoints":false}', encoding="utf-8")
        with patch.object(Window, "refresh_gpu"), patch.object(pr, "RUNS", self.root), \
                patch.object(pr, "EXPORTS", self.root / "exports"):
            win = Window()
            self.addCleanup(win.close)
            win.show()
            for staged in (False, True):
                if staged:
                    (run / "staging").mkdir()
                    (run / "staging" / "lora-01.safetensors").touch()
                win.go(7)
                self.app.processEvents()
                area = win.center.layout().itemAt(0).widget()
                labels = " ".join(x.text() for x in area.findChildren(QLabel) if x.isVisible())
                self.assertIn("Checkpoints desactivados", labels)
                self.assertEqual("Validación opcional disponible" in labels, staged)
                controls = {b.text(): b for b in area.findChildren(QPushButton)}
                self.assertFalse(controls["Cargar para reanudar"].isEnabled())
                self.assertTrue(controls["Ver métricas"].isEnabled())

    def test_history_keeps_a_visible_selection(self):
        for name in ("uno", "dos"):
            run = self.root / name
            run.mkdir()
            (run / "config.json").write_text("{}", encoding="utf-8")
        with patch.object(Window, "refresh_gpu"), patch.object(pr, "RUNS", self.root):
            win = Window()
            self.addCleanup(win.close)
            win.show()
            win.go(7)
            self.app.processEvents()
            area = win.center.layout().itemAt(0).widget()
            search = area.findChild(QLineEdit)
            listing = area.findChild(QListWidget)
            for name in ("uno", "dos"):
                search.setText(name)
                self.assertEqual(listing.currentItem().text(), name)
            search.setText("sin-coincidencias")
            self.assertEqual(listing.currentRow(), -1)
            self.assertFalse(any(b.isVisible() for b in area.findChildren(QPushButton) if b.text() == "Duplicar perfil"))

    def test_long_confirmation_keeps_cancel_as_default(self):
        with patch.object(Window, "refresh_gpu"):
            win = Window()
            self.addCleanup(win.close)
            win.resize(1030, 645)
            observed = []
            def dismiss():
                dialog = self.app.activeModalWidget()
                try:
                    area = dialog.findChild(QScrollArea)
                    observed.append((area.verticalScrollBar().maximum(), dialog.focusWidget().text()))
                finally:
                    dialog.reject()
            QTimer.singleShot(30, dismiss)
            self.assertFalse(win.confirm("Revisión", "Detalle\n\n" * 40, "Aplicar"))
            self.assertGreater(observed[0][0], 0)
            self.assertEqual(observed[0][1], "Cancelar")

    def test_selection_and_cache(self):
        rows, errors = pr.scan(self.cfg)
        self.assertFalse(errors)
        self.assertEqual(len(rows), 2)
        initial = pr.index_path(self.cfg, rows)
        self.cfg.update(rank=8, seed=5)
        self.assertEqual(initial, pr.index_path(self.cfg, rows))
        self.cfg.update(include=["a"])
        subset, errors = pr.scan(self.cfg)
        self.assertEqual(subset[0]["text"], "person a")
        self.assertEqual(len(subset), 1)
        self.assertNotEqual(initial, pr.index_path(self.cfg, subset))
        cmd = pr.prepare_command(self.cfg, subset)
        self.assertEqual(pr.local_path(cmd[cmd.index("--data")+1]), Path(self.cfg["data"]))
        self.assertIn("--include=a", cmd)
        self.assertEqual(cmd[cmd.index("--reviewed-index")+1], pr.index_path(self.cfg, subset).name)
        self.assertFalse(Path(self.cfg["cache"]).exists())
        self.assertNotIn("lora", cmd)
        self.assertNotIn("--size", cmd)

    def test_folder_selection_is_rechecked_before_encoding(self):
        from types import SimpleNamespace
        from ideogram46_trainer import prepare
        self.cfg.update(include=["a"])
        subset, _ = pr.scan(self.cfg)
        args = SimpleNamespace(data=Path(self.cfg["data"]), models=Path(self.cfg["models"]),
                               include=["a"], reviewed_index=pr.index_path(self.cfg, subset).name)
        with patch.object(prepare, "digest", return_value="stub"):
            index, texts, images = prepare.plan(args)
        self.assertEqual(len(index["examples"]), 1)
        self.assertEqual(list(texts.values()), [("person a", False)])
        self.assertEqual(len(images), 1)
        (args.data / "a" / "example.txt").write_text("updated caption", encoding="utf-8")
        with patch.object(prepare, "digest", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "cambiaron"):
                prepare.plan(args)

    def test_legacy_profiles_keep_only_caption_text(self):
        path = self.root / "previous.toml"
        path.write_text(pr.tomli_w.dumps(dict(self.cfg, trigger="old")), encoding="utf-8")
        profile = pr.read(path)
        self.assertNotIn("trigger", profile)
        rows, _ = pr.scan(profile)
        self.assertEqual([row["text"] for row in rows], ["person a", "person b"])
        pr.save(path, profile)
        self.assertNotIn("trigger", path.read_text(encoding="utf-8"))

    def test_wheel_scrolls_page_instead_of_changing_controls(self):
        with patch.object(Window, "refresh_gpu"), patch.object(pr, "defaults", return_value=self.cfg):
            win = Window()
            self.addCleanup(win.close)
            self.addCleanup(setattr, win, "dirty", False)
            win.resize(1030, 645)
            win.show()
            self.enter_settings(win)
            QTest.qWait(40)
            area = win.center.layout().itemAt(0).widget()
            bar = area.verticalScrollBar()
            self.assertGreater(bar.maximum(), 0)
            def wheel_over(control):
                point = control.mapTo(win, control.rect().center())
                QTest.wheelEvent(win.windowHandle(), point, QPoint(0, -120))
                self.app.processEvents()
                if self.app.platformName() == "minimal":
                    win.close()
                    win.show()
                    self.app.processEvents()

            for cls, key, read in ((QSpinBox, "steps", QSpinBox.value),
                                   (QComboBox, "epochs", QComboBox.currentIndex)):
                control = area.findChild(cls, key)
                for focus in (False, True):
                    bar.setValue(0)
                    (control if focus else win.primary).setFocus()
                    self.app.processEvents()
                    before = read(control)
                    wheel_over(control)
                    self.assertEqual(read(control), before)
                    self.assertGreater(bar.value(), 0, key)
            win.lang.setFocus()
            before = win.lang.currentIndex()
            wheel_over(win.lang)
            self.assertEqual(win.lang.currentIndex(), before)

    def wait_review(self, win):
        self.assertIsNotNone(win.scan_task)
        self.assertTrue(win.scan_task.wait(10000))
        self.app.processEvents()
        self.assertIsNone(win.scan_task)

    def enter_settings(self, win):
        with patch.object(pr, "validate_models"):
            win.advance()
            win.advance()
            self.wait_review(win)
            win.advance()
        self.assertEqual(win.page, 2)

    def test_strict_review_and_language(self):
        bad = self.root / "data/a/example.jpg"
        Image.new("RGB", (32, 25)).save(bad)
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(pr, "validate_models"), patch.object(pr, "defaults", side_effect=lambda: self.cfg.copy()):
            win = Window()
            self.assertFalse(win.items)
            self.assertFalse(win.nav[1].isEnabled())
            win.advance()
            win.advance()
            self.wait_review(win)
            self.assertFalse(win.validated)
            self.assertEqual(len(win.issues), 1)
            self.assertIn("32 × 25", win.issues[0])
            self.assertFalse(win.items)
            for idx in (2, 3, 8):
                win.go(idx)
                self.assertEqual(win.page, 1)
            win.prepare()
            win.review()
            launch.assert_not_called()
            Image.new("RGB", (32, 32)).save(bad)
            win.advance()
            self.wait_review(win)
            self.assertTrue(win.validated)
            self.assertEqual(win.groups, {((32, 32),): 1, ((32, 48),): 1})
            win.lang.setCurrentIndex(1)
            self.app.processEvents()
            self.assertEqual(win.primary.text(), "Configure training")
            win.close()
            reopened = Window()
            self.assertEqual(reopened.lang.currentText(), "English")
            reopened.lang.setCurrentIndex(0)
            self.assertEqual(reopened.primary.text(), "Comprobar modelos")
            reopened.close()

    def test_model_profiles_open_save_and_import(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "confirm", return_value=True) as confirm, \
                patch.object(Window, "message") as message, patch.object(Window, "launch") as launch, \
                patch("ideogram46_trainer.gui.window.QFileDialog") as dialog:
            original = pr.PROFILES / "piloto.toml"
            pr.save(original, self.cfg)
            before = original.read_bytes()
            win = Window()
            self.addCleanup(win.close)
            win.show()
            self.assertEqual(win.profile_path, pr.PROFILES / "piloto-2.toml")
            win.save_profile()
            self.assertEqual(pr.read(win.profile_path)["model_id"], "ideogram4.6")
            win.reset_profile()
            confirm.assert_called_once()
            confirm.reset_mock()
            self.assertEqual(win.profile_path, pr.PROFILES / "piloto-3.toml")
            win.bind("rank", 32)
            dialog.getOpenFileName.return_value = ("", "")
            win.open_button.click()
            self.assertEqual(win.cfg["rank"], 32)
            self.assertTrue(win.dirty)
            dialog.getOpenFileName.return_value = (str(original), "")
            win.open_button.click()
            self.assertEqual(win.cfg["rank"], self.cfg["rank"])
            self.assertFalse(win.dirty)
            confirm.assert_not_called()
            self.assertEqual(Path(dialog.getOpenFileName.call_args.args[2]), pr.PROFILES)
            self.assertEqual(win.profile_path, original)
            target = pr.PROFILES / "nuevo.toml"
            dialog.getSaveFileName.return_value = (str(target), "")
            win.save_as()
            self.assertEqual(Path(dialog.getSaveFileName.call_args.args[2]).parent, pr.PROFILES)
            self.assertEqual(win.profile_path, target)
            self.assertIn('model_id = "ideogram4.6"', target.read_text(encoding="utf-8"))
            external = self.root / original.name
            external.write_text("rank = 12", encoding="utf-8")
            dialog.getOpenFileName.return_value = (str(external), "")
            win.open_profile()
            win.save_profile()
            self.assertEqual(win.profile_path.parent, pr.PROFILES)
            self.assertEqual(pr.read(win.profile_path)["rank"], 12)
            self.assertEqual(external.read_text(encoding="utf-8"), "rank = 12")
            self.assertEqual(original.read_bytes(), before)
            message.assert_not_called()
            external.write_text('model_id = "different"', encoding="utf-8")
            current = win.profile_path
            win.open_profile()
            self.assertIn("otro modelo", message.call_args.args[0])
            self.assertEqual(win.cfg["rank"], 12)
            confirm.assert_not_called()
            self.assertEqual(win.profile_path, current)
            other = pr.PROFILES.parent / "different" / "nuevo.toml"
            dialog.getSaveFileName.return_value = (str(other), "")
            win.save_as()
            self.assertFalse(other.exists())
            self.assertEqual(win.profile_path, current)
            launch.assert_not_called()

    def test_history_copies_are_model_profiles(self):
        runs = self.root / "runs"
        run = runs / "demo"
        run.mkdir(parents=True)
        (run / "config.json").write_text("{}", encoding="utf-8")
        snapshot = run / "profile.toml"
        pr.save(snapshot, self.cfg)
        before = snapshot.read_bytes()
        with patch.object(pr, "RUNS", runs), patch.object(Window, "refresh_gpu"):
            win = Window()
            self.addCleanup(win.close)
            win.show()
            for name in ("demo-copia.toml", "demo-copia-2.toml"):
                win.go(7)
                area = win.center.layout().itemAt(0).widget()
                next(b for b in area.findChildren(QPushButton) if b.text() == "Duplicar perfil").click()
                self.assertEqual(win.profile_path, pr.PROFILES / name)
                win.save_profile()
                self.assertTrue(win.profile_path.exists())
            self.assertEqual(snapshot.read_bytes(), before)

    def test_profile_and_partial_epoch(self):
        cfg = self.cfg
        cfg.update(epochs=True, steps=1, accumulate=4, blocks=[0],
                   projections=["attention_qkv"], adapter=2)
        self.assertEqual(pr.plan(cfg, 6), (0, 2, 6))
        self.assertEqual(pr.parameters(cfg), 294912)
        profile = self.root / "profile.toml"
        pr.save(profile, cfg)
        self.assertEqual(pr.read(profile), pr.portable_profile(cfg))
        cmd = pr.train_command(cfg, pr.scan(cfg)[0], "demo", self.root / "control")
        self.assertEqual(cmd[cmd.index("--steps")+1], "1")
        self.assertIn("lora_unet_layers_0_attention_qkv", cmd)
        self.assertIn("--adapter", cmd)
        self.assertNotIn("full", cmd)

    def test_ostris_selector_and_summary(self):
        def selectors(c):
            return [dict(key="adapter_file", optional=True, selected=pr.adapter_name(c),
                         options=[dict(name="aux.safetensors", variant=3, size=211733776)])]
        with patch.object(Window, "refresh_gpu"), patch.object(pr, "defaults", return_value=self.cfg), \
                patch.object(pr, "selectors", side_effect=selectors):
            win = Window()
            self.addCleanup(win.close)
            self.addCleanup(setattr, win, "dirty", False)
            win.show()
            win.center.layout().itemAt(0).widget().findChild(QComboBox, "adapter_file").setCurrentIndex(1)
            self.assertEqual(win.cfg["adapter"], 3)
            self.assertEqual(win.cfg["adapter_file"], "aux.safetensors")
            self.assertEqual(win.values["Training Adapter"].full, "Ostris V1 × 1")

    def test_profile_summary_tracks_schedule_and_fits_sidebar(self):
        with patch.object(Window, "refresh_gpu"), patch.object(pr, "defaults", return_value=self.cfg):
            win = Window()
            self.addCleanup(win.close)
            self.addCleanup(setattr, win, "dirty", False)
            win.show()
            self.assertEqual(win.values["LoRA previstos"].full, "—")
            win.models_ok = win.validated = True
            win.items = [{"person": "sample", "refs": []}] * 35
            win.cfg.update(steps=50, epochs=True, rank=32, alpha=16., lora_every=10)
            win.go(2)
            QTest.qWait(25)
            values = win.values
            for key, expected in {"Dataset": "sample", "Duración": "50 épocas", "Ejemplos": "35",
                                  "Lote × acumulación": "1 × 4", "Actualizaciones": "450",
                                  "Rango / Alfa": "32 / 16", "LoRA previstos": "5",
                                  "LoRA cada": "10 épocas", "Checkpoint cada": "5 épocas"}.items():
                self.assertEqual(values[key].text(), expected, key)
            area = win.center.layout().itemAt(0).widget()
            area.findChild(QComboBox, "lora_by_epoch").setCurrentIndex(0)
            interval = area.findChild(QSpinBox, "lora_every")
            interval.setValue(100)
            self.assertEqual(values["LoRA cada"].text(), "100 pasos")
            self.assertEqual(values["LoRA previstos"].text(), "4")
            interval.setValue(451)
            self.assertEqual(values["LoRA previstos"].text(), "Ninguno")
            win.bind("recompute", False)
            win.bind("save_checkpoints", False)
            win.bind("optimizer", "adamw8bit")
            win.bind("lr_curve", "cosine")
            win.bind("warmup", 1)
            win.bind("lr", 0.0001)
            self.assertEqual(values["Gradient Checkpointing"].text(), "No")
            self.assertEqual(values["Checkpoint cada"].text(), "Desactivado")
            self.assertEqual(values["Tasa de aprendizaje"].text(), "0,0001")
            self.assertEqual(values["Optimizador"].text(), "AdamW 8-bit")
            self.assertEqual(values["Curva de LR"].text(), "Coseno")
            self.assertEqual(values["Warmup"].full, "1 paso")
            win.lang.setCurrentIndex(1)
            win.resize(1030, 645)
            QTest.qWait(25)
            self.assertEqual(win.values["Duration"].text(), "50 epochs")
            self.assertEqual(win.values["Learning rate"].text(), "0.0001")
            self.assertEqual(win.values["Scheduled LoRAs"].text(), "None")
            self.assertEqual(win.overview.horizontalScrollBar().maximum(), 0)
            bar = win.overview.verticalScrollBar()
            self.assertGreater(bar.maximum(), 0)
            position = win.primary.geometry()
            bar.setValue(bar.maximum())
            self.app.processEvents()
            self.assertEqual(win.primary.geometry(), position)
            self.assertLess(position.bottom(), win.primary.parentWidget().height())
            long_name = "example-" * 30
            win.bind("include", [long_name])
            self.assertEqual(win.values["Dataset"].toolTip(), long_name)
            self.assertEqual(win.values["Scheduled LoRAs"].text(), "—")

    def test_batch_size_control_and_resume(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(pr, "defaults", side_effect=lambda: self.cfg.copy()):
            win = Window()
            win.show()
            win.models_ok = win.validated = True
            win.items = [{"refs": []}] * 13
            win.go(2)
            self.app.processEvents()
            batch = win.center.findChild(QSpinBox, "batch_size")
            self.assertEqual(batch.value(), 1)
            index = pr.index_path(win.cfg, win.items)
            batch.setValue(2)
            self.assertEqual(win.values["Lote efectivo"].text(), "8")
            win.center.findChild(QComboBox, "epochs").setCurrentIndex(1)
            self.assertEqual(pr.plan(win.cfg, 13), (0, 20, 130))
            self.assertEqual(pr.index_path(win.cfg, win.items), index)
            win.lang.setCurrentIndex(1)
            self.app.processEvents()
            self.assertEqual(win.values["Effective batch"].text(), "8")
            path = self.root / "lote.toml"
            pr.save(path, win.cfg)
            cfg = pr.read(path)
            self.assertEqual(cfg["batch_size"], 2)
            cmd = pr.train_command(cfg, win.items, "demo", self.root / "control")
            self.assertEqual(cmd[cmd.index("--batch-size") + 1], "2")
            cfg["resume"] = str(self.root)
            (self.root / "rank-00.pt").touch()
            info = dict(position=8, step=1, signature=dict(mode="lora", microbatch=2, accumulate=4))
            (self.root / "complete.json").write_text(json.dumps(info))
            self.assertEqual(pr.plan(cfg, 13), (1, 20, 130))
            cfg.update(batch_size=4, accumulate=2)
            with self.assertRaisesRegex(ValueError, "batch size"):
                pr.run_schedule(cfg, 13)
            win.dirty = False
            win.close()
            launch.assert_not_called()

    def test_gradient_checkpointing_control(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(pr, "defaults", side_effect=lambda: self.cfg.copy()), \
                patch.object(pr, "validate_models"), patch.object(pr, "validate_cache", return_value=True):
            win = Window()
            win.show()
            self.enter_settings(win)

            def toggle(tab, expected):
                page = win.center.layout().itemAt(0).widget()
                if tab:
                    next(b for b in page.findChildren(QPushButton) if b.text() == tab).click()
                else:
                    self.assertFalse(page.findChildren(QPushButton, "tab"))
                self.app.processEvents()
                control = page.findChild(QCheckBox, "recompute")
                self.assertTrue(control.isVisible())
                self.assertEqual(control.isChecked(), expected)
                control.click()
                path = self.root / "checkpointing.toml"
                pr.save(path, win.cfg)
                cfg = pr.read(path)
                self.assertEqual(cfg["recompute"], not expected)
                cmd = pr.train_command(cfg, win.items, "test", self.root / "control")
                self.assertEqual("--recompute" in cmd, not expected)
                self.assertEqual("--no-recompute" in cmd, expected)

            toggle(None, True)
            win.advance()
            self.wait_review(win)
            win.lang.setCurrentIndex(1)
            toggle("Memory", False)
            self.assertTrue(win.cached)
            win.go(2)
            toggle(None, True)
            launch.assert_not_called()
            win.dirty = False
            win.close()

    def test_shift_controls_and_chart(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(pr, "defaults", side_effect=lambda: dict(self.cfg, steps=101, shift=2.)):
            win = Window()
            self.addCleanup(win.close)
            self.enter_settings(win)
            for i in (1, 2, 3, 4):
                area = win.center.layout().itemAt(0).widget()
                area.findChild(QComboBox, "shift_curve").setCurrentIndex(i)
                self.assertEqual(win.shift_preview.values[0], 2.)
                self.assertEqual(win.shift_preview.values[-1], .5)
                self.assertEqual(win.shift_preview.steps, (1, 101))
            area = win.center.layout().itemAt(0).widget()
            cell = area.findChild(QLineEdit, "shift_stage_0_1")
            cell.setText("1,7")
            cell.editingFinished.emit()
            self.assertIn(1.7, win.shift_preview.values)
            win.go(6)
            win.metrics = [dict(step=1, grad_norm=.02, loss=.5, shift=1.7)]
            win.center.layout().itemAt(0).widget().findChild(QComboBox, "metric").setCurrentIndex(2)
            self.assertEqual(win.chart.values, [1.7])
            self.assertEqual(win.stat_values[2].text(), "1.7")
            launch.assert_not_called()
            win.dirty = False

    def test_official_preset_and_noise_preview(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(pr, "defaults", side_effect=lambda: self.cfg.copy()), \
                patch.object(Window, "confirm", return_value=True):
            win = Window()
            self.addCleanup(win.close)
            self.enter_settings(win)
            page = win.center.layout().itemAt(0).widget()
            next(b for b in page.findChildren(QPushButton) if b.text().startswith("Preset oficial")).click()
            self.assertEqual((win.cfg["rank"], win.cfg["accumulate"]), (256, 48))
            self.assertTrue(win.cfg["ema_cpu"] and win.cfg["ema"])
            self.assertFalse(win.cached or win.configured)
            page = win.center.layout().itemAt(0).widget()
            self.assertAlmostEqual(sum(win.noise_preview.values), 100.)
            previous = win.noise_preview.values
            edit = page.findChild(QLineEdit, "logit_mean")
            edit.setText("-1,0")
            edit.editingFinished.emit()
            self.assertEqual(win.cfg["logit_mean"], -1.)
            self.assertNotEqual(win.noise_preview.values, previous)
            page.findChild(QComboBox, "timestep_sampling").setCurrentIndex(0)
            self.assertEqual(win.cfg["timestep_sampling"], "uniform")
            self.assertAlmostEqual(win.noise_preview.values[0], 2.5)
            page = win.center.layout().itemAt(0).widget()
            page.findChild(QComboBox, "timestep_sampling").setCurrentIndex(2)
            page = win.center.layout().itemAt(0).widget()
            edit = page.findChild(QLineEdit, "dw_peak")
            edit.setText("0,25")
            edit.editingFinished.emit()
            self.assertEqual(win.cfg["dw_peak"], .25)
            self.assertGreater(sum(win.noise_preview.values[:20]), 50)
            page.findChild(QComboBox, "dw_shape").setCurrentIndex(1)
            page = win.center.layout().itemAt(0).widget()
            self.assertIsNone(page.findChild(QLineEdit, "dw_peak"))
            self.assertIsNone(page.findChild(QLineEdit, "dw_right"))
            self.assertGreater(win.noise_preview.values[-1], win.noise_preview.values[0])
            self.assertIn("Alto", win.dw_shares.text())
            page.findChild(QComboBox, "dw_shape").setCurrentText("Campana exponencial")
            page = win.center.layout().itemAt(0).widget()
            self.assertIsNone(page.findChild(QLineEdit, "dw_uniform"))
            edit = page.findChild(QLineEdit, "dw_center")
            edit.setText("0,65")
            edit.editingFinished.emit()
            self.assertEqual(win.cfg["dw_center"], .65)
            self.assertIn("100 %", win.noise_stats.text())
            self.assertGreater(sum(win.noise_preview.values[20:]), 50)
            win.dirty = False
            launch.assert_not_called()

    def test_optimizer_controls_and_chart(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(pr, "defaults", side_effect=lambda: self.cfg.copy()):
            win = Window()
            self.enter_settings(win)
            page = win.center.layout().itemAt(0).widget()
            self.assertFalse(win.lr_end.isEnabled())
            self.assertTrue(win.lr_percent_field.isHidden())
            self.assertTrue(win.lr_final_field.isHidden())
            self.assertFalse(page.findChildren(QPushButton, "tab"))
            self.assertEqual(len(page.findChildren(QComboBox, "optimizer")), 1)
            fp32 = pr.resident(win.cfg)
            selector = page.findChild(QComboBox, "optimizer")
            selector.setCurrentText("Adafactor")
            self.assertTrue(win.adam_fields.isHidden())
            self.assertIn("Adafactor", win.opt_help.text())
            selector.setCurrentText("AdamW_adv · BF16")
            self.assertFalse(win.adam_fields.isHidden())
            self.assertIn("BF16", win.opt_help.text())
            page.findChild(QComboBox, "optimizer").setCurrentIndex(1)
            self.assertLess(pr.resident(win.cfg), fp32)
            page.findChild(QComboBox, "lr_curve").setCurrentIndex(2)
            self.assertTrue(win.lr_end.isEnabled())
            self.assertFalse(win.lr_percent_field.isHidden())
            self.assertTrue(win.lr_final_field.isHidden())
            page.findChild(QSpinBox, "warmup").setValue(2)
            win.lr_end.setValue(20)
            self.assertEqual(page.findChildren(QLineEdit, "lr"), [win.lr_input])
            win.lr_input.setText("0,0001")
            win.lr_input.editingFinished.emit()
            self.assertEqual(win.cfg["lr"], .0001)
            shift = page.findChild(QLineEdit, "shift")
            shift.setText("1,5")
            shift.editingFinished.emit()
            self.assertAlmostEqual(win.lr_preview.values[0], .00005)
            self.assertAlmostEqual(win.lr_preview.values[-1], .00002)
            path = self.root / "curve.toml"
            pr.save(path, win.cfg)
            cmd = pr.train_command(pr.read(path), win.items, "test", self.root / "control")
            for arg, value in (("--optimizer", "adamw8bit"), ("--lr-curve", "cosine"),
                               ("--lr-end-percent", "20"), ("--warmup", "2"), ("--shift", "1.5")):
                self.assertEqual(cmd[cmd.index(arg)+1], value)
            curve = page.findChild(QComboBox, "lr_curve")
            curve.setCurrentIndex(curve.count() - 1)
            self.assertEqual(win.cfg["lr_curve"], "exponential")
            self.assertTrue(win.lr_percent_field.isHidden())
            self.assertFalse(win.lr_final_field.isHidden())
            self.assertEqual(page.findChildren(QLineEdit, "lr"), [win.lr_input])
            self.assertEqual(win.cfg["lr"], .0001)
            final = page.findChild(QLineEdit, "lr_final")
            final.setText("0,000001")
            final.editingFinished.emit()
            self.assertEqual(win.lr_preview.values[-1], 1e-6)
            self.assertEqual(win.lr_preview.values[1], .0001)
            curve.setCurrentIndex(0)
            self.assertTrue(win.lr_final_field.isHidden())
            self.assertTrue(win.lr_percent_field.isHidden())
            self.assertEqual(win.cfg["lr"], .0001)
            self.assertEqual(win.cfg["lr_final"], 1e-6)
            win.go(6)
            win.metrics = [dict(step=1, grad_norm=.02, loss=.5, lr=.00001)]
            win.target_steps = 10
            win.center.findChild(QComboBox, "metric").setCurrentIndex(1)
            self.assertEqual(win.chart.values, [.00001])
            self.assertEqual(win.chart.steps, (1, 1))
            self.assertEqual(win.stat_values[1].text(), "1e-05")
            win.metrics[0].pop("lr")
            win.update_monitor()
            self.assertEqual(win.chart.values, [])
            self.assertIsNone(win.chart.steps)
            self.assertEqual(win.stat_values[1].text(), "—")
            launch.assert_not_called()
            win.dirty = False
            win.close()

    def test_epoch_controls(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(pr, "defaults", side_effect=lambda: self.cfg.copy()):
            win = Window()
            self.enter_settings(win)
            win.center.findChild(QComboBox, "epochs").setCurrentIndex(1)
            for key, value in (("steps", 5), ("lora_every", 3), ("repeats", 3)):
                win.center.findChild(QSpinBox, key).setValue(value)
            self.assertEqual(pr.plan(win.cfg, 2), (0, 10, 30))
            self.assertEqual(win.lora_preview.text(), "data_epoch_0000000003.safetensors")
            win.go(5)
            win.center.findChild(QComboBox, "save_epochs").setCurrentIndex(1)
            win.center.findChild(QSpinBox, "save").setValue(2)
            self.assertIn("Checkpoints 3", win.plan_note.text())
            win.lang.setCurrentIndex(1)
            self.assertIn("Images per epoch 6", win.plan_note.text())
            self.assertEqual(win.lora_preview.text(), "data_epoch_0000000003.safetensors")
            self.assertEqual(win.center.findChild(QComboBox, "save_epochs").currentText(), "Epochs")
            win.center.findChild(QCheckBox, "stage_final").setChecked(True)
            win.center.findChild(QCheckBox, "stage_every_save").setChecked(True)
            pr.save(self.root / "profile.toml", win.cfg)
            cfg = pr.read(self.root / "profile.toml")
            cmd = pr.train_command(cfg, win.items, "test", self.root / "control")
            for option, value in (("--epochs", "5"), ("--repeats", "3"), ("--save-every-epochs", "2"),
                                  ("--lora-every-epochs", "3"), ("--output-name", "data")):
                self.assertEqual(cmd[cmd.index(option) + 1], value)
            self.assertNotIn("--save-every", cmd)
            self.assertIn("--stage-every-save", cmd)
            unit = win.center.findChild(QComboBox, "lora_by_epoch")
            self.assertEqual(unit.currentText(), "Epochs")
            unit.setCurrentIndex(0)
            self.assertEqual(unit.currentText(), "Steps")
            self.assertEqual(win.lora_preview.text(), "data_steps_0000000003.safetensors")
            self.assertIn("3 steps", win.plan_note.text())
            win.go(2)
            self.assertEqual(win.lora_preview.text(), "data_steps_0000000003.safetensors")
            win.center.findChild(QSpinBox, "lora_every").setValue(11)
            self.assertIn("step 11", win.plan_note.text())
            pr.save(self.root / "steps.toml", win.cfg)
            self.assertFalse(pr.read(self.root / "steps.toml")["lora_by_epoch"])
            launch.assert_not_called()
            win.dirty = False
            win.close()

    def test_character_folder_and_selection_share_lora_name(self):
        cfg = self.cfg.copy()
        cfg.update(include=["a"], steps=50, epochs=True)
        items, issues = pr.scan(cfg)
        self.assertFalse(issues)
        selected = pr.lora_output(cfg, items)
        self.assertEqual(selected.file(10), pr.OUTPUT / "ideogram4.6/a/lora/a_epoch_0000000010.safetensors")
        cfg.update(include=[], data=str(Path(cfg["data"]) / "a"))
        direct, issues = pr.scan(cfg)
        self.assertFalse(issues)
        self.assertEqual(items, direct)
        self.assertEqual(pr.lora_output(cfg, direct), selected)
        self.assertEqual(pr.scan(dict(cfg, include=["a"])), (direct, []))
        cmd = pr.train_command(cfg, direct, "example", self.root / "control")
        self.assertEqual(cmd[cmd.index("--output-name") + 1], "a")
        self.assertNotIn("--stage-every-save", cmd)
        with self.assertRaises(ValueError):
            pr.profile_from_values(dict(cfg, lora_every=0))

    def test_window_never_starts_training_from_preview(self):
        with patch.object(Window, "refresh_gpu"), patch.object(Window, "launch") as launch, \
                patch.object(Window, "message"), patch.object(Window, "confirm", return_value=False), \
                patch.object(pr, "defaults", return_value=self.cfg), patch.object(pr, "RUNS", self.root):
            win = Window()
            win.show()
            self.enter_settings(win)
            self.app.processEvents()
            self.assertFalse(win.nav[3].isEnabled())
            with patch.object(pr, "validate_models"), patch.object(pr, "validate_cache", return_value=False):
                win.advance()
                self.wait_review(win)
            for idx in (0, 1, 3, 4, 5, 6, 7, 2):
                win.nav[idx].click()
                self.app.processEvents()
                self.assertEqual(win.page, idx)
                buttons = win.center.findChildren(QPushButton)
                self.assertFalse(any(b.text() == "Revisar proyecto" and b.isVisible() for b in buttons))
            for key in ("steps", "rank", "seed", "accumulate"):
                ctrl = next(b for b in win.center.findChildren(QSpinBox, key) if b.isVisible())
                self.assertGreater(ctrl.width(), 40)
            ctrl.setValue(3)
            self.assertEqual(win.cfg["accumulate"], 3)
            with patch.object(pr, "validate_models"), patch.object(pr, "validate_cache", return_value=True):
                win.advance()
                self.wait_review(win)
                self.assertEqual(win.page, 3)
                win.advance()
                self.assertEqual(win.page, 8)
                win.review()
                win.confirm.assert_called()
                self.assertEqual(win.confirm.call_args.args[2], "Iniciar entrenamiento")
                launch.assert_not_called()
                Image.new("RGB", (32, 45)).save(self.root / "data/a/example.jpg")
                win.confirm.return_value = True
                win.review()
                self.wait_review(win)
                self.assertEqual(win.page, 1)
                self.assertFalse(win.cached)
                launch.assert_not_called()
            win.dirty = False
            win.close()


if __name__ == "__main__":
    unittest.main()
