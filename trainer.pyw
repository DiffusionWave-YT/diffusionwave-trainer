from pathlib import Path
import sys
import traceback

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))


def report(*exc):
    import ctypes
    msg = "".join(traceback.format_exception(*exc))
    ctypes.windll.user32.MessageBoxW(0, msg, "Diffusion Wave Trainer", 16)


if __name__ == "__main__":
    sys.excepthook = report
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DiffusionWave.Trainer")
    from trainer_app.launcher import main
    main()
