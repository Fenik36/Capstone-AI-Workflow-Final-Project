import logging
import os

def test_logging_writes_file(tmp_path, monkeypatch):
    logdir = tmp_path / "logs"
    logdir.mkdir()
    monkeypatch.setenv("LOG_DIR", str(logdir))
    p = logdir / "test.log"
    logger = logging.getLogger("test_logger")
    handler = logging.FileHandler(str(p))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.info("hello")
    handler.close()
    assert p.exists()
    assert p.read_text().strip() != ""
