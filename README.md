# Meeting Analysis

[V1 application and setup](v1/README.md) · [V2 models and setup](v2/README.md)

V1 contains the shared web interface, backend, worker, ML utilities and tests. V2 adds custom evidence retrieval and experimental speech recognition. Both versions use the environment, recordings, model cache and checkpoints in this directory.

Run one command from this directory in PowerShell.

| Version | Command | Local URL |
| --- | --- | --- |
| V1 | `.\.venv\Scripts\python.exe v1/scripts/run.py` | http://127.0.0.1:8018 |
| V2 | `.\.venv\Scripts\python.exe v1/scripts/run.py --v2` | http://127.0.0.1:8019/workspace/ |
