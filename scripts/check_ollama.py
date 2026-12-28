import sys

sys.path.insert(0, ".")
import psutil  # noqa: E402
from common.config import load_config  # noqa: E402

cfg = load_config()
s = cfg["seeker"]
host = s.get("ollama", {}).get("host", "http://localhost:11434")

free_gb = psutil.virtual_memory().available / 1e9
total_gb = psutil.virtual_memory().total / 1e9
print(f"RAM: {free_gb:.1f} GB free of {total_gb:.1f} GB")
if free_gb < 2.0:
    print("WARNING: under 2 GB free. Close other programs before running "
          "the 3B model.")

import ollama  # noqa: E402

client = ollama.Client(host=host)
try:
    resp = client.list()
except Exception as e:
    print("Ollama server NOT reachable at", host, "->", repr(e))
    print("Start the Ollama app, then rerun this script.")
    sys.exit(1)


def _name(m):
    for k in ("model", "name"):
        try:
            v = m[k]
        except Exception:
            v = getattr(m, k, None)
        if v:
            return v
    return None


models = getattr(resp, "models", None)
if models is None:
    models = resp.get("models", [])
names = [_name(m) for m in models]
print("Installed Ollama models:", names)

want = s["model"]
ok = want in names or (":" not in want and f"{want}:latest" in names)
print(f"Configured Seeker model '{want}' installed: {ok}")
if not ok:
    print("Not installed. Tell the user; do NOT pull it automatically.")
    sys.exit(2)
print("OK: Ollama is reachable and the model is installed.")
