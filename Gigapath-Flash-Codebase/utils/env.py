"""NAS addresses, shares, users and passwords, read from the codebase's .env (never written in the code;
format: .env.example). <NAME>_NAS_IP / _SHARE / _USER / _PASS per NAS: EHRC (patches and embeddings), PROF (raw
slides)."""
import os

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


def read_env():
    """{key: value} of the .env file (blank lines and # comments skipped, quotes stripped)."""
    if not os.path.exists(ENV_PATH):
        raise FileNotFoundError(f"{ENV_PATH} missing: copy .env.example to .env and fill it in")
    env = {}
    with open(ENV_PATH) as f:
        for line in f:
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                env[key.strip()] = value.strip().strip("\"'")
    return env


def nas(name):
    """-> (ip, share, user, password) of NAS `name` ("EHRC" or "PROF")."""
    env = read_env()
    keys = [f"{name}_NAS_{k}" for k in ("IP", "SHARE", "USER", "PASS")]
    missing = [k for k in keys if not env.get(k)]
    if missing:
        raise KeyError(f"{', '.join(missing)} missing from {ENV_PATH} (see .env.example)")
    return tuple(env[k] for k in keys)
