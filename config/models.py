import json
import os

from config.config import HOME

MODELS_FILE = HOME / "models.json"


def model_args(name: str) -> dict:
    if not MODELS_FILE.exists():
        raise FileNotFoundError(f"{MODELS_FILE} not found: copy models.example.json to models.json "
                                "and fill in the model names, endpoints and API keys")
    profiles = json.loads(MODELS_FILE.read_text())
    if name not in profiles:
        raise KeyError(f"model profile '{name}' not in {MODELS_FILE}; available: {sorted(profiles)}")
    args = dict(profiles[name])
    if key_env := args.pop("api_key_env", None):
        if not os.getenv(key_env):
            raise ValueError(f"Set {key_env} for model profile '{name}'")
        args["api_key"] = os.environ[key_env]
    return args
