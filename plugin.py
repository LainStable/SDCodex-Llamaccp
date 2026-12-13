"""SDCodex-Llamaccp entrypoint."""

import importlib.util
import os
import sys

plugin_dir = os.path.dirname(os.path.abspath(__file__))
_BACKEND_NAME = "_sdcodex_llamaccp_backend"


def _load_backend():
    if _BACKEND_NAME in sys.modules:
        return sys.modules[_BACKEND_NAME]
    path = os.path.join(plugin_dir, "llamaccp_backend.py")
    spec = importlib.util.spec_from_file_location(_BACKEND_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Llamaccp backend from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_BACKEND_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(_BACKEND_NAME, None)
        raise
    return module


def init_plugin(app, db, plugin_info=None):
    """Register the /llamaccp/api and /llamaccp/v1 blueprints."""
    backend = _load_backend()

    if "llamaccp_api" not in app.blueprints:
        app.register_blueprint(backend.llamaccp_api)
    if "llamaccp_openai" not in app.blueprints:
        app.register_blueprint(backend.llamaccp_openai)

    backend.ensure_binary_installed_async()
    return True
