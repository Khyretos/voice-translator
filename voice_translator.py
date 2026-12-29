"""Voice Translator: start the web server. See REFACTOR.md for where the rest is."""

import argparse
import os

import uvicorn
from access import protect_own_hosts
from registry import POLICY
from web import create_app

LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "()": "uvicorn.logging.DefaultFormatter",
            "fmt": "%(levelprefix)s %(message)s",
            "use_colors": None,
        },
    },
    "handlers": {
        "default": {
            "formatter": "default",
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stderr",
        },
    },
    "loggers": {
        "uvicorn": {"level": "INFO", "handlers": ["default"], "propagate": False},
        "uvicorn.error": {"level": "INFO"},
        "uvicorn.access": {"level": "WARNING", "propagate": False},
    },
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("VT_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("VT_LISTEN_PORT", "7860"))
    )
    parser.add_argument(
        "--home",
        action="store_true",
        help="whoever can open the page is the owner (same as VT_HOME=true)",
    )
    args = parser.parse_args()
    if args.home:
        POLICY.public = bool(POLICY.owner_key)

    if POLICY.public:
        print(
            "Open to visitors: each gets a private session, within limits (see .env.example)."
        )
        if not POLICY.owner_key:
            print(
                "VT_OWNER_KEY is empty, so nobody is the owner. Only for you or your home? Start with --home or VT_HOME=true."
            )
        if not POLICY.own_hosts:
            print(
                "VT_OWN_HOSTS is empty: set it to this site's own name (see .env.example)."
            )
        protect_own_hosts(POLICY.own_hosts)
    else:
        print("Home use: whoever can open the page can use and change everything.")
    print(f"Voice Translator: http://localhost:{args.port}")

    uvicorn.run(
        create_app(),
        host=args.host,
        port=args.port,
        log_config=LOG_CONFIG,
        timeout_keep_alive=3600,
        ws_ping_interval=30,
        ws_ping_timeout=120,
        ws_max_size=64 * 1024,
    )
