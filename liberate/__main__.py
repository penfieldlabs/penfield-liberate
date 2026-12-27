"""Allow running ``python -m liberate`` directly."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
