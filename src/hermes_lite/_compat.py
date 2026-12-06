"""Small standard-library compatibility aliases for supported Python versions."""

from datetime import timedelta, timezone

UTC = timezone(timedelta(0), "UTC")