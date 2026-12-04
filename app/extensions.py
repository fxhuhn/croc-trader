"""Flask extension instances for deferred initialization.

Extensions are created here and configured later via init_app() in the
application factory.
"""

from flask import current_app, has_app_context
from flask_caching import Cache
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# Objects created but not yet configured (init_app happens in create_app)
cache = Cache()
limiter = Limiter(
    key_func=get_remote_address,
    storage_uri="memory://",
    default_limits=["120 per minute"],
)


@limiter.request_filter
def _exempt_when_testing() -> bool:
    """Skips rate limiting under Flask TESTING unless RATELIMIT_ENABLED is explicitly set."""
    if not has_app_context():
        return False
    if "RATELIMIT_ENABLED" in current_app.config:
        return not bool(current_app.config["RATELIMIT_ENABLED"])
    return bool(current_app.config.get("TESTING", False))
