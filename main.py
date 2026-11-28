import os
import operating_profile
from model.models import create_tables
from website.browser_security import configure_sessions, protect_browser, serve_assets
from flask import Flask
from website.routes import register_routes
from website.session import *

app = Flask(
    __name__, template_folder="website", static_folder=None
)

production = configure_sessions(app, os.getenv('EYECEPT_ENV', 'local').lower(), os.getenv('EYECEPT_SECRET_KEY'))
operating_profile.validate_environment()
app.jinja_env.globals['production_profile'] = production
# Dropdowns: locked deployments show only the final configuration; otherwise every option stays
# available and the configured defaults are preselected (no preselection on a local laptop).
app.jinja_env.globals['locked_profile'] = operating_profile.locked()
app.jinja_env.globals['default_hand_model'] = operating_profile.HAND if production else None
app.jinja_env.globals['default_reid_mode'] = operating_profile.REID if production else None
serve_assets(app)
protect_browser(app, production, os.getenv("EYECEPT_PUBLIC_ORIGIN"), os.getenv("EYECEPT_ADDITIONAL_ORIGINS"),
                # Only behind the local reverse proxy (Unix socket or loopback) is X-Forwarded-For the real client.
                trust_local_proxy=production and os.getenv("EYECEPT_BIND", "unix:").startswith(("unix:", "127.0.0.1:")))
create_tables()


@app.context_processor
def inject_user():
    return dict(
        is_login=is_login(),
        user_id=get_user_id(),
        user_name=get_user_name(),
        role=get_role(),
        is_admin=is_admin(),
        is_operator=is_operator(),
        is_field=is_field(),
    )


register_routes(app)


if __name__ == "__main__":
    if production:
        raise RuntimeError("Use a private WSGI server behind HTTPS in production.")
    app.run(host="127.0.0.1", debug=False, use_reloader=False)
