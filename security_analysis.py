"""Read-only security analysis route for Admins and Security Operators."""
from contextlib import closing
from pathlib import Path
import sqlite3

from flask import Blueprint, current_app, redirect, render_template, request, url_for

from model import db
from model.security_analysis import build_report
from website.session import is_admin, is_login, is_operator

bp = Blueprint('security_analysis', __name__)


@bp.get('/operator_analysis')
def dashboard():
    if not is_login() or not (is_admin() or is_operator()):
        return redirect(url_for('login'))
    days = request.args.get('days', '7')
    if days not in ('1', '7', '30'):
        return 'Unsupported analysis period', 400
    report = None
    try:
        uri = Path(db.DB_PATH).resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True, timeout=2)) as conn:
            report = build_report(conn, int(days), request.args.get('camera', 'all'),
                                  Path(current_app.root_path))
    except sqlite3.Error:
        current_app.logger.exception('Could not read security analysis')
    return render_template('operator_analysis.html', r=report, days=int(days)), 200 if report else 503
