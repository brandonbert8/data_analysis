"""Registro e inicio de sesión; todas las rutas del producto requieren una cuenta."""

from urllib.parse import unquote, urlsplit

import click
from flask import (
    Blueprint,
    abort,
    current_app,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

auth = Blueprint("auth", __name__)


def store():
    return current_app.extensions["auth_store"]


def require_account():
    if request.endpoint in {"auth.login", "auth.register", "auth.logout"}:
        request.max_content_length = 16 * 1024
    token = session.get("auth_token")
    g.user = store().session_user(token)
    if token and not g.user:
        session.clear()
    if request.endpoint in {None, "static", "health", "auth.login", "auth.register"} or g.user:
        return None
    if request.method in {"GET", "HEAD"}:
        return redirect(url_for("auth.login", next=request.full_path.rstrip("?")), code=302)
    abort(401, description="Inicia sesión para acceder a tu espacio privado.")


def next_page(value):
    # Rechaza también separadores escapados que los navegadores pueden normalizar.
    decoded = unquote(value)
    try:
        parsed = urlsplit(decoded)
    except ValueError:
        return url_for("dashboard")
    if (
        decoded.startswith("/")
        and not decoded.startswith("//")
        and not parsed.scheme
        and not parsed.netloc
        and "\\" not in decoded
        and not any(ord(char) < 32 or ord(char) == 127 for char in decoded)
    ):
        return value
    return url_for("dashboard")


def page(register=False, error=None, status=200):
    return render_template(
        "auth.html",
        title="Crear cuenta" if register else "Iniciar sesión",
        active="auth.register" if register else "auth.login",
        register=register,
        error=error,
        email=request.form.get("email", "")[:254],
        name=request.form.get("name", "")[:100],
        next_url=next_page(request.values.get("next", "")),
    ), status


def start_session(user):
    store().revoke(session.get("auth_token"))
    session.clear()
    session.permanent = True
    session["auth_token"] = store().new_session(user["id"], current_app.permanent_session_lifetime)
    return redirect(next_page(request.form.get("next", "")), code=303)


def rate_limit(register=False):
    # No se confía en X-Forwarded-For suministrado por el cliente.
    address = request.remote_addr or "unknown"
    limits = (
        [(f"register:{address}", 10, 3600)]
        if register
        else [
            (f"login-ip:{address}", 30, 900),
            (f"login-email:{store().normalize_email(request.form.get('email', ''))[:254]}", 10, 900),
        ]
    )
    retry = store().consume_limits(limits)
    if retry:
        response = current_app.make_response(
            page(register, "Demasiados intentos. Espera unos minutos y vuelve a intentarlo.", 429)
        )
        response.headers["Retry-After"] = str(retry)
        return response
    return None


@auth.route("/registro", methods=["GET", "POST"])
def register():
    if g.user:
        return redirect(url_for("dashboard"), code=303)
    if request.method == "GET":
        return page(register=True)
    limited = rate_limit(register=True)
    if limited:
        return limited
    try:
        user = store().register(
            request.form.get("name", ""), request.form.get("email", ""), request.form.get("password", "")
        )
    except ValueError as exc:
        return page(True, str(exc), 422)
    return start_session(user)


@auth.route("/iniciar-sesion", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("dashboard"), code=303)
    if request.method == "GET":
        return page()
    limited = rate_limit()
    if limited:
        return limited
    user = store().authenticate(request.form.get("email", "")[:254], request.form.get("password", ""))
    if not user:
        return page(error="El correo o la contraseña no son correctos.", status=401)
    return start_session(user)


@auth.post("/cerrar-sesion")
def logout():
    store().revoke(session.get("auth_token"))
    session.clear()
    return redirect(url_for("auth.login"), code=303)


def register_commands(app):
    @app.cli.command("asignar-registros")
    @click.option("--correo", required=True, help="Correo de una cuenta existente.")
    @click.option("--informe", multiple=True, help="ID de un informe antiguo sin propietario.")
    @click.option("--conversacion", multiple=True, help="ID de un chat antiguo sin propietario.")
    def assign_legacy(correo, informe, conversacion):
        """Asigna registros antiguos concretos, únicamente desde la consola del servidor."""
        if not informe and not conversacion:
            raise click.ClickException("Indica al menos un --informe o una --conversacion.")
        auth_store = app.extensions["auth_store"]
        with auth_store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            user = db.execute(
                "SELECT id FROM users WHERE email=?", (auth_store.normalize_email(correo),)
            ).fetchone()
            if not user:
                raise click.ClickException("La cuenta de destino no existe.")
            for table, ids in (("audits", informe), ("conversations", conversacion)):
                for ident in set(ids):
                    changed = db.execute(
                        f"UPDATE {table} SET owner_id=? WHERE id=? AND owner_id IS NULL", (user["id"], ident)
                    ).rowcount
                    if not changed:
                        raise click.ClickException(
                            "Un registro no existe o ya tiene propietario. No se realizó ninguna asignación."
                        )
        click.echo("Registros asignados a la cuenta indicada.")
