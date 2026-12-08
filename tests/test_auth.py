"""Frontera de seguridad: cuentas reales, sesiones y acceso entre estudiantes."""

import io
import secrets
import sqlite3
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from auth_helpers import PASSWORD

from umsa.chat_store import ChatBusy
from umsa.rag import Settings
from umsa.web import create_app


@pytest.fixture
def app(tmp_path):
    return create_app({"TESTING": True, "DATA_DIR": tmp_path, "SECRET_KEY": "auth-tests-secret"})


def csrf(client, path="/iniciar-sesion"):
    client.get(path)
    with client.session_transaction() as session:
        return session["csrf"]


def register(app, email="ana@example.com", name="Ana"):
    client = app.test_client()
    response = client.post(
        "/registro",
        data={"csrf_token": csrf(client), "name": name, "email": email, "password": PASSWORD},
    )
    assert response.status_code == 303
    with client.session_transaction() as session:
        user = app.extensions["auth_store"].session_user(session["auth_token"])
    return client, user["id"]


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/analizar",
        "/informes",
        "/informes.csv",
        "/informes/otro",
        "/informes/otro/exportar",
        "/informes/otro/eliminar",
        "/biblioteca",
        "/biblioteca/46610/pdf",
        "/modelo",
        "/chat",
        "/chat/otro",
        "/chat/otro/exportar",
        "/chat/otro/eliminar",
        "/chat/documentos/46610.pdf",
    ],
)
def test_anonymous_cannot_read_any_product_route(app, path):
    client = app.test_client()
    response = client.get(path)
    assert response.status_code == 302
    assert response.location.startswith("/iniciar-sesion?next=")
    assert response.headers["Cache-Control"] == "no-store"
    assert client.head(path).status_code == 302


@pytest.mark.parametrize(
    "path",
    [
        "/analizar",
        "/informes/otro/revision",
        "/informes/otro/eliminar",
        "/biblioteca/46610/analizar",
        "/chat",
        "/chat/otro/mensajes",
        "/chat/otro/eliminar",
        "/cerrar-sesion",
    ],
)
def test_anonymous_cannot_mutate_even_with_a_valid_form_token(app, path):
    client = app.test_client()
    assert client.post(path, data={"csrf_token": csrf(client)}).status_code == 401


def test_registration_hashes_password_and_never_exposes_credentials(app):
    client, owner = register(app, "  ANA@Example.COM  ", "Ana <script>privado</script>")
    assert client.get("/analizar").status_code == 200
    assert "Ana &lt;script&gt;privado&lt;/script&gt;" in client.get("/analizar").text
    with app.extensions["auth_store"].connect() as db:
        user = db.execute("SELECT * FROM users WHERE id=?", (owner,)).fetchone()
        assert user["email"] == "ana@example.com"
        assert user["password_hash"].startswith("scrypt:")
        assert PASSWORD not in user["password_hash"]
        hashed_session = db.execute("SELECT token_hash FROM auth_sessions").fetchone()[0]
    with client.session_transaction() as session:
        assert "password" not in session and "email" not in session and "user_id" not in session
        assert session["auth_token"] != hashed_session
    assert PASSWORD not in client.get("/informes").text
    duplicate = app.test_client()
    response = duplicate.post(
        "/registro",
        data={
            "csrf_token": csrf(duplicate),
            "name": "Otra",
            "email": "ANA@example.com",
            "password": PASSWORD,
        },
    )
    assert response.status_code == 422 and PASSWORD not in response.text
    assert duplicate.get("/informes").status_code == 302


@pytest.mark.parametrize(
    "changes",
    [
        {"name": " "},
        {"name": "x" * 101},
        {"email": "invalido"},
        {"email": "a@b"},
        {"password": "corta"},
        {"password": "x" * 129},
    ],
)
def test_registration_validates_on_server(app, changes):
    client = app.test_client()
    data = {
        "csrf_token": csrf(client),
        "name": "Ana",
        "email": "ana@example.com",
        "password": PASSWORD,
        **changes,
    }
    assert client.post("/registro", data=data).status_code == 422
    with app.extensions["auth_store"].connect() as db:
        assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0


def test_auth_requires_csrf_and_rotates_tokens(app):
    client = app.test_client()
    for path in ("/registro", "/iniciar-sesion"):
        assert client.post(path).status_code == 400
        assert client.post(path, data={"csrf_token": "falso"}).status_code == 400
    before = csrf(client)
    assert (
        client.post(
            "/registro",
            data={"csrf_token": before, "name": "Ana", "email": "ana@example.com", "password": PASSWORD},
        ).status_code
        == 303
    )
    after = csrf(client, "/analizar")
    assert after != before
    assert client.post("/cerrar-sesion", data={"csrf_token": before}).status_code == 400
    assert client.get("/cerrar-sesion").status_code == 405
    assert client.post("/cerrar-sesion", data={"csrf_token": after}).status_code == 303
    logged_out = csrf(client)
    assert logged_out != after
    assert (
        client.post(
            "/iniciar-sesion",
            data={"csrf_token": logged_out, "email": "ANA@example.com", "password": PASSWORD},
        ).status_code
        == 303
    )
    assert csrf(client, "/analizar") != logged_out


def test_logout_revokes_replayed_cookie_and_sessions_survive_restart(app):
    client, owner = register(app)
    cookie_name = app.config["SESSION_COOKIE_NAME"]
    cookie = client.get_cookie(cookie_name).value
    restarted = create_app(
        {"TESTING": True, "DATA_DIR": app.config["DATA_DIR"], "SECRET_KEY": app.secret_key}
    )
    other = restarted.test_client()
    other.set_cookie(cookie_name, cookie)
    assert other.get("/analizar").status_code == 200
    assert client.post("/cerrar-sesion", data={"csrf_token": csrf(client, "/analizar")}).status_code == 303
    replay = app.test_client()
    replay.set_cookie(cookie_name, cookie)
    assert replay.get("/informes").status_code == 302
    assert other.get("/chat").status_code == 302
    with app.extensions["auth_store"].connect() as db:
        assert db.execute("SELECT COUNT(*) FROM auth_sessions WHERE user_id=?", (owner,)).fetchone()[0] == 0


def test_expired_and_forged_sessions_are_rejected(app):
    client, _ = register(app)
    with app.extensions["auth_store"].connect() as db:
        db.execute(
            "UPDATE auth_sessions SET expires_at=?", ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(),)
        )
    assert client.get("/informes").status_code == 302
    with client.session_transaction() as session:
        session["user_id"] = "inventado"
        session["auth_token"] = secrets.token_urlsafe(32)
    assert client.get("/informes.csv").status_code == 302


@pytest.mark.parametrize(
    "target",
    [
        "https://evil.example",
        "//evil.example",
        "/\\evil.example",
        "/%2fevil.example",
        "/%5cevil.example",
        "/\nevil.example",
        "https://[",
        "javascript:alert(1)",
    ],
)
def test_login_redirects_stay_inside_app(app, target):
    app.extensions["auth_store"].register("Ana", "ana@example.com", PASSWORD)
    client = app.test_client()
    assert client.get("/iniciar-sesion", query_string={"next": target}).status_code == 200
    response = client.post(
        "/iniciar-sesion",
        data={"csrf_token": csrf(client), "email": "ana@example.com", "password": PASSWORD, "next": target},
    )
    assert response.status_code == 303 and response.location == "/"


def test_local_redirects_preserve_destination_and_secure_cookie(app):
    app.config["SESSION_COOKIE_SECURE"] = True
    app.extensions["auth_store"].register("Ana", "ana@example.com", PASSWORD)
    client = app.test_client()
    response = client.post(
        "/iniciar-sesion",
        data={
            "csrf_token": csrf(client),
            "email": "ana@example.com",
            "password": PASSWORD,
            "next": "/informes?q=tesis",
        },
    )
    assert response.location == "/informes?q=tesis"
    cookie = response.headers["Set-Cookie"]
    assert all(flag in cookie for flag in ("Secure", "HttpOnly", "SameSite=Lax", "Expires="))
    assert response.headers["Cache-Control"] == "no-store"


def test_login_errors_are_generic_and_rate_limits_persist(app):
    app.extensions["auth_store"].register("Ana", "ana@example.com", PASSWORD)
    client = app.test_client()
    token = csrf(client)
    for email in ("ana@example.com", "desconocida@example.com"):
        response = client.post(
            "/iniciar-sesion", data={"csrf_token": token, "email": email, "password": "incorrecta"}
        )
        assert response.status_code == 401 and "El correo o la contraseña no son correctos." in response.text
        assert 'value="incorrecta"' not in response.text
    for _ in range(9):
        assert (
            client.post(
                "/iniciar-sesion",
                data={"csrf_token": token, "email": "ana@example.com", "password": "incorrecta"},
            ).status_code
            == 401
        )
    blocked = client.post(
        "/iniciar-sesion",
        data={"csrf_token": token, "email": "ana@example.com", "password": PASSWORD},
        headers={"X-Forwarded-For": "203.0.113.100"},
    )
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) > 0
    restarted = create_app(
        {"TESTING": True, "DATA_DIR": app.config["DATA_DIR"], "SECRET_KEY": app.secret_key}
    )
    retry = restarted.test_client()
    assert (
        retry.post(
            "/iniciar-sesion",
            data={"csrf_token": csrf(retry), "email": "ana@example.com", "password": PASSWORD},
        ).status_code
        == 429
    )
    with app.extensions["auth_store"].connect() as db:
        db.execute("UPDATE auth_limits SET expires_at=0")
    assert (
        retry.post(
            "/iniciar-sesion",
            data={"csrf_token": csrf(retry), "email": "ana@example.com", "password": PASSWORD},
        ).status_code
        == 303
    )


def test_auth_forms_have_a_small_request_limit(app):
    client = app.test_client()
    assert (
        client.post("/registro", data={"csrf_token": csrf(client), "password": "x" * 20000}).status_code
        == 413
    )


def test_reports_notes_exports_and_deletions_are_private(app):
    ana, a = register(app)
    bob, b = register(app, "bob@example.com", "Bob")
    store = app.extensions["audit_store"]
    payload = {
        "archivo": "proyecto-reservado.pdf",
        "puntaje": 65,
        "veredicto": "OK",
        "evidencia": {"Objetivos": "evidencia reservada"},
    }
    ident = store.save_audit(payload, a)
    own = store.save_audit({**payload, "archivo": "trabajo-bob.pdf"}, b)
    assert ident != store.save_audit(payload, b)
    store.review(ident, "reviewed", "nota confidencial de Ana", a)
    created = store.record(ident, a)["created_at"]
    assert store.save_audit(payload, a) == ident
    assert store.record(ident, a)["notes"] == "nota confidencial de Ana"
    assert store.record(ident, a)["created_at"] == created
    for suffix in ("", "/exportar", "/eliminar"):
        assert ana.get(f"/informes/{ident}{suffix}").status_code == 200
        assert bob.get(f"/informes/{ident}{suffix}").status_code == 404
    token = csrf(bob, "/analizar")
    for suffix in ("revision", "eliminar"):
        response = bob.post(
            f"/informes/{ident}/{suffix}",
            data={"csrf_token": token, "status": "reviewed", "notes": "intruso", "owner_id": a},
        )
        assert response.status_code == 404 and "nota confidencial" not in response.text
    for path in ("/", "/informes", "/informes?q=proyecto-reservado", "/informes.csv"):
        assert "trabajo-bob.pdf" not in ana.get(path).text
    # Quita el duplicado propio de Bob antes de comprobar ausencia del archivo de Ana.
    duplicate = store.save_audit(payload, b)
    store.delete_audit(duplicate, b)
    for path in ("/", "/informes", "/informes.csv"):
        assert "proyecto-reservado.pdf" not in bob.get(path).text
    with pytest.raises(ValueError):
        store.record(ident, b)
    with pytest.raises(ValueError):
        store.review(ident, "reviewed", "intruso", b)
    store.delete_audit(ident, b)
    assert store.record(ident, a)["notes"] == "nota confidencial de Ana"
    assert ana.get(f"/informes/{own}").status_code == 404
    assert (
        ana.post(f"/informes/{ident}/eliminar", data={"csrf_token": csrf(ana, "/analizar")}).status_code
        == 303
    )
    assert bob.get(f"/informes/{own}/exportar").status_code == 200


def test_upload_owner_comes_from_session_and_is_not_added_to_library(app, monkeypatch):
    ana, a = register(app)
    bob, b = register(app, "bob@example.com", "Bob")
    monkeypatch.setattr(
        "umsa.web.audit_document",
        lambda source, filename, *args: {
            "archivo": filename,
            "puntaje": 65,
            "veredicto": "OK",
            "fragmento_objetivos": "evidencia privada",
            "fragmento_aplicativo": "desarrollo",
            "fragmento_conclusiones": "conclusiones",
        },
    )
    locations = []
    for client in (ana, bob):
        response = client.post(
            "/analizar",
            data={
                "csrf_token": csrf(client, "/analizar"),
                "owner_id": b,
                "document": (io.BytesIO(b"%PDF-1.7 mismo contenido"), "secreto-estudiantil.pdf"),
            },
        )
        assert response.status_code == 303
        locations.append(response.location)
    assert locations[0] != locations[1]
    assert bob.get(locations[0] + "/exportar").status_code == 404
    assert ana.get(locations[1] + "/exportar").status_code == 404
    assert len(app.extensions["audit_store"].audits(a)) == 1
    assert len(app.extensions["audit_store"].audits(b)) == 1
    for client in (ana, bob):
        assert "secreto-estudiantil.pdf" not in client.get("/biblioteca").text
        assert client.get("/chat/documentos/secreto-estudiantil.pdf").status_code == 404
    assert not list(app.config["DATA_DIR"].glob("*.pdf"))


def test_chat_isolation_including_forged_request_ids_and_ai_history(app, monkeypatch):
    ana, a = register(app)
    bob, b = register(app, "bob@example.com", "Bob")
    generate = Mock(return_value={"answer": "respuesta confidencial", "sources": []})
    monkeypatch.setattr("umsa.chat.load_settings", lambda: Settings(api_key="test-key"))
    monkeypatch.setattr("umsa.chat.chat_with_data", generate)
    monkeypatch.setattr("umsa.chat.document_index", lambda: None)
    ident = secrets.token_hex(16)
    response = ana.post(
        "/chat",
        data={
            "csrf_token": csrf(ana, "/chat"),
            "request_id": ident,
            "question": "pregunta confidencial de Ana",
            "owner_id": b,
        },
    )
    assert response.status_code == 303
    for suffix in ("", "/exportar", "/eliminar"):
        assert bob.get(f"/chat/{ident}{suffix}").status_code == 404
    token = csrf(bob, "/chat")
    for path in ("/chat", f"/chat/{ident}/mensajes", f"/chat/{ident}/eliminar"):
        response = bob.post(
            path,
            data={"csrf_token": token, "request_id": ident, "question": "pregunta intrusa", "owner_id": a},
        )
        assert response.status_code == 404
    assert generate.call_count == 1
    assert "pregunta confidencial de Ana" not in bob.get("/chat").text
    own = secrets.token_hex(16)
    assert (
        bob.post(
            "/chat", data={"csrf_token": token, "request_id": own, "question": "pregunta de Bob"}
        ).status_code
        == 303
    )
    assert generate.call_args.args[4] == []
    assert "pregunta de Bob" not in ana.get("/chat").text
    store = app.extensions["chat_store"]
    for read in (store.conversation, store.turns, store.history, store.delete):
        with pytest.raises(ValueError):
            read(ident, owner_id=b)
    with pytest.raises(ValueError):
        store.claim(ident, secrets.token_hex(16), "intrusa", owner_id=b)
    turn = secrets.token_hex(16)
    lease = store.claim(ident, turn, "seguimiento", owner_id=a)
    with pytest.raises(ChatBusy):
        store.complete(turn, lease, {"answer": "intrusa"}, owner_id=b)
    store.fail(turn, lease, "intrusa", owner_id=b)
    assert store.turns(ident, owner_id=a)[-1]["status"] == "pending"
    store.complete(turn, lease, {"answer": "respuesta de Ana"}, owner_id=a)


def test_legacy_chat_remains_unassigned_and_cli_assignment_is_atomic(tmp_path):
    database = tmp_path / "umsa_auditor.sqlite3"
    ident = secrets.token_hex(16)
    with sqlite3.connect(database) as db:
        db.execute(
            "CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT, scope TEXT, filename TEXT, search_only INTEGER, semantic INTEGER, created_at TEXT, updated_at TEXT)"
        )
        db.execute(
            "INSERT INTO conversations VALUES (?, 'chat antiguo', 'Todo', '', 1, 0, ?, ?)",
            (ident, datetime.now(UTC).isoformat(), datetime.now(UTC).isoformat()),
        )
    app = create_app({"TESTING": True, "DATA_DIR": tmp_path, "SECRET_KEY": "test"})
    client, owner = register(app)
    assert client.get(f"/chat/{ident}").status_code == 404
    assert app.extensions["chat_store"].conversations(owner) == ([], 0)
    runner = app.test_cli_runner()
    failure = runner.invoke(
        args=[
            "asignar-registros",
            "--correo",
            "ana@example.com",
            "--conversacion",
            ident,
            "--informe",
            "no-existe",
        ]
    )
    assert failure.exit_code != 0
    assert client.get(f"/chat/{ident}").status_code == 404
    success = runner.invoke(
        args=["asignar-registros", "--correo", "ana@example.com", "--conversacion", ident]
    )
    assert success.exit_code == 0, success.output
    assert client.get(f"/chat/{ident}").status_code == 200
    assert (
        runner.invoke(
            args=["asignar-registros", "--correo", "ana@example.com", "--conversacion", ident]
        ).exit_code
        != 0
    )
