"""Cuentas reales para las regresiones del producto; el contrato HTTP se prueba en test_auth."""

from umsa.auth_store import SESSION_LIFETIME

PASSWORD = "una frase privada de prueba 2026"


def account(app, email="estudiante@example.com"):
    auth = app.extensions["auth_store"]
    return auth.authenticate(email, PASSWORD) or auth.register("Estudiante", email, PASSWORD)


def signed_in_client(app, email="estudiante@example.com"):
    user = account(app, email)
    client = app.test_client()
    with client.session_transaction() as session:
        session["auth_token"] = app.extensions["auth_store"].new_session(user["id"], SESSION_LIFETIME)
    return client
