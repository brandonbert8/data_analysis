"""Contrato HTTP y recorrido completo del producto Flask con el corpus real."""

import io
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from auth_helpers import account, signed_in_client
from pypdf import PdfWriter

from umsa.data import PDF_DIR
from umsa.product import reference, score_components
from umsa.web import create_app


@pytest.fixture
def application(tmp_path):
    return create_app({"TESTING": True, "DATA_DIR": tmp_path, "SECRET_KEY": "test-secret"})


@pytest.fixture
def client(application):
    return signed_in_client(application)


def token(client):
    client.get("/analizar")
    with client.session_transaction() as session:
        return session["csrf"]


@pytest.fixture(scope="module")
def analyzed(tmp_path_factory):
    app = create_app({"TESTING": True, "DATA_DIR": tmp_path_factory.mktemp("reports"), "SECRET_KEY": "test"})
    c = signed_in_client(app)
    csrf = token(c)
    with (PDF_DIR / "46610.pdf").open("rb") as stream:
        response = c.post("/analizar", data={"csrf_token": csrf, "document": (stream, "46610.pdf")})
    assert response.status_code == 303
    return app, c, response.headers["Location"].split("/")[-1]


def test_all_product_pages_render_without_remote_calls(client, monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("El producto no debe usar la red")

    monkeypatch.setattr("requests.sessions.Session.request", offline)
    for path in ["/", "/analizar", "/informes", "/biblioteca", "/modelo", "/biblioteca/46610"]:
        response = client.get(path)
        assert response.status_code == 200, path
        assert b'lang="es"' in response.data
        assert b'id="contenido"' in response.data
        assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    assert client.get("/salud").json == {"status": "ok"}
    assert "No encontramos esta" in client.get("/no-existe").text
    assert client.get("/static/app.css").status_code == 200


def test_search_pagination_and_reference_download(client):
    page = client.get("/biblioteca?q=inventario&anio=2025")
    assert "Seshirya" in page.text
    assert "No encontramos coincidencias" in client.get("/biblioteca?q=zzzzzzzzzz").text
    first = client.get("/biblioteca")
    second = client.get("/biblioteca?pagina=2")
    pattern = r'href="/biblioteca/(\d+)"'
    assert not set(re.findall(pattern, first.text)) & set(re.findall(pattern, second.text))
    assert client.get("/biblioteca?pagina=-20").status_code == 200
    assert client.get("/biblioteca?pagina=no-numero").status_code == 200
    assert client.get("/biblioteca/../../.env/pdf").status_code == 404
    assert client.get("/biblioteca/46610/pdf").data.startswith(b"%PDF-")
    assert client.get("/biblioteca/desconocida").status_code == 404


def test_upload_requires_csrf_and_valid_pdf(client):
    assert client.post("/analizar").status_code == 400
    csrf = token(client)
    assert client.post("/analizar", data={"csrf_token": csrf}).status_code == 422
    for filename, content in [
        ("test.txt", b"test"),
        ("test.pdf", b"not a PDF"),
        ("bad.pdf", b"%PDF-1.7 invalid"),
    ]:
        response = client.post(
            "/analizar", data={"csrf_token": csrf, "document": (io.BytesIO(content), filename)}
        )
        assert response.status_code == 422
        assert 'id="upload-error"' in response.text
    assert client.post("/analizar", data={"csrf_token": "wrong"}).status_code == 400
    assert client.post("/analizar", data={"csrf_token": "sesión inválida"}).status_code == 400


def test_rejects_scanned_encrypted_and_oversize_pdf(client, application):
    csrf = token(client)
    for encrypted in [False, True]:
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        if encrypted:
            writer.encrypt("password")
        stream = io.BytesIO()
        writer.write(stream)
        stream.seek(0)
        response = client.post("/analizar", data={"csrf_token": csrf, "document": (stream, "blank.pdf")})
        assert response.status_code == 422
        assert "contraseña" in response.text if encrypted else "OCR" in response.text
    application.config["MAX_CONTENT_LENGTH"] = 100
    assert (
        client.post(
            "/analizar", data={"csrf_token": csrf, "document": (io.BytesIO(b"x" * 500), "large.pdf")}
        ).status_code
        == 413
    )


def test_real_pdf_report_is_explainable_and_persistent(analyzed):
    app, c, ident = analyzed
    report = c.get(f"/informes/{ident}")
    assert report.status_code == 200
    assert "Estructura del documento" in report.text
    assert "Tesis relacionadas" in report.text
    record = app.extensions["audit_store"].record(ident, owner_id=account(app)["id"])
    payload = record["payload"]
    assert 0 <= payload["puntaje"] <= 100
    assert round(sum(item["points"] for item in score_components(payload)), 2) == pytest.approx(
        payload["puntaje"], abs=0.02
    )
    assert payload["evidencia"]["Objetivos"]
    assert "_texto" not in payload
    assert len(payload["referencia"]) == 64
    assert not list(app.extensions["audit_store"].root.glob("*.pdf"))
    export = c.get(f"/informes/{ident}/exportar")
    assert export.json["payload"]["puntaje"] == payload["puntaje"]
    assert "attachment" in export.headers["Content-Disposition"]
    assert c.get("/informes").status_code == 200
    assert c.get("/").status_code == 200
    assert "46610.pdf" in c.get("/informes.csv").text


def test_review_notes_are_escaped_and_survive_restart(analyzed):
    app, c, ident = analyzed
    csrf = token(c)
    notes = '<script>alert("test")</script>'
    response = c.post(
        f"/informes/{ident}/revision", data={"csrf_token": csrf, "status": "reviewed", "notes": notes}
    )
    assert response.status_code == 303
    assert notes not in c.get(f"/informes/{ident}").text
    assert "&lt;script&gt;" in c.get(f"/informes/{ident}").text
    restarted = create_app({"TESTING": True, "DATA_DIR": app.config["DATA_DIR"], "SECRET_KEY": "test"})
    record = restarted.extensions["audit_store"].record(ident, owner_id=account(app)["id"])
    assert record["status"] == "reviewed" and record["notes"] == notes
    assert (
        c.post(f"/informes/{ident}/revision", data={"csrf_token": csrf, "status": "invalid"}).status_code
        == 422
    )
    assert (
        c.post(
            f"/informes/{ident}/revision", data={"csrf_token": csrf, "status": "pending", "notes": "x" * 5001}
        ).status_code
        == 422
    )


def test_deletion_requires_post_and_does_not_affect_corpus(client, application):
    store = application.extensions["audit_store"]
    ident = store.save_audit(
        {"archivo": "test.pdf", "puntaje": 65, "veredicto": "ok"}, owner_id=account(application)["id"]
    )
    store.review(ident, "reviewed", "Observación", owner_id=account(application)["id"])
    assert client.get(f"/informes/{ident}/eliminar").status_code == 200
    assert store.record(ident, owner_id=account(application)["id"])
    assert client.post(f"/informes/{ident}/eliminar").status_code == 400
    assert client.post(f"/informes/{ident}/eliminar", data={"csrf_token": token(client)}).status_code == 303
    assert store.audits(owner_id=account(application)["id"]) == []
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM audit_reviews").fetchone()[0] == 0
    assert client.get(f"/informes/{ident}").status_code == 404
    assert len(reference()[0]) == 70


def test_legacy_registry_deduplicates_and_preserves_reviews(application, client):
    store = application.extensions["audit_store"]
    payload = {"archivo": "=formula.pdf", "puntaje": 68.5, "veredicto": "ACEPTABLE", "diagnosticos": []}
    ident = store.save_audit(payload, owner_id=account(application)["id"])
    created = store.record(ident, owner_id=account(application)["id"])["created_at"]
    store.review(ident, "reviewed", "Validado", owner_id=account(application)["id"])
    assert store.save_audit(payload, owner_id=account(application)["id"]) == ident
    assert store.record(ident, owner_id=account(application)["id"])["created_at"] == created
    assert store.record(ident, owner_id=account(application)["id"])["notes"] == "Validado"
    assert client.get(f"/informes/{ident}").status_code == 200
    assert "'=formula.pdf" in client.get("/informes.csv").text
    assert "No encontramos coincidencias" in client.get("/informes?q=missing").text


def test_secret_is_persistent_across_concurrent_app_factories(tmp_path):
    def build(_):
        return create_app({"DATA_DIR": tmp_path}).secret_key

    with ThreadPoolExecutor(max_workers=3) as pool:
        keys = list(pool.map(build, range(3)))
    assert len(set(keys)) == 1
    assert len(keys[0]) >= 32


def test_reference_analysis_endpoint_uses_registered_pdf(client, monkeypatch):
    seen = []

    def analyze(source, filename, *args):
        seen.append((source, filename))
        return {
            "archivo": filename,
            "puntaje": 65,
            "veredicto": "OK",
            "fragmento_objetivos": "a",
            "fragmento_aplicativo": "b",
            "fragmento_conclusiones": "c",
        }

    monkeypatch.setattr("umsa.web.audit_document", analyze)
    response = client.post("/biblioteca/46610/analizar", data={"csrf_token": token(client)})
    assert response.status_code == 303
    assert seen[0] == ((PDF_DIR / "46610.pdf").resolve(), "46610.pdf")


def test_report_export_remains_valid_json_with_missing_metrics(client, application):
    store = application.extensions["audit_store"]
    ident = store.save_audit(
        {
            "archivo": "incompleto.pdf",
            "puntaje": 30,
            "veredicto": "Revisar",
            "coh_aplicativo": float("nan"),
            "burstiness": float("inf"),
        },
        owner_id=account(application)["id"],
    )
    result = client.get(f"/informes/{ident}/exportar")
    assert json.loads(result.data)["payload"]["coh_aplicativo"] is None
    assert client.get(f"/informes/{ident}").status_code == 200


def test_existing_sqlite_database_is_upgraded_without_data_loss(tmp_path):
    database = tmp_path / "umsa_auditor.sqlite3"
    payload = {"archivo": "anterior.pdf", "puntaje": 68, "veredicto": "ACEPTABLE"}
    with sqlite3.connect(database) as db:
        db.execute(
            "CREATE TABLE audits (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
            "filename TEXT NOT NULL, score REAL NOT NULL, verdict TEXT NOT NULL, "
            "pipeline_version INTEGER NOT NULL, payload TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO audits VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("old-id", "2026-01-01T12:00:00+00:00", "anterior.pdf", 68, "ACEPTABLE", 1, json.dumps(payload)),
        )
    app = create_app({"TESTING": True, "DATA_DIR": tmp_path, "SECRET_KEY": "test"})
    store = app.extensions["audit_store"]
    c = signed_in_client(app)
    assert c.get("/informes/old-id").status_code == 404
    assert store.audits(owner_id=account(app)["id"]) == []
    with store.connect() as db:
        row = db.execute(
            "SELECT payload, pipeline_version, owner_id FROM audits WHERE id='old-id'"
        ).fetchone()
        assert json.loads(row[0]) == payload and row[1] == 1 and row[2] is None
    result = app.test_cli_runner().invoke(
        args=["asignar-registros", "--correo", "estudiante@example.com", "--informe", "old-id"]
    )
    assert result.exit_code == 0, result.output
    assert store.record("old-id", owner_id=account(app)["id"])["payload"] == payload
    assert store.record("old-id", owner_id=account(app)["id"])["pipeline_version"] == 1
    store.review("old-id", "reviewed", "Revisión recuperada", owner_id=account(app)["id"])
    assert store.record("old-id", owner_id=account(app)["id"])["notes"] == "Revisión recuperada"
    assert c.get("/informes/old-id").status_code == 200
