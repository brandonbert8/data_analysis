"""Recorrido del asistente Flask: RAG, persistencia, aislamiento y errores."""

import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from auth_helpers import account, signed_in_client

from umsa.chat import markdown_answer
from umsa.chat_store import ChatBusy
from umsa.rag import RAGError, Settings
from umsa.web import create_app


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr("umsa.chat.load_settings", lambda: Settings(api_key="test-api-secret"))
    return create_app({"TESTING": True, "DATA_DIR": tmp_path, "SECRET_KEY": "test-session"})


@pytest.fixture
def client(app):
    return signed_in_client(app)


@pytest.fixture
def sources():
    return [
        {
            "id": "F1",
            "kind": "consulta",
            "title": "Benchmark",
            "source": "benchmark.csv",
            "offset": 0,
            "sql": "SELECT Modelo FROM benchmark",
            "rows": [{"Modelo": "Random Forest", "AUC": 0.5224}],
            "text": "Random Forest: 0.5224",
        }
    ]


def form(client, **options):
    client.get("/chat")
    with client.session_transaction() as session:
        csrf = session["csrf"]
    return {
        "csrf_token": csrf,
        "request_id": secrets.token_hex(16),
        "question": "¿Qué AUC obtuvo Random Forest?",
        "scope": "Todo",
        "mode": "ai",
        **options,
    }


def test_chat_navigation_is_local_and_uses_existing_configuration(client, monkeypatch):
    remote = Mock(side_effect=AssertionError("GET no debe llamar al proveedor"))
    monkeypatch.setattr("umsa.rag.openrouter_request", remote)
    assert "Asistente IA" in client.get("/analizar").text
    page = client.get("/chat")
    assert page.status_code == 200
    assert "test-api-secret" not in page.text
    assert "OPENROUTER_API_KEY" not in page.text
    assert "openai/gpt-4o-mini" not in page.text  # El modelo aparece después de responder.
    assert 'value="46610.pdf"' in client.get("/chat?documento=46610.pdf").text
    assert client.get("/chat?documento=../../.env").status_code == 404
    assert client.get("/chat/documentos/46610.pdf").data.startswith(b"%PDF-")
    assert client.get("/chat/documentos/secrets.pdf").status_code == 404
    remote.assert_not_called()


def test_ai_chat_runs_original_tools_and_renders_sources(client, app, monkeypatch):
    remote = Mock(
        side_effect=[
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "sql",
                                    "type": "function",
                                    "function": {
                                        "name": "consultar_datasets",
                                        "arguments": json.dumps(
                                            {
                                                "sql": 'SELECT "Modelo", "ROC-AUC" FROM benchmark WHERE "Modelo" = \'Random Forest\''
                                            }
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [{"message": {"content": "Random Forest obtuvo **0.5224** de ROC-AUC [F1]."}}],
                "usage": {"total_tokens": 120},
            },
        ]
    )
    monkeypatch.setattr("umsa.rag.openrouter_request", remote)
    response = client.post("/chat", data=form(client))
    assert response.status_code == 303
    url = response.headers["Location"]
    page = client.get(url)
    assert page.status_code == 200 and "0.5224" in page.text
    assert "<strong>0.5224</strong>" in page.text
    assert 'href="#source-' in page.text and "Consulta utilizada" in page.text
    ident = url.split("/")[-1].split("#")[0]
    stored = app.extensions["chat_store"].turns(ident, owner_id=account(app)["id"])[0]
    assert stored["status"] == "complete" and stored["sources"][0]["rows"][0]["ROC-AUC"] == 0.5224
    assert stored["usage"]["total_tokens"] == 120
    export = client.get(f"/chat/{ident}/exportar")
    assert export.json["turns"][0]["answer"].startswith("Random Forest")
    assert "test-api-secret" not in export.text
    assert "lease" not in export.text and "attachment;" in export.headers["Content-Disposition"]


def test_followups_keep_sources_and_survive_restart(client, app, sources, monkeypatch):
    generate = Mock(return_value={"answer": "Resultado [F1]", "sources": sources, "model": "test-model"})
    monkeypatch.setattr("umsa.chat.chat_with_data", generate)
    first = form(client)
    response = client.post("/chat", data=first)
    ident = first["request_id"]
    assert response.status_code == 303
    second = form(client, question="¿Y el siguiente modelo?")
    assert client.post(f"/chat/{ident}/mensajes", data=second).status_code == 303
    history = generate.call_args.args[4]
    assert [message["role"] for message in history] == ["user", "assistant"]
    assert history[1]["sources"] == sources
    restarted = create_app(
        {"TESTING": True, "DATA_DIR": app.config["DATA_DIR"], "SECRET_KEY": "test-session"}
    )
    saved = restarted.extensions["chat_store"].turns(ident, owner_id=account(app)["id"])
    assert len(saved) == 2 and saved[1]["question"] == "¿Y el siguiente modelo?"
    assert signed_in_client(restarted).get(f"/chat/{ident}").status_code == 200
    other = form(client, question="Nueva conversación")
    client.post("/chat", data=other)
    assert generate.call_args.args[4] == []


def test_local_evidence_mode_makes_no_external_calls(client, app, sources, monkeypatch):
    monkeypatch.setattr("umsa.chat.load_settings", lambda: Settings())
    generate = Mock(side_effect=AssertionError("No se debe generar con IA"))
    monkeypatch.setattr("umsa.chat.chat_with_data", generate)
    index = Mock()
    index.retrieve.return_value = (sources, "léxica TF-IDF")
    monkeypatch.setattr("umsa.chat.document_index", lambda: index)
    data = form(client, mode="search", semantic="1", filename="46610.pdf")
    response = client.post("/chat", data=data)
    assert response.status_code == 303
    saved = app.extensions["chat_store"].conversation(data["request_id"], owner_id=account(app)["id"])
    assert saved["search_only"] == 1 and saved["semantic"] == 0 and saved["scope"] == "tesis"
    index.retrieve.assert_called_once_with(data["question"], "tesis", "46610.pdf")
    generate.assert_not_called()


def test_ai_unavailable_does_not_create_empty_conversations(client, app, monkeypatch):
    monkeypatch.setattr("umsa.chat.load_settings", lambda: Settings())
    data = form(client)
    response = client.post("/chat", data=data)
    assert response.status_code == 503 and "modo de búsqueda local" in response.text
    assert data["question"] in response.text
    assert app.extensions["chat_store"].conversations(owner_id=account(app)["id"])[1] == 0


def test_pdf_scope_and_semantic_settings_are_preserved(client, app, sources, monkeypatch):
    generate = Mock(return_value={"answer": "Resultado [F1]", "sources": sources})
    monkeypatch.setattr("umsa.chat.chat_with_data", generate)
    data = form(client, filename="46610.pdf", semantic="1")
    assert client.post("/chat", data=data).status_code == 303
    assert generate.call_args.kwargs == {"scope": "tesis", "filename": "46610.pdf", "semantic": True}
    assert client.post("/chat", data=form(client, filename="../../.env")).status_code == 422
    assert client.post("/chat", data=form(client, scope="unsafe")).status_code == 422


def test_invalid_and_repeated_requests_do_not_call_the_model_twice(client, app, sources, monkeypatch):
    generate = Mock(return_value={"answer": "Respuesta [F1]", "sources": sources})
    monkeypatch.setattr("umsa.chat.chat_with_data", generate)
    assert client.post("/chat").status_code == 400
    assert client.post("/chat", data=form(client, question=" ")).status_code == 422
    assert client.post("/chat", data=form(client, question="x" * 3001)).status_code == 422
    assert client.post("/chat", data=form(client, request_id="invalid")).status_code == 422
    data = form(client)
    assert client.post("/chat", data=data).status_code == 303
    assert client.post("/chat", data=data).status_code == 303
    assert generate.call_count == 1
    assert len(app.extensions["chat_store"].turns(data["request_id"], owner_id=account(app)["id"])) == 1


def test_provider_failure_is_saved_and_can_be_retried(client, app, sources, monkeypatch):
    generate = Mock(
        side_effect=[
            RAGError("OpenRouter no tiene saldo suficiente para esta consulta."),
            {"answer": "Reintento correcto [F1]", "sources": sources},
        ]
    )
    monkeypatch.setattr("umsa.chat.chat_with_data", generate)
    data = form(client)
    response = client.post("/chat", data=data)
    assert response.status_code == 502 and "Reintentar pregunta" in response.text
    ident = data["request_id"]
    assert app.extensions["chat_store"].turns(ident, owner_id=account(app)["id"])[0]["status"] == "failed"
    assert client.post(f"/chat/{ident}/mensajes", data=data).status_code == 303
    assert len(app.extensions["chat_store"].turns(ident, owner_id=account(app)["id"])) == 1
    assert app.extensions["chat_store"].turns(ident, owner_id=account(app)["id"])[0]["status"] == "complete"


def test_unexpected_failure_does_not_expose_secrets(client, app, monkeypatch):
    monkeypatch.setattr("umsa.chat.chat_with_data", Mock(side_effect=RuntimeError("secret-upstream-token")))
    data = form(client)
    response = client.post("/chat", data=data)
    assert response.status_code == 502
    assert "secret-upstream-token" not in response.text
    assert "secret-upstream-token" not in client.get(f"/chat/{data['request_id']}/exportar").text


def test_answer_markdown_and_sources_cannot_execute_html(client, sources, monkeypatch):
    malicious = "<script>alert(1)</script> [link](javascript:alert(1)) ![tracker](https://tracker.example/a)"
    sources[0]["rows"] = [{"html": '<img src=x onerror="alert(2)">'}]
    monkeypatch.setattr(
        "umsa.chat.chat_with_data", Mock(return_value={"answer": malicious, "sources": sources})
    )
    data = form(client, question='<img src=x onerror="alert(3)">')
    client.post("/chat", data=data)
    html = client.get(f"/chat/{data['request_id']}").text
    assert "<script>alert" not in html and "<img src=" not in html
    assert 'href="javascript:' not in html
    assert "&lt;img" in html
    assert 'src="https://tracker' not in html
    safe = markdown_answer({"id": "test", "answer": "| A | B |\n|---|---|\n|1|2|", "sources": []})
    assert "<table>" in safe


def test_chat_delete_requires_confirmation_and_cascades(client, app, sources, monkeypatch):
    monkeypatch.setattr("umsa.chat.chat_with_data", Mock(return_value={"answer": "OK", "sources": sources}))
    data = form(client)
    client.post("/chat", data=data)
    ident = data["request_id"]
    assert client.get(f"/chat/{ident}/eliminar").status_code == 200
    assert app.extensions["chat_store"].conversation(ident, owner_id=account(app)["id"])
    assert client.post(f"/chat/{ident}/eliminar").status_code == 400
    assert client.post(f"/chat/{ident}/eliminar", data=data).status_code == 303
    assert client.get(f"/chat/{ident}").status_code == 404
    assert client.get(f"/chat/{ident}/exportar").status_code == 404
    with app.extensions["chat_store"].connect() as db:
        assert db.execute("SELECT count(*) FROM chat_turns").fetchone()[0] == 0


def test_concurrent_turns_are_serialized_and_expired_turns_can_retry(app):
    store = app.extensions["chat_store"]
    ident = secrets.token_hex(16)
    store.create(ident, "Pregunta", "Todo", "", False, False, owner_id=account(app)["id"])
    turn_id = secrets.token_hex(16)

    def claim(_):
        try:
            return store.claim(ident, turn_id, "Pregunta", owner_id=account(app)["id"])
        except ChatBusy:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        leases = list(pool.map(claim, range(2)))
    assert sum(lease is not None for lease in leases) == 1
    with pytest.raises(ChatBusy):
        store.claim(ident, secrets.token_hex(16), "Segunda pregunta", owner_id=account(app)["id"])
    with pytest.raises(ChatBusy):
        store.delete(ident, owner_id=account(app)["id"])
    with store.connect() as db:
        db.execute(
            "UPDATE chat_turns SET started_at=?", ((datetime.now(UTC) - timedelta(minutes=16)).isoformat(),)
        )
    assert store.turns(ident, owner_id=account(app)["id"])[0]["status"] == "failed"
    lease = store.claim(ident, turn_id, "Pregunta", owner_id=account(app)["id"])
    with pytest.raises(ChatBusy):
        store.complete(
            turn_id,
            next(value for value in leases if value),
            {"answer": "Respuesta tardía"},
            owner_id=account(app)["id"],
        )
    store.complete(turn_id, lease, {"answer": "Respuesta vigente"}, owner_id=account(app)["id"])
    assert store.turns(ident, owner_id=account(app)["id"])[0]["answer"] == "Respuesta vigente"


def test_other_conversation_cannot_reuse_a_turn_id(app):
    store = app.extensions["chat_store"]
    a, b, turn = (secrets.token_hex(16) for _ in range(3))
    for ident in (a, b):
        store.create(ident, "Pregunta", "Todo", "", False, False, owner_id=account(app)["id"])
    lease = store.claim(a, turn, "Pregunta", owner_id=account(app)["id"])
    store.complete(turn, lease, {"answer": "Respuesta A"}, owner_id=account(app)["id"])
    with pytest.raises(ChatBusy):
        store.claim(b, turn, "Pregunta", owner_id=account(app)["id"])
