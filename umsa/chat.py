"""Integración del asistente existente con el producto Flask."""

from __future__ import annotations

import re
import secrets
from functools import lru_cache

import bleach
from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    g,
    make_response,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from markdown_it import MarkdownIt
from markupsafe import Markup

from umsa.analytics import DatasetCatalog
from umsa.chat_store import ChatBusy
from umsa.data import PDF_DIR, load_benchmark, load_metadata
from umsa.product import reference
from umsa.rag import RAGError, RAGIndex, chat_with_data, knowledge_chunks, load_settings

chat = Blueprint("chat", __name__)
SCOPES = {
    "Todo": "Repositorio y metodología",
    "tesis": "Tesis del repositorio",
    "experimento": "Modelo y metodología",
}


@lru_cache(maxsize=1)
def catalog():
    return DatasetCatalog()


@lru_cache(maxsize=1)
def document_index():
    return RAGIndex(knowledge_chunks(reference()[0], load_benchmark()))


@lru_cache(maxsize=1)
def documents():
    return load_metadata().fillna("").to_dict("records")


def markdown_answer(turn):
    text = turn["answer"]
    for source in turn["sources"]:
        source_id = source.get("id", "")
        if re.fullmatch(r"F\d+", source_id):
            text = text.replace(f"[{source_id}]", f"[{source_id}](#source-{turn['id']}-{source_id})")
    renderer = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table").disable("image")
    rendered = renderer.render(text)
    cleaned = bleach.clean(
        rendered,
        tags={
            "p",
            "br",
            "strong",
            "em",
            "ul",
            "ol",
            "li",
            "blockquote",
            "code",
            "pre",
            "h2",
            "h3",
            "h4",
            "a",
            "table",
            "thead",
            "tbody",
            "tr",
            "th",
            "td",
            "hr",
        },
        attributes={"a": ["href", "title"]},
        protocols={"http", "https"},
        strip=True,
    )
    return Markup(cleaned)


def store():
    return current_app.extensions["chat_store"]


def conversation_or_404(ident):
    try:
        return store().conversation(ident, owner_id=g.user["id"])
    except ValueError:
        abort(404)


def identifier(value):
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        abort(422, description="La solicitud no es válida. Recarga el chat e inténtalo de nuevo.")
    return value


def page(conversation=None, error=None, question="", status=200, options=None):
    settings = load_settings()
    options = options or {
        "scope": "Todo",
        "filename": request.args.get("documento", ""),
        "search_only": False,
        "semantic": False,
    }
    if options["filename"] and options["filename"] not in {d["archivo_pdf"] for d in documents()}:
        abort(404, description="No encontramos ese documento en el repositorio.")
    turns = store().turns(conversation["id"], owner_id=g.user["id"]) if conversation else []
    for turn in turns:
        turn["rendered_answer"] = markdown_answer(turn)
    recent_page = max(1, request.args.get("pagina", 1, type=int))
    recent, total = store().conversations(g.user["id"], page=recent_page)
    return render_template(
        "chat.html",
        title="Asistente IA",
        active="chat.home",
        conversation=conversation,
        turns=turns,
        recent=recent,
        recent_page=recent_page,
        recent_pages=max(1, (total + 19) // 20),
        request_id=secrets.token_hex(16),
        options=conversation or options,
        scopes=SCOPES,
        documents=documents(),
        ai_available=bool(settings.api_key),
        embeddings_available=bool(settings.embedding_key),
        model=settings.model,
        error=error,
        question=question,
        busy=any(t["status"] == "pending" for t in turns),
    ), status


@chat.get("/chat")
def home():
    return page()


@chat.get("/chat/<ident>")
def conversation(ident):
    return page(conversation_or_404(ident))


def answer(conversation, turn_id, question):
    settings = load_settings()
    if not conversation["search_only"] and not settings.api_key:
        return page(
            conversation,
            "El asistente con IA no está configurado. Puedes iniciar una búsqueda de evidencia local.",
            question,
            503,
        )
    lease = None
    try:
        lease = store().claim(conversation["id"], turn_id, question, owner_id=g.user["id"])
        if lease is None:
            return redirect(
                url_for("chat.conversation", ident=conversation["id"]) + f"#turn-{turn_id}", code=303
            )
        if conversation["search_only"]:
            sources, mode = document_index().retrieve(
                question, conversation["scope"], conversation["filename"]
            )
            result = {
                "answer": "Encontré estos fragmentos para que puedas contrastar la pregunta con las fuentes."
                if sources
                else "No encontré fragmentos que coincidan. Prueba con otros términos o con otro ámbito. "
                "Una búsqueda vacía no demuestra que el repositorio carezca de esos datos.",
                "sources": sources,
                "model": "",
                "mode": mode,
                "usage": {},
            }
        else:
            result = chat_with_data(
                question,
                document_index,
                catalog(),
                settings,
                store().history(conversation["id"], owner_id=g.user["id"]),
                scope=conversation["scope"],
                filename=conversation["filename"],
                semantic=bool(conversation["semantic"]),
            )
        store().complete(turn_id, lease, result, owner_id=g.user["id"])
    except ChatBusy as exc:
        return page(conversation, str(exc), question, 409)
    except RAGError as exc:
        if lease:
            store().fail(turn_id, lease, str(exc), owner_id=g.user["id"])
        return page(conversation, str(exc), status=502)
    except Exception as exc:  # noqa: BLE001 - libera el turno sin exponer datos internos del proveedor
        current_app.logger.error("Error del asistente: %s", type(exc).__name__)
        if lease:
            store().fail(
                turn_id,
                lease,
                "No se pudo completar la respuesta. Puedes reintentar esta pregunta.",
                owner_id=g.user["id"],
            )
        return page(
            conversation,
            "No se pudo completar la respuesta. La pregunta se conserva para reintentar.",
            status=502,
        )
    return redirect(url_for("chat.conversation", ident=conversation["id"]) + f"#turn-{turn_id}", code=303)


@chat.post("/chat")
def create():
    question = request.form.get("question", "").strip()
    scope, filename = request.form.get("scope", "Todo"), request.form.get("filename", "")
    search_only = request.form.get("mode", "ai") == "search"
    options = {
        "scope": scope,
        "filename": filename,
        "search_only": search_only,
        "semantic": not search_only and request.form.get("semantic") == "1",
    }
    if scope not in SCOPES or (filename and filename not in {d["archivo_pdf"] for d in documents()}):
        abort(422, description="El ámbito o el documento seleccionado no son válidos.")
    if not question or len(question) > 3000:
        return page(
            error="Escribe una pregunta de entre 1 y 3.000 caracteres.",
            question=question[:3000],
            status=422,
            options=options,
        )
    if not search_only and not load_settings().api_key:
        return page(
            error="El asistente con IA no está configurado. Puedes usar el modo de búsqueda local.",
            question=question,
            status=503,
            options=options,
        )
    ident = identifier(request.form.get("request_id", ""))
    # En un documento concreto se restringen tanto la búsqueda como las herramientas SQL/PDF.
    try:
        conversation = store().create(
            ident,
            question,
            "tesis" if filename else scope,
            filename,
            search_only,
            options["semantic"],
            owner_id=g.user["id"],
        )
    except ValueError:
        abort(404)
    return answer(conversation, ident, question)


@chat.post("/chat/<ident>/mensajes")
def send(ident):
    conversation = conversation_or_404(ident)
    question = request.form.get("question", "").strip()
    if not question or len(question) > 3000:
        return page(conversation, "Escribe una pregunta de entre 1 y 3.000 caracteres.", question[:3000], 422)
    return answer(conversation, identifier(request.form.get("request_id", "")), question)


@chat.get("/chat/<ident>/exportar")
def export(ident):
    import json

    conversation = conversation_or_404(ident)
    payload = {"conversation": conversation, "turns": store().turns(ident, owner_id=g.user["id"])}
    response = make_response(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    response.headers["Content-Type"] = "application/json; charset=utf-8"
    response.headers["Content-Disposition"] = f'attachment; filename="conversacion-{ident}.json"'
    return response


@chat.get("/chat/documentos/<filename>")
def document_pdf(filename):
    if filename not in {doc["archivo_pdf"] for doc in documents()}:
        abort(404)
    path = (PDF_DIR / filename).resolve()
    if path.parent != PDF_DIR.resolve() or not path.is_file():
        abort(404, description="El PDF no está disponible en esta instalación.")
    return send_file(path, as_attachment=True, download_name=filename)


@chat.get("/chat/<ident>/eliminar")
def confirm_delete(ident):
    return render_template(
        "chat_delete.html",
        title="Eliminar conversación",
        active="chat.home",
        conversation=conversation_or_404(ident),
    )


@chat.post("/chat/<ident>/eliminar")
def delete(ident):
    conversation_or_404(ident)
    try:
        store().delete(ident, owner_id=g.user["id"])
    except ChatBusy as exc:
        return page(conversation_or_404(ident), str(exc), status=409)
    flash("Conversación eliminada.")
    return redirect(url_for("chat.home"), code=303)
