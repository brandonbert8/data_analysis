"""Aplicación Flask con vistas Jinja y registro SQLite compatible con la app anterior."""

from __future__ import annotations

import csv
import hmac
import io
import json
import os
import secrets
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    flash,
    g,
    make_response,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from pypdf.errors import PyPdfError
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from umsa.audit import audit_document, audit_to_json
from umsa.auth import auth, register_commands, require_account
from umsa.auth_store import SESSION_LIFETIME
from umsa.chat import chat, markdown_answer
from umsa.chat_store import ChatStore
from umsa.data import PDF_DIR, ROOT, SECTION_LABELS
from umsa.product import (
    assessment,
    model_statistics,
    number,
    reference,
    report_metrics,
    score_components,
    similarity_index,
)
from umsa.rag import RAGError, load_settings, suggest_report_improvements
from umsa.storage import AuditStore

MAX_PDF_BYTES = 50 * 1024 * 1024


def _secret(root):
    configured = os.environ.get("SECRET_KEY")
    if configured:
        return configured
    # Un único secreto persistente funciona también con varios procesos WSGI.
    path = root / ".session-key"
    candidate = secrets.token_hex(32)
    temporary = root / f".session-key-{secrets.token_hex(8)}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(candidate)
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        return path.read_text().strip()
    finally:
        temporary.unlink(missing_ok=True)


def create_app(config=None):
    load_dotenv(ROOT / ".env")
    app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
    app.config.from_mapping(
        DATA_DIR=os.environ.get("UMSA_DATA_DIR", str(ROOT / "runtime")),
        MAX_CONTENT_LENGTH=MAX_PDF_BYTES + 1024 * 1024,
        MAX_FORM_MEMORY_SIZE=1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("UMSA_COOKIE_SECURE", "0") == "1",
        PERMANENT_SESSION_LIFETIME=SESSION_LIFETIME,
        SESSION_REFRESH_EACH_REQUEST=False,
    )
    if config:
        app.config.update(config)
    if os.environ.get("UMSA_TRUST_PROXY") == "1":
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
    store = AuditStore(app.config["DATA_DIR"])
    app.config["SECRET_KEY"] = app.config.get("SECRET_KEY") or _secret(store.root)
    app.extensions["audit_store"] = store
    app.extensions["auth_store"] = store.auth
    app.extensions["chat_store"] = ChatStore(store.database)
    app.register_blueprint(auth)
    app.register_blueprint(chat)
    app.before_request(require_account)
    register_commands(app)
    app.jinja_env.filters["number"] = number

    @app.template_filter("localdate")
    def localdate(value):
        return (
            datetime.fromisoformat(value).astimezone(ZoneInfo("America/La_Paz")).strftime("%d/%m/%Y · %H:%M")
        )

    @app.context_processor
    def common():
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return {
            "csrf_token": session["csrf"],
            "current_user": g.get("user"),
            "section_labels": SECTION_LABELS,
            "assessment": assessment,
            "review_labels": {"pending": "Pendiente", "reviewed": "Revisado"},
        }

    @app.before_request
    def csrf():
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            expected, received = session.get("csrf", ""), request.form.get("csrf_token", "")
            if not expected or not hmac.compare_digest(expected.encode(), received.encode()):
                abort(
                    400,
                    description="La sesión del formulario venció. Recarga la página e inténtalo de nuevo.",
                )

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
        )
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        return response

    def record_or_404(ident):
        try:
            return store.record(ident, g.user["id"])
        except ValueError:
            abort(404)

    def thesis_or_404(ident):
        corpus, _ = reference()
        rows = corpus.loc[corpus.id.astype(str).eq(ident)]
        if rows.empty:
            abort(404)
        return rows.iloc[0]

    def pdf_path(row):
        path = (PDF_DIR / row.archivo_pdf).resolve()
        if path.parent != PDF_DIR.resolve() or not path.is_file():
            abort(404, description="El PDF de esta tesis no está disponible.")
        return path

    @app.get("/")
    def dashboard():
        rows = store.audits(g.user["id"])
        return render_template(
            "dashboard.html",
            title="Panel de revisión",
            active="dashboard",
            rows=rows[:5],
            total=len(rows),
            pending=sum(r["status"] == "pending" for r in rows),
            reviewed=sum(r["status"] == "reviewed" for r in rows),
            stats=model_statistics(),
        )

    @app.get("/analizar")
    def new_audit():
        return render_template("upload.html", title="Analizar documento", active="new_audit")

    def run_audit(source, filename, source_kind):
        corpus, percentiles = reference()
        audit = audit_document(source, filename, corpus, similarity_index(), percentiles)
        payload = audit_to_json(audit)
        payload["origen"] = source_kind
        payload["referencia"] = model_statistics()["fingerprint"]
        # Conservamos sólo evidencia breve, no el texto completo ni el PDF subido.
        payload["evidencia"] = {
            label: audit[key]
            for label, key in [
                ("Objetivos", "fragmento_objetivos"),
                ("Desarrollo", "fragmento_aplicativo"),
                ("Conclusiones", "fragmento_conclusiones"),
            ]
        }
        ident = store.save_audit(payload, g.user["id"])
        return redirect(url_for("report", ident=ident), code=303)

    @app.post("/analizar")
    def upload_audit():
        uploaded = request.files.get("document")
        error = None
        if not uploaded or not uploaded.filename:
            error = "Selecciona un documento PDF para continuar."
        elif not uploaded.filename.lower().endswith(".pdf"):
            error = "El archivo debe tener extensión .pdf."
        if error:
            return render_template(
                "upload.html", title="Analizar documento", active="new_audit", error=error
            ), 422
        content = uploaded.read(MAX_PDF_BYTES + 1)
        if len(content) > MAX_PDF_BYTES:
            abort(413)
        if b"%PDF-" not in content[:1024]:
            return render_template(
                "upload.html",
                title="Analizar documento",
                active="new_audit",
                error="El archivo no contiene un PDF válido.",
            ), 422
        filename = uploaded.filename.replace("\\", "/").rsplit("/", 1)[-1][:200]
        try:
            return run_audit(content, filename, "Documento subido")
        except (PyPdfError, ValueError, OSError) as exc:
            app.logger.info("PDF rechazado: %s", type(exc).__name__)
            message = (
                str(exc)
                if isinstance(exc, ValueError)
                else "No se pudo leer el PDF. Prueba con una copia válida sin contraseña."
            )
            return render_template(
                "upload.html", title="Analizar documento", active="new_audit", error=message
            ), 422

    @app.get("/informes")
    def history():
        query = request.args.get("q", "").strip()[:200]
        status = request.args.get("estado", "")
        rows = [
            row
            for row in store.audits(g.user["id"])
            if query.casefold() in row["filename"].casefold() and (not status or row["status"] == status)
        ]
        page = max(1, request.args.get("pagina", 1, type=int))
        pages = max(1, (len(rows) + 11) // 12)
        page = min(page, pages)
        return render_template(
            "history.html",
            title="Historial de informes",
            active="history",
            q=query,
            status=status,
            rows=rows[(page - 1) * 12 : page * 12],
            total=len(rows),
            page=page,
            pages=pages,
        )

    def report_page(record, ai_error=None, ai_generated=False, status=200):
        audit = record["payload"]
        corpus, _ = reference()
        thesis_ids = dict(zip(corpus.archivo_pdf, corpus.id.astype(str), strict=True))
        answer = audit.get("ai_suggestions", "")
        return render_template(
            "report.html",
            title=f"Informe · {audit['archivo']}",
            active="history",
            record=record,
            audit=audit,
            metrics=report_metrics(audit),
            components=score_components(audit),
            thesis_ids=thesis_ids,
            ai_available=bool(load_settings().api_key),
            ai_error=ai_error,
            ai_generated=ai_generated,
            ai_feedback=markdown_answer({"answer": answer, "sources": []}) if answer else None,
        ), status

    @app.get("/informes/<ident>")
    def report(ident):
        return report_page(record_or_404(ident))

    @app.post("/informes/<ident>/sugerencias")
    def report_suggestions(ident):
        record = record_or_404(ident)
        settings = load_settings()
        if not settings.api_key:
            return report_page(
                record,
                ai_error="El asistente IA todavía no está conectado en esta instalación.",
                status=503,
            )
        try:
            suggestions = suggest_report_improvements(record["payload"], settings)
            store.save_ai_suggestions(ident, suggestions, g.user["id"])
        except RAGError as exc:
            return report_page(record, ai_error=str(exc), status=502)
        except ValueError:
            abort(404)
        record["payload"]["ai_suggestions"] = suggestions
        return report_page(record, ai_generated=True)

    @app.post("/informes/<ident>/revision")
    def review(ident):
        record_or_404(ident)
        try:
            store.review(ident, request.form.get("status", ""), request.form.get("notes", ""), g.user["id"])
        except ValueError as exc:
            abort(422, description=str(exc))
        flash("Revisión guardada.")
        return redirect(url_for("report", ident=ident) + "#revision", code=303)

    @app.get("/informes/<ident>/exportar")
    def export_report(ident):
        record = record_or_404(ident)
        response = make_response(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
        response.headers["Content-Type"] = "application/json; charset=utf-8"
        response.headers["Content-Disposition"] = f'attachment; filename="informe-{ident}.json"'
        return response

    @app.get("/informes/<ident>/eliminar")
    def confirm_delete(ident):
        return render_template(
            "delete.html", title="Eliminar informe", active="history", record=record_or_404(ident)
        )

    @app.post("/informes/<ident>/eliminar")
    def delete_report(ident):
        record_or_404(ident)
        store.delete_audit(ident, g.user["id"])
        flash("Informe eliminado del historial.")
        return redirect(url_for("history"), code=303)

    @app.get("/biblioteca")
    def library():
        corpus, _ = reference()
        query = request.args.get("q", "").strip()[:200]
        year = request.args.get("anio", "")
        frame = corpus
        if query:
            text = frame[["titulo", "autores", "tutores"]].agg(" ".join, axis=1)
            frame = frame.loc[
                text.str.normalize("NFKD")
                .str.encode("ascii", "ignore")
                .str.decode("ascii")
                .str.contains(_normalize(query), case=False, regex=False)
            ]
        if year:
            frame = frame.loc[frame.fecha.astype(str).eq(year)]
        page = max(1, request.args.get("pagina", 1, type=int))
        pages = max(1, (len(frame) + 11) // 12)
        page = min(page, pages)
        rows = frame.iloc[(page - 1) * 12 : page * 12].to_dict("records")
        return render_template(
            "library.html",
            title="Biblioteca de referencia",
            active="library",
            rows=rows,
            total=len(frame),
            q=query,
            year=year,
            page=page,
            pages=pages,
            years=sorted(corpus.fecha.dropna().astype(int).unique(), reverse=True),
        )

    @app.get("/biblioteca/<ident>")
    def thesis(ident):
        row = thesis_or_404(ident)
        return render_template(
            "thesis.html",
            title=row.titulo,
            active="library",
            thesis=row,
            pdf_available=(PDF_DIR / row.archivo_pdf).is_file(),
        )

    @app.get("/biblioteca/<ident>/pdf")
    def thesis_pdf(ident):
        row = thesis_or_404(ident)
        return send_file(pdf_path(row), as_attachment=True, download_name=row.archivo_pdf)

    @app.post("/biblioteca/<ident>/analizar")
    def thesis_audit(ident):
        row = thesis_or_404(ident)
        try:
            return run_audit(pdf_path(row), row.archivo_pdf, "Biblioteca de referencia")
        except (PyPdfError, ValueError, OSError):
            abort(422, description="No se pudo analizar este PDF. Prueba con otro documento.")

    @app.get("/modelo")
    def model():
        return render_template(
            "model.html", title="Modelo y fiabilidad", active="model", stats=model_statistics()
        )

    @app.get("/salud")
    def health():
        with store.connect() as db:
            db.execute("SELECT 1").fetchone()
        return {"status": "ok"}

    @app.get("/informes.csv")
    def export_history():
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(["Informe", "Fecha UTC", "Documento", "Puntaje", "Revisión"])
        for row in store.audits(g.user["id"]):
            # Evita fórmulas al abrir CSVs en hojas de cálculo.
            filename = row["filename"]
            if filename.lstrip().startswith(("=", "+", "-", "@")):
                filename = "'" + filename
            writer.writerow([row["id"], row["created_at"], filename, row["score"], row["status"]])
        response = make_response("\ufeff" + stream.getvalue())
        response.headers["Content-Type"] = "text/csv; charset=utf-8"
        response.headers["Content-Disposition"] = 'attachment; filename="historial-umsa.csv"'
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        messages = {
            404: "No encontramos esta página o informe.",
            413: "El archivo supera los 50 MB permitidos. Reduce su tamaño y vuelve a intentarlo.",
        }
        return render_template(
            "error.html",
            title="No se pudo completar la solicitud",
            active="",
            code=error.code,
            message=messages.get(error.code, error.description),
        ), error.code

    @app.errorhandler(500)
    def server_error(error):
        return render_template(
            "error.html",
            title="Error del servidor",
            active="",
            code=500,
            message="No se pudo completar la operación. Inténtalo de nuevo.",
        ), 500

    return app


def _normalize(value):
    import unicodedata

    return unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
