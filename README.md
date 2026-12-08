# UMSA Auditor

Aplicación de revisión documental para tesis de Informática de la UMSA. Construida con **Flask, Jinja y SQLite**. Permite analizar un PDF, contrastar los hallazgos, registrar observaciones y mantener un historial de revisiones.

## Ejecutar

Requiere Python 3.11–3.13 y [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python app.py
```

Abrir <http://127.0.0.1:8000>. La auditoría de PDFs y la búsqueda local funcionan sin claves. Las respuestas del Asistente IA utilizan la clave de OpenRouter configurada en el servidor. La primera consulta carga las 70 tesis del corpus y prepara las métricas de referencia. Los cálculos se mantienen en caché por proceso; reinicia el servidor si reemplazas los datasets.

## Uso

1. En **Analizar documento**, selecciona un PDF con texto seleccionable de hasta 50 MB y 1.000 páginas. También puedes analizar un PDF existente desde **Biblioteca**.
2. Revisa el informe: índice documental, hallazgos, ocho secciones, desglose del puntaje, comparación con las medianas y percentiles del corpus, fragmentos y tesis relacionadas.
3. En **Mi revisión**, guarda notas y marca el informe como pendiente o revisado. Ese estado depende del criterio de la persona que revisa.
4. Recupera informes desde **Mis informes**, busca por nombre o estado, exporta el historial en CSV o cada informe en JSON. **Imprimir** utiliza el diálogo del navegador, que también permite guardar como PDF.
5. En **Asistente IA**, pregunta por tesis, docentes, estadísticas o metodología. Las conversaciones y sus fuentes se guardan en SQLite; puedes retomarlas, exportarlas en JSON o eliminarlas con confirmación. Desde la ficha de una tesis, «Preguntar sobre esta tesis» inicia un chat restringido a ese documento.
6. Consulta **Modelo y fiabilidad** para conocer la fórmula, la cobertura del corpus, la validación externa y los resultados históricos del benchmark.

## Configurar el chatbot

El asistente reutiliza el motor RAG, las herramientas y la configuración del chatbot original. Lee `.env` o las variables del entorno; las variables del entorno tienen prioridad. Nunca se muestran ni se guardan las claves en las conversaciones.

```dotenv
OPENROUTER_API_KEY=tu_clave_de_chat
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_API_KEY_EMBEDDINGS=tu_clave_de_embeddings_opcional
OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-small
```

- **Respuesta con IA:** calcula estadísticas mediante consultas de sólo lectura, busca fichas entre los 79 registros originales, lee páginas de PDFs y recupera fragmentos del corpus y del cuaderno. Las respuestas citan fuentes `[F1]`, `[F2]`, etc.; al pulsarlas se despliega su evidencia. Se muestran las tablas, SQL, fragmentos y páginas físicas disponibles. La búsqueda y las consultas distinguen los 79 registros originales de las 70 tesis finales.
- **Sólo buscar evidencia:** recupera fragmentos con TF-IDF sin generar una respuesta ni hacer solicitudes externas. Funciona sin claves y desactiva también el reordenamiento por embeddings.
- **Una tesis:** limita las herramientas de tablas, fichas y PDFs al documento elegido. No recupera fuentes de otras tesis. El ámbito «Modelo y metodología» prioriza el cuaderno y los datos del experimento.
- **Embeddings opcionales:** reordenan candidatos documentales sólo cuando se elige esa opción en modo IA y hay una clave configurada. Si el servicio falla, se mantiene la recuperación léxica.

Las consultas con IA envían la pregunta, los últimos ocho mensajes y la evidencia seleccionada a OpenRouter; consumen el saldo de las claves configuradas. Abrir el chat o consultar una conversación guardada no hace llamadas al proveedor. El índice documental y el catálogo se construyen sólo cuando son necesarios y se mantienen en caché por proceso.

Las preguntas fallidas quedan registradas y la última puede reintentarse. Se impiden respuestas simultáneas dentro de un mismo chat y los reenvíos del mismo formulario reutilizan el turno. Una solicitud interrumpida se puede recuperar cuando vence su reserva de 15 minutos. Las conversaciones nuevas mantienen el ámbito y el modo que se eligieron al iniciarlas.

El cuaderno `repositorioUMSA.ipynb` se incluye en Docker porque el asistente consulta sus celdas y resultados. Plotly queda separado en el grupo opcional `research`; las dependencias del chat forman parte del producto.

## Persistencia y privacidad

Los informes, fragmentos breves, notas y estados se guardan en `runtime/umsa_auditor.sqlite3`. Los PDFs subidos se procesan en memoria o en el almacenamiento temporal del servidor; **no se conservan en el registro**. La auditoría de PDFs se ejecuta localmente. El envío de preguntas y evidencia del chat con IA se describe en la sección anterior; los PDFs subidos para auditoría no se incorporan al chat.

El esquema de auditorías anterior se conserva: al iniciar se agrega la tabla de revisiones sin borrar los informes existentes. Un análisis idéntico reutiliza su informe y conserva su fecha original y sus notas. Los informes nuevos guardan una huella del corpus utilizado; los antiguos se muestran con los campos disponibles.

`UMSA_DATA_DIR` permite cambiar la ubicación del registro. El directorio debe ser escribible. Sin `SECRET_KEY`, la aplicación genera un secreto local en `.session-key` dentro del mismo directorio, con permisos restringidos. Se conserva al reiniciar y es compartido por los procesos WSGI. También puedes configurar `SECRET_KEY` en el entorno o en `.env` (ver `.env.example`).

La aplicación está pensada para una instalación interna de confianza: el historial es compartido por quienes acceden a esa instalación. La configuración predeterminada escucha sólo en loopback. Si necesitas acceso remoto, configura autenticación en el proxy y HTTPS; activa `UMSA_COOKIE_SECURE=1` bajo HTTPS. No hay cuentas de usuario ni separación de informes por persona.

Para una copia consistente de SQLite con la aplicación en marcha:

```bash
uv run python -c "import sqlite3; src=sqlite3.connect('runtime/umsa_auditor.sqlite3'); dst=sqlite3.connect('umsa-backup.sqlite3'); src.backup(dst); dst.close(); src.close()"
```

Las tablas `conversations` y `chat_turns` comparten la misma base de datos; guardan preguntas, respuestas, fuentes, modelo utilizado y estado de cada turno. El historial de chats también es compartido por quienes acceden a esta instalación interna.

El informe sólo se elimina mediante una confirmación explícita y un POST protegido contra CSRF. La eliminación también retira sus notas.

## Qué significa el índice

El motor actual mantiene la fórmula del pipeline de auditoría:

- Secciones detectadas: **25%**, con el mismo peso por sección dentro de este componente.
- Coherencia entre objetivos y desarrollo: **25%**.
- Coherencia entre objetivos y conclusiones: **15%**.
- Patrones de citas APA + IEEE: **20%**, recortado en 55 citas.
- Extensión: **15%**, recortado en 150 páginas.

La coherencia se calcula con TF-IDF y coseno, calibrado por cuantiles a la distribución histórica. No equivale a la coherencia semántica obtenida mediante embeddings en el cuaderno. Los valores no extraíbles de coherencia aportan cero al puntaje y se muestran como no disponibles.

El resumen se considera favorable con un índice ≥72 y todas las secciones detectadas; con observaciones si el índice es ≥60 y falta como máximo una sección; los demás casos se presentan como revisión prioritaria. Estas etiquetas sólo orientan la lectura y **no son una decisión de aprobación**.

La validación externa disponible contiene **10 notas reales**: Spearman ≈ −0,353 y p ≈ 0,318. No respalda utilizar el índice como predictor de la calificación. Los clasificadores del benchmark histórico no calculan los informes actuales. La similitud con otras tesis no es una prueba de plagio, y la uniformidad del estilo no demuestra uso de IA.

## Datos necesarios

- `dataset/df_maestro_final_modelos_70.parquet`: corpus y métricas de referencia; requiere PyArrow, incluido como dependencia explícita.
- `dataset/resultados_modelos_umsa_70.csv`: respaldo si falta el Parquet.
- `dataset/benchmark_ml_vs_dl_umsa.csv`: resultados históricos del experimento.
- `dataset/PDFs/`: PDFs disponibles para consulta y análisis desde la biblioteca.

La app funciona sin cargar el bundle Joblib del cuaderno. No se admiten modelos ni código subidos por usuarios.

## Despliegue con Gunicorn

```bash
uv run gunicorn --bind 127.0.0.1:8000 --workers 1 --threads 2 --timeout 180 --access-logfile - app:app
```

Gunicorn se usa como servidor WSGI para despliegue; `python app.py` es la opción de desarrollo. Los análisis se ejecutan dentro de la petición y muestran un estado de procesamiento. Ajusta recursos y tiempo de espera según el tamaño de los documentos. SQLite utiliza WAL y conexiones independientes por operación.

## Docker

```bash
docker compose up --build
```

Abrir <http://127.0.0.1:8000>. `compose.yaml` persiste informes y secreto en el volumen `umsa_data`. La imagen utiliza un usuario sin privilegios y Gunicorn; el endpoint de salud es `/salud`. Si utilizas un proxy, permite cargas de 51 MiB para contemplar el archivo de 50 MiB y el formulario, y un tiempo de espera de al menos 180 segundos.

## Verificaciones

```bash
uv sync --frozen --group dev
uv run pytest -q
uv run ruff check .
```

Las pruebas cubren el pipeline existente y el producto Flask: carga real de PDF, errores de archivo, protección CSRF, vistas, búsquedas, exportaciones, persistencia de notas, compatibilidad con informes anteriores y eliminación con cascada.

## Estructura del producto

```text
app.py                 Entrada WSGI y servidor local
umsa/web.py            Rutas Flask, validación, formularios y descargas
umsa/product.py        Presentación de métricas y caché del corpus
umsa/audit.py          Extracción PDF y motor de auditoría
umsa/data.py           Corpus, secciones, citas, coherencia y similitud
umsa/storage.py        Registro SQLite y notas de revisión
umsa/chat.py           Interfaz HTTP del asistente y renderizado seguro
umsa/chat_store.py     Persistencia SQLite de conversaciones y turnos
umsa/rag.py            Recuperación, herramientas y cliente OpenRouter
templates/             Vistas Jinja con HTML semántico
static/                Estilos y mejoras progresivas sin dependencias JS
tests/                 Pruebas del pipeline y del producto
```
