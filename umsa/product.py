"""Datos de presentación del producto, independientes del transporte HTTP."""

from __future__ import annotations

import math
from functools import lru_cache

import pandas as pd

from umsa.data import (
    SECTION_LABELS,
    build_similarity_index,
    corpus_fingerprint,
    load_benchmark,
    load_corpus,
    percentile_table,
)
from umsa.modeling import note_validation


@lru_cache(maxsize=1)
def reference():
    corpus = load_corpus()
    return corpus, percentile_table(corpus)


@lru_cache(maxsize=1)
def similarity_index():
    return build_similarity_index(reference()[0])


def number(value, digits=1):
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):,.{digits}f}".replace(",", " ").replace(".", ",")


def assessment(score, missing=0):
    if score >= 72 and missing == 0:
        return {"label": "Estructura y métricas favorables", "tone": "good"}
    if score >= 60 and missing <= 1:
        return {"label": "Con observaciones", "tone": "warning"}
    return {"label": "Revisión prioritaria", "tone": "danger"}


def report_metrics(audit):
    """Comparaciones descriptivas; un percentil alto no implica mayor calidad."""
    corpus, _ = reference()
    metrics = [
        ("Citas detectadas", "total_citas", "total_citas_detectadas", 0),
        ("Coherencia con el desarrollo", "coh_aplicativo", "coh_obj_apl_v2", 2),
        ("Coherencia con las conclusiones", "coh_conclusiones", "coh_obj_con_v2", 2),
        ("Páginas", "paginas", "num_paginas", 0),
    ]
    result = []
    for label, key, column, digits in metrics:
        value = audit.get(key)
        valid = value is not None and math.isfinite(float(value))
        series = corpus[column].dropna()
        percentile = round(float(series.le(value).mean()) * 100) if valid and len(series) else None
        result.append(
            {
                "label": label,
                "value": number(value, digits),
                "median": number(series.median(), digits),
                "percentile": percentile,
            }
        )
    return result


def score_components(audit):
    # Mismos recortes que rigor_score, expresados en puntos sobre 100.
    def bounded(key):
        value = audit.get(key)
        return float(value) if value is not None and math.isfinite(float(value)) else 0.0

    values = [
        ("Secciones detectadas", 25, bounded("pct_estructura")),
        ("Objetivos y desarrollo", 25, bounded("coh_aplicativo")),
        ("Objetivos y conclusiones", 15, bounded("coh_conclusiones")),
        ("Citas", 20, min(1, bounded("total_citas") / 55)),
        ("Extensión", 15, min(1, bounded("paginas") / 150)),
    ]
    return [
        {"label": label, "weight": weight, "points": round(weight * value, 2)}
        for label, weight, value in values
    ]


@lru_cache(maxsize=1)
def model_statistics():
    corpus, percentiles = reference()
    benchmark = load_benchmark().fillna("").to_dict("records")
    return {
        "size": len(corpus),
        "median": float(corpus.indice_rigor_academico.median()),
        "complete": int(corpus[list(SECTION_LABELS)].all(axis=1).sum()),
        "validation": note_validation(corpus),
        "benchmark": benchmark,
        "percentiles": percentiles,
        "fingerprint": corpus_fingerprint(corpus),
        "coverage": [
            {
                "label": label,
                "count": int(corpus[key].sum()),
                "percent": round(float(corpus[key].mean()) * 100),
            }
            for key, label in SECTION_LABELS.items()
        ],
    }
