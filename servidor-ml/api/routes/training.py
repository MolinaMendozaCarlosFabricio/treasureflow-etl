from datetime import date
from typing import Literal

import psycopg2.extras
from fastapi import APIRouter, HTTPException
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from training.train import ejecutar_pipeline_completo
from db.almacen import get_connection

router = APIRouter()


def _resultados_batch(batch_date: date) -> tuple[list[dict], list[dict]]:
    sql = """
        SELECT material_type_id::text,
               version,
               approved,
               rejection_reason,
               silhouette_score,
               pct_outliers,
               n_zones,
               n_training_points
        FROM model_versions
        WHERE batch_date = %s
        ORDER BY material_type_id
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (batch_date,))
            rows = [dict(r) for r in cur.fetchall()]

    aprobados, rechazados = [], []
    for r in rows:
        if r["approved"]:
            aprobados.append({
                "material_type_id": r["material_type_id"],
                "version": r["version"],
                "n_zones": r["n_zones"],
                "silhouette_score": float(r["silhouette_score"] or 0),
                "pct_outliers": float(r["pct_outliers"] or 0),
                "n_training_points": r["n_training_points"],
            })
        else:
            rechazados.append({
                "material_type_id": r["material_type_id"],
                "version": r["version"],
                "rejection_reason": r["rejection_reason"],
            })

    return aprobados, rechazados


@router.post(
    "/run",
    summary="Ejecutar pipeline de entrenamiento",
    description=(
        "Lanza el pipeline completo de entrenamiento DBSCAN multi-material y bloquea "
        "hasta que finalice. Devuelve los modelos aprobados y rechazados del batch. "
        "Si ya existen modelos en BD, el criterio `cold_start` es ignorado y se aplica "
        "la lógica de actualización automáticamente."
    ),
)
def run_training(
    criterion: Literal["cold_start", "predictive", "preventive", "corrective"] = "predictive",
) -> dict:
    try:
        any_approved = ejecutar_pipeline_completo(criterion)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error en el pipeline: {exc}")

    aprobados, rechazados = _resultados_batch(date.today())

    return {
        "any_approved": any_approved,
        "criterion_used": criterion,
        "aprobados": aprobados,
        "rechazados": rechazados,
    }
