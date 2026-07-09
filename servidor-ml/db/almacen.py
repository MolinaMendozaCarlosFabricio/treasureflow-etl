import psycopg2
import psycopg2.extras
import pandas as pd
from datetime import date
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def get_connection():
    return psycopg2.connect(
        host=config.DB_ALMACEN_HOST,
        port=config.DB_ALMACEN_PORT,
        database=config.DB_ALMACEN_NAME,
        user=config.DB_ALMACEN_USER,
        password=config.DB_ALMACEN_PASSWORD,
    )


def get_connection_trans():
    """Conexión a BD Transaccional. Solo usada por observer.py para LISTEN."""
    return psycopg2.connect(
        host=config.DB_TRANS_HOST,
        port=config.DB_TRANS_PORT,
        database=config.DB_TRANS_NAME,
        user=config.DB_TRANS_USER,
        password=config.DB_TRANS_PASSWORD,
    )


def fetch_processed_publications() -> pd.DataFrame:
    """Lee todas las publicaciones limpias de los últimos 90 días desde BD Almacén."""
    sql = """
        SELECT publication_id, lat, lng, lat_rad, lng_rad,
               material_type_id::text AS material_type_id,
               publication_date, batch_date
        FROM processed_publications
        WHERE publication_date >= NOW() - INTERVAL '90 days'
        ORDER BY publication_date DESC
    """
    with get_connection() as conn:
        df = pd.read_sql(sql, conn)
    return df


def get_active_model(material_type_id: str | None = None) -> dict | None:
    """Devuelve la fila activa de model_versions para el material dado, o None."""
    sql = """
        SELECT id, version, silhouette_score, pca_explained_variance,
               n_zones, pct_outliers, batch_date, material_type_id::text AS material_type_id
        FROM model_versions
        WHERE is_active = TRUE AND material_type_id = %s
        LIMIT 1
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (material_type_id,))
            row = cur.fetchone()
    return dict(row) if row else None


def get_last_approved_model() -> dict | None:
    """Devuelve el último modelo aprobado (para calcular días sin entrenar)."""
    sql = """
        SELECT id, version, batch_date
        FROM model_versions
        WHERE approved = TRUE
        ORDER BY training_date DESC
        LIMIT 1
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql)
            row = cur.fetchone()
    return dict(row) if row else None


def count_new_publications(since_date: date) -> int:
    """Cuenta publicaciones en processed_publications cargadas después de since_date."""
    sql = """
        SELECT COUNT(*) AS n
        FROM processed_publications
        WHERE batch_date > %s
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (since_date,))
            row = cur.fetchone()
    return row[0] if row else 0


def count_total_publications() -> int:
    """Total de registros en processed_publications (para cold start check)."""
    sql = "SELECT COUNT(*) FROM processed_publications"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            row = cur.fetchone()
    return row[0] if row else 0


def has_any_model() -> bool:
    """True si ya existe al menos un modelo registrado."""
    sql = "SELECT 1 FROM model_versions LIMIT 1"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return cur.fetchone() is not None


def get_next_version(material_type_id: str) -> str:
    """Genera la siguiente cadena de versión para un material dado (v1.0, v1.1...)."""
    sql = "SELECT COUNT(*) FROM model_versions WHERE material_type_id = %s"
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (material_type_id,))
            count = cur.fetchone()[0]
    return f"v1.{count}"


def get_active_centroids_for_material(material_type_id: str) -> dict | None:
    """
    Devuelve los centroides del modelo activo para un material específico, junto
    con el eps_meters con que fue entrenado ese modelo.

    Retorna {eps_meters: float, centroids: [{zone_id, centroid_lat, centroid_lng}]}
    o None si no hay modelo activo para ese material.
    Usado por reevaluar_modelo_anterior() para re-asignar el batch actual con el
    modelo anterior sin reentrenarlo.
    """
    sql = """
        SELECT mc.zone_id,
               mc.centroid_lat,
               mc.centroid_lng,
               mv.eps_meters
        FROM model_centroids mc
        JOIN model_versions mv ON mc.version_id = mv.id
        WHERE mv.is_active = TRUE AND mv.material_type_id = %s
        ORDER BY mc.zone_id
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (material_type_id,))
            rows = cur.fetchall()

    if not rows:
        return None

    return {
        "eps_meters": float(rows[0]["eps_meters"]),
        "centroids": [
            {
                "zone_id": int(r["zone_id"]),
                "centroid_lat": float(r["centroid_lat"]),
                "centroid_lng": float(r["centroid_lng"]),
            }
            for r in rows
        ],
    }


def get_active_centroids() -> list[dict]:
    """
    Devuelve los centroides del modelo activo en memoria.
    Cada dict: {zone_id, centroid_lat, centroid_lng, version, eps_meters}
    """
    sql = """
        SELECT mc.zone_id,
               mc.centroid_lat,
               mc.centroid_lng,
               mv.version,
               mv.eps_meters,
               mv.material_type_id::text AS material_type_id
        FROM model_centroids mc
        JOIN model_versions mv ON mc.version_id = mv.id
        WHERE mv.is_active = TRUE
        ORDER BY mv.material_type_id, mc.zone_id
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql)
            rows = cur.fetchall()
    return [dict(r) for r in rows]


def save_inference_log(
    publication_id: str | None,
    lat: float,
    lng: float,
    zone_id: int | None,
    distance_meters: float | None,
    assigned: bool,
    model_version: str | None,
    material_type_id: str | None = None,
) -> None:
    """Inserta una fila en inference_log (BD Almacén)."""
    sql = """
        INSERT INTO inference_log
            (publication_id, lat, lng, zone_id, distance_meters, assigned,
             model_version, material_type_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """
    import uuid as _uuid

    def _to_uuid_str(val: str | None) -> str | None:
        if not val:
            return None
        try:
            return str(_uuid.UUID(str(val)))
        except ValueError:
            return None

    pub_id = _to_uuid_str(publication_id)
    mat_id = _to_uuid_str(material_type_id)

    # NUMERIC(8,2) max is 999999.99; clamp to avoid overflow for distant points
    _DIST_MAX = 999_999.99
    if distance_meters is not None and distance_meters > _DIST_MAX:
        distance_meters = _DIST_MAX

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (pub_id, lat, lng, zone_id, distance_meters, assigned, model_version, mat_id))
        conn.commit()


def get_inference_history(
    limit: int = 50,
    offset: int = 0,
    zone_id: int | None = None,
    assigned: bool | None = None,
    from_date: str | None = None,
    material_type_id: str | None = None,
) -> tuple[int, list[dict]]:
    """
    Devuelve (total, resultados) del inference_log con filtros opcionales.
    from_date: ISO string 'YYYY-MM-DD'
    """
    conditions = []
    params: list = []

    if zone_id is not None:
        conditions.append("zone_id = %s")
        params.append(zone_id)
    if assigned is not None:
        conditions.append("assigned = %s")
        params.append(assigned)
    if from_date:
        conditions.append("inferred_at >= %s::date")
        params.append(from_date)
    if material_type_id is not None:
        conditions.append("material_type_id = %s::uuid")
        params.append(material_type_id)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    with get_connection() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(f"SELECT COUNT(*) FROM inference_log {where}", params)
            total = cur.fetchone()["count"]

            cur.execute(
                f"""
                SELECT id, publication_id, lat, lng, zone_id,
                       distance_meters, assigned, model_version,
                       material_type_id::text AS material_type_id,
                       inferred_at
                FROM inference_log
                {where}
                ORDER BY inferred_at DESC
                LIMIT %s OFFSET %s
                """,
                params + [limit, offset],
            )
            rows = cur.fetchall()

    return total, [dict(r) for r in rows]


def upsert_daily_monitoring(
    monitoring_date: date,
    pct_without_zone: float,
    total_publications_day: int,
    without_zone_day: int,
    active_model_version: str | None,
    requires_retraining: bool,
) -> None:
    """Inserta o actualiza el registro diario en daily_monitoring (BD Almacén)."""
    sql = """
        INSERT INTO daily_monitoring
            (date, pct_without_zone, total_publications_day,
             without_zone_day, active_model_version, requires_retraining)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (date) DO UPDATE SET
            pct_without_zone = EXCLUDED.pct_without_zone,
            total_publications_day = EXCLUDED.total_publications_day,
            without_zone_day = EXCLUDED.without_zone_day,
            active_model_version = EXCLUDED.active_model_version,
            requires_retraining = EXCLUDED.requires_retraining
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    monitoring_date,
                    pct_without_zone,
                    total_publications_day,
                    without_zone_day,
                    active_model_version,
                    requires_retraining,
                ),
            )
        conn.commit()
