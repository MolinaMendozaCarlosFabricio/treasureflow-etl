"""
Estado global de centroides en memoria, organizados por material_type_id.

El servidor carga los centroides del modelo activo al arrancar y los mantiene
en memoria para que cada request de inferencia no toque la base de datos.
"""
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from db.almacen import get_active_centroids
import config

logger = logging.getLogger(__name__)

_state: dict = {
    # material_uuid (str) → list[{zone_id, centroid_lat, centroid_lng}]
    "centroids_by_material": {},
    # material_uuid (str) → version string
    "active_versions": {},
    "eps_meters": config.ML_EPS_METROS,
}


def load_centroids_from_db() -> None:
    """
    Recarga los centroides de todos los materiales activos desde BD Almacén.
    Llamar al arrancar el servidor y cada vez que Persona 2 registra un modelo.
    """
    try:
        rows = get_active_centroids()

        centroids_by_mat: dict = {}
        versions_by_mat: dict = {}
        eps = config.ML_EPS_METROS

        for row in rows:
            mat = str(row["material_type_id"])
            if mat not in centroids_by_mat:
                centroids_by_mat[mat] = []
                versions_by_mat[mat] = row["version"]
            centroids_by_mat[mat].append(row)
            eps = float(row["eps_meters"])

        _state["centroids_by_material"] = centroids_by_mat
        _state["active_versions"] = versions_by_mat
        _state["eps_meters"] = eps

        n_total_zones = sum(len(v) for v in centroids_by_mat.values())
        logger.info(
            "Centroides cargados: %d materiales, %d zonas totales",
            len(centroids_by_mat),
            n_total_zones,
        )
    except Exception as exc:
        logger.error("Error al cargar centroides desde BD: %s", exc)


def get_state() -> dict:
    return _state
