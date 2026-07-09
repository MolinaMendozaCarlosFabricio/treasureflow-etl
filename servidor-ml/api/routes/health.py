from fastapi import APIRouter
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from inference.loader import get_state

router = APIRouter()


@router.get(
    "/health",
    summary="Estado del servicio",
    description="Verifica que el servicio esté activo e indica los modelos cargados en memoria.",
)
def health() -> dict:
    state = get_state()
    n_zones_total = sum(len(v) for v in state["centroids_by_material"].values())
    return {
        "status": "ok",
        "active_versions": state["active_versions"],
        "n_materials": len(state["centroids_by_material"]),
        "n_zones_total": n_zones_total,
        "mode": "normal" if state["centroids_by_material"] else "no_model",
    }
