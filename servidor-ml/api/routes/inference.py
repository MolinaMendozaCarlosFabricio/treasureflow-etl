from typing import Optional
from fastapi import APIRouter
from pydantic import BaseModel, field_validator, ConfigDict
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from inference.predict import assign_zone
from inference.loader import get_state
from db.almacen import save_inference_log

router = APIRouter()


class InferenceRequest(BaseModel):
    publication_id: Optional[str] = None
    lat: float
    lng: float
    material_type_id: Optional[str] = None

    @field_validator("lat")
    @classmethod
    def lat_range(cls, v):
        if not -90 <= v <= 90:
            raise ValueError("lat debe estar entre -90 y 90")
        return v

    @field_validator("lng")
    @classmethod
    def lng_range(cls, v):
        if not -180 <= v <= 180:
            raise ValueError("lng debe estar entre -180 y 180")
        return v


class InferenceResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    zone_id: Optional[int]
    distance_meters: Optional[float]
    model_version: Optional[str]
    assigned: bool
    mode: str


@router.post(
    "/assign-zone",
    response_model=InferenceResponse,
    summary="Asignar zona geográfica a una publicación",
    description=(
        "Recibe las coordenadas y el tipo de material de una publicación de residuos "
        "y retorna la zona DBSCAN más cercana para ese material. "
        "Si la publicación está fuera del radio (`eps_meters`) retorna `zone_id: null` y "
        "`assigned: false`. En cold start retorna `mode: 'no_model'`. "
        "Si no hay modelo para el material indicado retorna `mode: 'no_model_for_material'`."
    ),
)
def assign_zone_endpoint(request: InferenceRequest) -> InferenceResponse:
    result = assign_zone(request.lat, request.lng, request.material_type_id)
    state = get_state()

    mat_key = str(request.material_type_id) if request.material_type_id else None
    model_version = (
        state["active_versions"].get(mat_key) if mat_key else None
    )
    result["model_version"] = model_version

    save_inference_log(
        publication_id=request.publication_id,
        lat=request.lat,
        lng=request.lng,
        zone_id=result["zone_id"],
        distance_meters=result["distance_meters"],
        assigned=result["assigned"],
        model_version=model_version,
        material_type_id=request.material_type_id,
    )

    return InferenceResponse(**result)
