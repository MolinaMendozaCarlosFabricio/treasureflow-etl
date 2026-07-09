"""
Fixtures compartidas para los tests del microservicio TreasureFlow ML.

Estrategia de aislamiento:
- El evento startup de FastAPI llama a load_centroids_from_db() (conexión a BD real).
  Se parchea antes de crear el TestClient para que los tests no requieran BD.
- inference.loader._state se modifica directamente en los tests que necesitan
  un centroide conocido (estado_con_modelo), y se restaura al finalizar.
- Las llamadas a BD en los endpoints (save_inference_log, get_inference_history)
  se parchean en cada test individualmente.
"""
import sys
import os

# Agrega servidor-ml/ al path para que los imports de api, inference, db funcionen
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

import inference.loader as loader

# ── Datos de referencia (coinciden con la colección Postman) ──────────────────

MAT_ID = "1be3bf83-8b1a-421c-8474-a72785bf80b5"

CENTROIDE_REF = {
    "zone_id": 6,
    "centroid_lat": 16.7530,
    "centroid_lng": -93.1150,
}


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def client():
    """
    TestClient session-scoped con el evento startup de BD desactivado.
    Reutilizado por todos los tests para evitar recrear la app en cada función.
    """
    with patch("api.app.load_centroids_from_db"):
        from api.app import app
        yield TestClient(app)


@pytest.fixture
def estado_con_modelo():
    """
    Inyecta en _state un centroide conocido cerca de lat=16.7530, lng=-93.1150
    para que el test de inferencia válida sea determinista sin tocar la BD real.
    Restaura el estado original al finalizar (teardown automático).
    """
    prev_cbm = loader._state["centroids_by_material"]
    prev_av  = loader._state["active_versions"]
    prev_eps = loader._state["eps_meters"]

    loader._state["centroids_by_material"] = {MAT_ID: [CENTROIDE_REF]}
    loader._state["active_versions"]        = {MAT_ID: "v1.0"}
    loader._state["eps_meters"]             = 500.0

    yield

    loader._state["centroids_by_material"] = prev_cbm
    loader._state["active_versions"]        = prev_av
    loader._state["eps_meters"]             = prev_eps
