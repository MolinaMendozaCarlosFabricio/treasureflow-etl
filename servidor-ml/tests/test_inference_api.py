"""
Tests automáticos del microservicio TreasureFlow ML.
Corresponden a los 5 casos de la colección Postman TreasureFlow-ML.postman_collection.json.
"""
from datetime import datetime
from unittest.mock import patch

MAT_ID = "1be3bf83-8b1a-421c-8474-a72785bf80b5"


# ── Datos compartidos ─────────────────────────────────────────────────────────

_PAYLOAD_VALIDO = {
    "publication_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "lat": 16.7530,
    "lng": -93.1150,
    "material_type_id": MAT_ID,
}

_FILA_FAKE = {
    "id": 1,
    "publication_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "lat": 16.7530,
    "lng": -93.1150,
    "zone_id": 6,
    "distance_meters": 0.0,
    "assigned": True,
    "model_version": "v1.0",
    "material_type_id": MAT_ID,
    "inferred_at": datetime(2026, 7, 9, 14, 0, 0),
}


# ── Caso 1: Inferencia válida (200) ──────────────────────────────────────────

def test_inferencia_valida(client, estado_con_modelo):
    with patch("api.routes.inference.save_inference_log"):
        resp = client.post("/inference/assign-zone", json=_PAYLOAD_VALIDO)

    assert resp.status_code == 200
    body = resp.json()
    assert "zone_id" in body
    assert "distance_meters" in body
    assert "assigned" in body
    assert "mode" in body
    assert "model_version" in body
    assert body["mode"] in ("normal", "no_model", "no_model_for_material")


# ── Caso 2: Payload incompleto (422) ─────────────────────────────────────────

def test_payload_incompleto(client):
    """Omitir `lng` debe devolver 422 mencionando el campo faltante."""
    resp = client.post(
        "/inference/assign-zone",
        json={"publication_id": "3fa85f64-5717-4562-b3fc-2c963f66afa7", "lat": 16.7823},
    )
    assert resp.status_code == 422
    assert "lng" in str(resp.json()["detail"])


# ── Caso 3: Tipo incorrecto (422) ─────────────────────────────────────────────

def test_tipo_incorrecto(client):
    """`lat` como string debe devolver 422 referenciando el campo `lat`."""
    resp = client.post(
        "/inference/assign-zone",
        json={
            "publication_id": "3fa85f64-5717-4562-b3fc-2c963f66afa8",
            "lat": "dieciseis",
            "lng": -93.1156,
            "material_type_id": "37962e6b-8f0a-4dd7-9e5d-0db74d021313",
        },
    )
    assert resp.status_code == 422
    assert "lat" in str(resp.json()["detail"])


# ── Caso 4: Consulta de historial (200) ───────────────────────────────────────

def test_historial_200(client):
    with patch("api.routes.history.get_inference_history", return_value=(1, [_FILA_FAKE])):
        resp = client.get("/inference/history?limit=10&offset=0")

    assert resp.status_code == 200
    body = resp.json()
    assert "total" in body
    assert "results" in body
    assert isinstance(body["results"], list)
    assert len(body["results"]) <= 10


# ── Caso 5: Paginación fuera de rango (200 con results=[]) ───────────────────

def test_historial_paginacion_vacia(client):
    """
    Con offset muy alto la BD retorna lista vacía pero total sigue siendo el conteo real.
    Se simula (3, []) — existen 3 filas en total pero ninguna cae en esa página.
    """
    with patch("api.routes.history.get_inference_history", return_value=(3, [])):
        resp = client.get("/inference/history?limit=10&offset=999999")

    assert resp.status_code == 200
    body = resp.json()
    assert body["results"] == []
    assert isinstance(body["total"], int)
