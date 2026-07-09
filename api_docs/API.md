# TreasureFlow ML API

Microservicio de clustering geográfico para TreasureFlow. Agrupa publicaciones de residuos en
zonas de densidad usando DBSCAN multi-material con métrica euclidiana (proyección equirectangular
+ one-hot encoding con peso W).

- **Versión:** 1.0.0
- **Servidor local:** `http://localhost:8000`
- **Especificación fuente:** [`openapi_swagger/openapi.yaml`](openapi_swagger/openapi.yaml)
- **Swagger UI interactivo (local):** [`figures/api/swagger.html`](figures/api/swagger.html)
- **Swagger UI servido por FastAPI:** `http://localhost:8000/docs` (Redoc en `/redoc`)

---

## Inferencia

### `POST /inference/assign-zone`

Recibe las coordenadas y el tipo de material de una publicación de residuos y retorna la zona
DBSCAN más cercana para ese material. Si la publicación está fuera del radio de cualquier zona
(`eps_meters`) retorna `zone_id: null` y `assigned: false`. En cold start (sin modelo activo)
retorna `mode: "no_model"`. Si no hay modelo para el material indicado retorna
`mode: "no_model_for_material"`.

**Request body**

| Campo | Tipo | Requerido | Descripción |
|---|---|---|---|
| `publication_id` | string (UUID) | No | Identificador de la publicación |
| `lat` | number | Sí | Latitud en grados decimales (-90 a 90) |
| `lng` | number | Sí | Longitud en grados decimales (-180 a 180) |
| `material_type_id` | string (UUID) | No | Tipo de material — filtra los centroides del modelo correspondiente |

```json
{
  "publication_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "lat": 16.769,
  "lng": -93.129,
  "material_type_id": "1be3bf83-8b1a-421c-8474-a72785bf80b5"
}
```

**Response `200`**

| Campo | Tipo | Descripción |
|---|---|---|
| `zone_id` | int \| null | Zona asignada, o `null` si es outlier o no hay modelo |
| `distance_meters` | float \| null | Distancia haversine al centroide más cercano |
| `model_version` | string \| null | Versión del modelo activo usado para ese material |
| `assigned` | bool | `true` si quedó dentro de `eps_meters` de alguna zona |
| `mode` | string | `"normal"` \| `"no_model"` \| `"no_model_for_material"` |

```json
{
  "zone_id": 2,
  "distance_meters": 184.32,
  "model_version": "v1.0",
  "assigned": true,
  "mode": "normal"
}
```

**Response `422`** — validación fallida (`lat`/`lng` fuera de rango).

---

## Historial

### `GET /inference/history`

Consulta paginada del log de inferencias almacenado en BD Almacén. Soporta filtros por
`zone_id`, `assigned` y `from_date`.

**Query params**

| Parámetro | Tipo | Default | Descripción |
|---|---|---|---|
| `limit` | int | 50 | Máximo de resultados por página (1–500) |
| `offset` | int | 0 | Registros a omitir |
| `zone_id` | int | — | Filtrar por zona específica |
| `assigned` | bool | — | Filtrar por asignación exitosa |
| `from_date` | string (`YYYY-MM-DD`) | — | Fecha mínima |
| `material_type_id` | string (UUID) | — | Filtrar por tipo de material |

**Response `200`**

```json
{
  "total": 132,
  "results": [
    {
      "id": 17,
      "publication_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "lat": 16.769,
      "lng": -93.129,
      "zone_id": 2,
      "distance_meters": 184.32,
      "assigned": true,
      "model_version": "v1.0",
      "material_type_id": "1be3bf83-8b1a-421c-8474-a72785bf80b5",
      "inferred_at": "2026-06-20T14:35:02"
    }
  ]
}
```

---

## Entrenamiento

### `POST /training/run`

Lanza el pipeline completo de entrenamiento DBSCAN multi-material y bloquea hasta que finalice.
Un único DBSCAN se entrena sobre todos los materiales combinados; luego se evalúa y registra
una `model_version` independiente por cada `material_type_id`.

Si ya existen modelos activos en BD, la aprobación compara el nuevo modelo contra el anterior
**reevaluado sobre el mismo batch actual** (no contra las métricas históricas guardadas).
Si no hay modelos previos, aplica criterios de cold start más flexibles.

**Query params**

| Parámetro | Tipo | Default | Descripción |
|---|---|---|---|
| `criterion` | string | `"predictive"` | Motivo del reentrenamiento: `cold_start` \| `predictive` \| `preventive` \| `corrective` |

**Response `200`**

| Campo | Tipo | Descripción |
|---|---|---|
| `any_approved` | bool | `true` si al menos un material fue aprobado |
| `criterion_used` | string | Criterio con el que se registraron las versiones |
| `aprobados` | array | Modelos aprobados e inmediatamente activos |
| `rechazados` | array | Modelos rechazados con su motivo |

```json
{
  "any_approved": true,
  "criterion_used": "cold_start",
  "aprobados": [
    {
      "material_type_id": "1be3bf83-8b1a-421c-8474-a72785bf80b5",
      "version": "v1.0",
      "n_zones": 10,
      "silhouette_score": 0.7738,
      "pct_outliers": 0.1476,
      "n_training_points": 454
    }
  ],
  "rechazados": [
    {
      "material_type_id": "37962e6b-8f0a-4dd7-9e5d-0db74d021313",
      "version": "v1.0",
      "rejection_reason": "pct_outliers=25.64% supera el límite del 20%"
    }
  ]
}
```

**Response `500`** — error interno durante el pipeline (ver logs del servidor para detalle).

---

## Modelo

### `POST /reload-model`

Uso interno — llamado automáticamente por el pipeline de entrenamiento tras registrar una nueva
versión aprobada. Recarga los centroides de todos los materiales activos desde BD Almacén sin
reiniciar el servicio.

**Response `200`**

| Campo | Tipo | Descripción |
|---|---|---|
| `status` | string | Siempre `"ok"` |
| `active_versions` | object | Mapa `material_type_id → version` de los modelos cargados |
| `n_materials` | int | Número de materiales con modelo activo en memoria |
| `n_zones_total` | int | Total de centroides cargados en memoria |

```json
{
  "status": "ok",
  "active_versions": {
    "1be3bf83-8b1a-421c-8474-a72785bf80b5": "v1.0",
    "2e532ca8-c6de-465d-af27-c2465b74f14c": "v1.0"
  },
  "n_materials": 6,
  "n_zones_total": 52
}
```

---

## Health

### `GET /health`

Verifica que el servicio esté activo e indica los modelos cargados en memoria por material.

**Response `200`**

| Campo | Tipo | Descripción |
|---|---|---|
| `status` | string | Siempre `"ok"` |
| `active_versions` | object | Mapa `material_type_id → version` de los modelos en memoria |
| `n_materials` | int | Número de materiales con modelo activo |
| `n_zones_total` | int | Total de centroides cargados en memoria |
| `mode` | string | `"normal"` si hay modelos cargados, `"no_model"` en cold start |

```json
{
  "status": "ok",
  "active_versions": {
    "1be3bf83-8b1a-421c-8474-a72785bf80b5": "v1.0",
    "2e532ca8-c6de-465d-af27-c2465b74f14c": "v1.0"
  },
  "n_materials": 6,
  "n_zones_total": 52,
  "mode": "normal"
}
```

`mode: "no_model"` y `active_versions: {}` indican que el servicio aún no tiene centroides
cargados (antes del primer entrenamiento aprobado).

---

## Pruebas automatizadas

El proyecto incluye una suite de tests con `pytest` y `FastAPI TestClient` que cubre los 5
casos principales de la colección Postman. No requieren BD ni servidor levantado — los tests
mockean `save_inference_log` y `get_inference_history` directamente.

**Ejecutar desde `servidor-ml/`:**

```bash
pytest tests/test_inference_api.py -v
```

| # | Nombre | Descripción |
|---|---|---|
| 1 | `test_inferencia_valida` | POST válido con centroide inyectado → 200, campos presentes |
| 2 | `test_payload_incompleto` | Omitir `lng` → 422, `"lng"` aparece en `detail` |
| 3 | `test_tipo_incorrecto` | `lat="dieciseis"` → 422, `"lat"` aparece en `detail` |
| 4 | `test_historial_200` | GET `/history?limit=10&offset=0` → 200, `total` y `results` presentes |
| 5 | `test_historial_paginacion_vacia` | GET con `offset=999999` → 200, `results=[]`, `total` es int |

> **Nota test 5:** `results` es `[]` de forma intencional — el mock retorna `(3, [])`, simulando
> que existen 3 registros en BD pero ninguno cae en la página solicitada. `total=3` confirma que
> el conteo real se reporta aunque la página esté vacía.
