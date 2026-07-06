from math import radians, sin, cos, sqrt, atan2

import numpy as np
from sklearn.metrics import silhouette_score

_EARTH_RADIUS_M = 6_371_000


def haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Distancia haversine en metros entre dos puntos en grados decimales."""
    lat1_r, lng1_r = radians(lat1), radians(lng1)
    lat2_r, lng2_r = radians(lat2), radians(lng2)
    dlat = lat2_r - lat1_r
    dlng = lng2_r - lng1_r
    a = sin(dlat / 2) ** 2 + cos(lat1_r) * cos(lat2_r) * sin(dlng / 2) ** 2
    return _EARTH_RADIUS_M * 2 * atan2(sqrt(a), sqrt(1 - a))


def calcular_metricas(X: np.ndarray, labels: np.ndarray, explained_var: float) -> dict:
    """
    Calcula las métricas del modelo.

    Args:
        X            - coordenadas en radianes [[lat_rad, lng_rad], ...]
        labels       - etiquetas DBSCAN (-1 = outlier, 0..n = zona)
        explained_var - varianza explicada acumulada del PCA (informativa)
    """
    n_total = len(labels)
    mask = labels != -1
    n_inliers = mask.sum()

    n_zones = len(set(labels[mask])) if n_inliers > 0 else 0
    pct_outliers = float((labels == -1).sum() / n_total)

    if n_inliers >= 2 and n_zones >= 2:
        score = float(silhouette_score(X[mask], labels[mask], metric="haversine"))
    else:
        score = -1.0

    return {
        "silhouette_score": score,
        "pca_explained_variance": explained_var,
        "n_zones": n_zones,
        "pct_outliers": pct_outliers,
        "n_training_points": n_total,
    }


def reevaluar_modelo_anterior(
    centroids: list[dict],
    eps_meters: float,
    X_rad_mat: np.ndarray,
    explained_var: float,
) -> dict:
    """
    Re-asigna los puntos del batch actual usando los centroides ya guardados del
    modelo anterior (sin reentrenar nada). Devuelve las mismas métricas que
    calcular_metricas(), calculadas sobre esta re-asignación.

    Esto permite comparar nuevo vs anterior sobre la MISMA población de datos,
    eliminando el sesgo que introduciría comparar métricas de dos batches distintos.

    Si ningún punto del batch actual cae dentro de eps_meters de algún centroide
    guardado, el modelo anterior es obsoleto y se añade 'obsoleto': True al dict.

    Args:
        centroids   - centroides del modelo activo: [{zone_id, centroid_lat, centroid_lng}]
        eps_meters  - umbral de asignación del modelo anterior (el que tenía cuando entrenó)
        X_rad_mat   - coordenadas del batch actual en radianes [[lat_rad, lng_rad], ...]
        explained_var - varianza PCA global (se propaga a las métricas)
    """
    lats = np.degrees(X_rad_mat[:, 0])
    lngs = np.degrees(X_rad_mat[:, 1])
    labels = np.full(len(X_rad_mat), -1, dtype=int)

    for i in range(len(X_rad_mat)):
        best_zone_id = -1
        best_dist = float("inf")
        for c in centroids:
            d = haversine_meters(lats[i], lngs[i], float(c["centroid_lat"]), float(c["centroid_lng"]))
            if d < best_dist:
                best_dist = d
                best_zone_id = c["zone_id"]
        if best_dist <= eps_meters:
            labels[i] = best_zone_id

    metricas = calcular_metricas(X_rad_mat, labels, explained_var)

    if (labels == -1).all():
        # Ningún punto del batch actual cae dentro del eps del modelo anterior:
        # la geografía de publicaciones cambió completamente desde el último entrenamiento.
        metricas["obsoleto"] = True

    return metricas


def evaluar_aprobacion(
    metricas: dict,
    metricas_prev_reevaluado: dict | None,
) -> tuple[bool, str | None]:
    """
    Decide si el modelo nuevo reemplaza al activo, comparando ambos sobre el
    MISMO batch de datos actual.

    Cold start (metricas_prev_reevaluado is None):
      - n_zones >= 1
      - pct_outliers < 0.40

    Actualización (hay métricas reevaluadas del modelo anterior):
      - 2 <= n_zones <= 10
      - pct_outliers < 0.20
      - silhouette >= anterior reevaluado  (igual aprueba: datos más recientes)
      - Si el modelo anterior es obsoleto (no asigna nada), se omite la comparación
        de silhouette — el nuevo gana automáticamente.

    Retorna (aprobado: bool, razon_rechazo: str | None)
    """
    score = metricas["silhouette_score"]
    n_zones = metricas["n_zones"]
    pct_out = metricas["pct_outliers"]

    if metricas_prev_reevaluado is None:
        # Cold start: criterios relajados — cualquier modelo es mejor que ninguno
        if n_zones < 1:
            return False, f"n_zones={n_zones}: no se formó ningún cluster"
        if pct_out >= 0.40:
            return False, f"pct_outliers={pct_out:.2%} supera el límite del 40% (cold start)"
    else:
        if n_zones < 2 or n_zones > 10:
            return False, f"n_zones={n_zones} fuera del rango [2, 10]"
        if pct_out >= 0.20:
            return False, f"pct_outliers={pct_out:.2%} supera el límite del 20%"

        if metricas_prev_reevaluado.get("obsoleto"):
            # Modelo anterior no asigna ningún punto del batch actual —
            # el nuevo gana automáticamente en la comparación de silhouette.
            pass
        else:
            prev_score = float(metricas_prev_reevaluado.get("silhouette_score") or -1.0)
            if score < prev_score:
                return False, (
                    f"silhouette={score:.4f} por debajo del modelo anterior "
                    f"reevaluado sobre batch actual ({prev_score:.4f})"
                )

    return True, None
