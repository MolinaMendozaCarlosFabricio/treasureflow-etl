"""
Orquestador principal del pipeline de entrenamiento ML.

Uso:
    from training.train import ejecutar_pipeline_completo
    ejecutar_pipeline_completo(criterion='predictive')
"""
import logging
from datetime import date

import numpy as np
from sklearn.cluster import DBSCAN

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import config
from db.almacen import (
    fetch_processed_publications,
    get_active_model,
    get_active_centroids_for_material,
    has_any_model,
    count_total_publications,
    get_next_version,
)
from db.transaccional import fetch_material_type_ids
from training.pca_analysis import preparar_features, serializar_pca
from training.evaluate import calcular_metricas, reevaluar_modelo_anterior, evaluar_aprobacion
from training.register import registrar_modelo, notificar_persona3

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)


def _verificar_pureza_material(df, labels: np.ndarray) -> None:
    """Lanza AssertionError si algún cluster contiene más de un material."""
    clustered = df[labels != -1].copy()
    clustered["_label"] = labels[labels != -1]
    for cid, grupo in clustered.groupby("_label"):
        materiales = grupo["material_type_id"].unique()
        assert len(materiales) == 1, (
            f"Cluster {cid} contiene {len(materiales)} materiales distintos: {materiales}"
        )


def _serializar_para_json(d: dict) -> dict:
    """Convierte valores no serializables (date, Decimal) a string/float para JSONB."""
    resultado = {}
    for k, v in d.items():
        if hasattr(v, "isoformat"):
            resultado[k] = v.isoformat()
        elif hasattr(v, "__float__"):
            resultado[k] = float(v)
        else:
            resultado[k] = v
    return resultado


def ejecutar_pipeline_completo(
    criterion: str,
    material_type_id: str | None = None,
) -> bool:
    """
    Pipeline completo de entrenamiento multi-material.

    DBSCAN corre una sola vez sobre el espacio combinado [x_m, y_m, onehot*W]
    con metric='euclidean'. El peso W garantiza que no se mezclen materiales.
    Luego se registra una model_version separada por cada material presente.

    La aprobación compara nuevo vs anterior REEVALUADO sobre el batch actual,
    no contra las métricas históricas guardadas del anterior entrenamiento.

    Args:
        criterion: 'predictive' | 'preventive' | 'corrective' | 'cold_start'
        material_type_id: si se provee, solo se registra/evalúa ese material.
            Útil para reentrenamiento correctivo disparado por el observer
            cuando la deriva afecta a un material específico.

    Retorna True si al menos un material fue aprobado.
    """
    logger.info("=== Iniciando pipeline de entrenamiento [%s] ===", criterion)

    # 1. Parámetros según contexto global
    is_cold_start = not has_any_model()
    if is_cold_start:
        criterion = "cold_start"
        min_samples = config.COLD_START_MIN_SAMPLES
    else:
        min_samples = config.ML_MIN_SAMPLES

    # 2. Cargar datos
    df = fetch_processed_publications()
    n_total = len(df)
    logger.info("Publicaciones cargadas: %d", n_total)

    if is_cold_start and n_total < config.COLD_START_UMBRAL:
        logger.warning(
            "Cold start requiere mínimo %d publicaciones, solo hay %d. Abortando.",
            config.COLD_START_UMBRAL,
            n_total,
        )
        return False

    if n_total < 2:
        logger.warning("Datos insuficientes para entrenar (%d registros). Abortando.", n_total)
        return False

    # 3. Filtrar filas con material desconocido
    known_materials = set(fetch_material_type_ids())
    df = df[
        df["material_type_id"].notna()
        & df["material_type_id"].astype(str).isin(known_materials)
    ].copy()

    if len(df) < 2:
        logger.warning("Sin publicaciones con material_type_id válido. Abortando.")
        return False

    # 4. Preparar features: proyección equirectangular + one-hot + W
    features = preparar_features(df, config.ML_EPS_METROS)
    logger.info("PCA varianza explicada: %.4f | W=%.2f", features["explained_var"], features["W"])

    # 5. DBSCAN en espacio euclidiano combinado
    modelo_dbscan = DBSCAN(
        eps=config.ML_EPS_METROS,
        min_samples=min_samples,
        metric="euclidean",
    ).fit(features["X_combined"])

    labels = modelo_dbscan.labels_
    df["cluster_id"] = labels

    n_zones_global = len(set(labels)) - (1 if -1 in labels else 0)
    n_outliers = int((labels == -1).sum())
    logger.info(
        "Zonas totales detectadas: %d | Outliers: %d / %d",
        n_zones_global,
        n_outliers,
        len(df),
    )

    # 6. Verificar pureza: ningún cluster debe mezclar materiales
    try:
        _verificar_pureza_material(df, labels)
    except AssertionError as exc:
        logger.error("Fallo de pureza de material: %s", exc)
        return False

    # 7. Loop por material — métricas, reevaluación, aprobación y registro individual
    pca_bytes = serializar_pca(features["pca"])
    materiales_con_clusters = (
        df[df["cluster_id"] != -1]["material_type_id"].astype(str).unique()
    )

    any_approved = False

    # Filtrar por material si el reentrenamiento fue disparado para uno específico
    if material_type_id is not None:
        materiales_con_clusters = [
            m for m in materiales_con_clusters if str(m) == str(material_type_id)
        ]
        if not materiales_con_clusters:
            logger.warning(
                "Material %s no tiene clusters en el batch actual. Abortando.", material_type_id
            )
            return False

    for material_id in materiales_con_clusters:
        mask_mat = df["material_type_id"].astype(str) == material_id
        df_mat = df[mask_mat]
        labels_mat = df_mat["cluster_id"].values
        X_rad_mat = features["X_rad"][mask_mat.values]

        # Centroides del modelo nuevo para este material
        centroides = []
        for cid in sorted(set(labels_mat)):
            if cid == -1:
                continue
            puntos = df_mat[df_mat["cluster_id"] == cid]
            centroides.append(
                {
                    "zone_id": int(cid),
                    "centroid_lat": float(puntos["lat"].mean()),
                    "centroid_lng": float(puntos["lng"].mean()),
                    "n_publications": len(puntos),
                }
            )

        # (a) Métricas del modelo nuevo sobre el batch actual
        metricas_nuevo = calcular_metricas(X_rad_mat, labels_mat, features["explained_var"])
        logger.info(
            "[%s] nuevo — silhouette=%.4f pct_outliers=%.2f%% n_zones=%d",
            material_id[:8],
            metricas_nuevo["silhouette_score"],
            metricas_nuevo["pct_outliers"] * 100,
            metricas_nuevo["n_zones"],
        )

        # (b) Métricas históricas del modelo anterior (guardadas cuando entrenó)
        modelo_activo_mat = get_active_model(material_id)
        metricas_prev_historico = dict(modelo_activo_mat) if modelo_activo_mat else None

        # (c) Reevaluación del modelo anterior sobre el batch actual
        metricas_prev_reevaluado = None
        if not is_cold_start and modelo_activo_mat is not None:
            prev_data = get_active_centroids_for_material(material_id)
            if prev_data:
                metricas_prev_reevaluado = reevaluar_modelo_anterior(
                    centroids=prev_data["centroids"],
                    eps_meters=prev_data["eps_meters"],
                    X_rad_mat=X_rad_mat,
                    explained_var=features["explained_var"],
                )
                if metricas_prev_reevaluado.get("obsoleto"):
                    logger.warning(
                        "[%s] Modelo anterior obsoleto — no asigna ningún punto del batch actual",
                        material_id[:8],
                    )
                else:
                    logger.info(
                        "[%s] anterior reevaluado — silhouette=%.4f pct_outliers=%.2f%%",
                        material_id[:8],
                        metricas_prev_reevaluado["silhouette_score"],
                        metricas_prev_reevaluado["pct_outliers"] * 100,
                    )

        # Decisión de aprobación: nuevo vs anterior REEVALUADO (misma población)
        aprobado, razon_rechazo = evaluar_aprobacion(metricas_nuevo, metricas_prev_reevaluado)

        # Log de trazabilidad: tres conjuntos de métricas para auditoría posterior
        comparison_log = {
            "nuevo": _serializar_para_json(metricas_nuevo),
            "prev_historico": _serializar_para_json(metricas_prev_historico) if metricas_prev_historico else None,
            "prev_reevaluado": _serializar_para_json(metricas_prev_reevaluado) if metricas_prev_reevaluado else None,
        }

        version = get_next_version(material_id)
        registrar_modelo(
            material_type_id=material_id,
            version=version,
            metricas=metricas_nuevo,
            criterion=criterion,
            scaler_bytes=b"",
            pca_bytes=pca_bytes,
            aprobado=aprobado,
            rejection_reason=razon_rechazo,
            centroides=centroides if aprobado else [],
            batch_date=date.today(),
            comparison_log=comparison_log,
        )

        if aprobado:
            logger.info("Material %s APROBADO — versión %s", material_id[:8], version)
            any_approved = True
        else:
            logger.warning(
                "Material %s RECHAZADO — %s", material_id[:8], razon_rechazo
            )

    # 8. Notificar a Persona 3 si al menos un material fue aprobado
    if any_approved:
        notificar_persona3()

    logger.info("=== Pipeline finalizado [%s] any_approved=%s ===", criterion, any_approved)
    return any_approved
