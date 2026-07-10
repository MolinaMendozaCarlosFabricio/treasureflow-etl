"""
Daemon persistente de emergencia — reentrenamiento correctivo.

Escucha el canal PostgreSQL 'alerta_modelo' en la BD de Almacenamiento
(inference_log vive aquí). Cuando el trigger trg_model_drift_by_material
detecta deriva en un material específico emite:
    SELECT pg_notify('alerta_modelo', '{"event":"degradation",
        "criterion":"corrective","material_type_id":"<uuid>",
        "total":<n>,"outliers":<n>}');

Al recibir esa señal dispara el pipeline de entrenamiento correctivo
SOLO para el material afectado, no para todos.
"""
import json
import logging
import select
import sys
import os
import threading

import psycopg2
import psycopg2.extensions

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import config
from db.almacen import get_connection
from training.train import ejecutar_pipeline_completo

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# Flag para evitar entrenamientos simultáneos
_training_lock = threading.Lock()


def _run_corrective(material_type_id: str | None) -> None:
    try:
        ejecutar_pipeline_completo(
            criterion="corrective",
            material_type_id=material_type_id,
        )
    finally:
        _training_lock.release()


def _procesar_notificacion(payload_str: str) -> None:
    try:
        payload = json.loads(payload_str)
    except json.JSONDecodeError:
        logger.warning("[Observer] Payload inválido recibido en canal: %r", payload_str)
        return

    if payload.get("event") != "degradation":
        logger.debug("[Observer] Evento ignorado: %s", payload.get("event"))
        return

    material_type_id = payload.get("material_type_id")
    logger.info(
        "[Observer] Deriva detectada — material=%s total=%s outliers=%s",
        material_type_id,
        payload.get("total"),
        payload.get("outliers"),
    )

    if not _training_lock.acquire(blocking=False):
        logger.warning(
            "[Observer] Reentrenamiento ya en curso — señal para material %s ignorada",
            material_type_id,
        )
        return

    threading.Thread(
        target=_run_corrective,
        args=(material_type_id,),
        daemon=True,
    ).start()


def iniciar_observador_emergencias() -> None:
    """
    Abre una conexión persistente a la BD de Almacenamiento y escucha el canal
    ML_NOTIFY_CHANNEL indefinidamente usando select() para no quemar CPU.
    """
    canal = config.ML_NOTIFY_CHANNEL
    logger.info("[Observer] Iniciado — escuchando canal '%s' en BD Almacén", canal)

    conn = get_connection()
    conn.set_isolation_level(psycopg2.extensions.ISOLATION_LEVEL_AUTOCOMMIT)

    with conn.cursor() as cur:
        cur.execute(f"LISTEN {canal};")

    logger.info("[Observer] LISTEN activado en canal '%s'", canal)

    while True:
        # Bloquear eficientemente hasta 30 s; si no llega nada, continuar el loop
        readable, _, _ = select.select([conn], [], [], 30)
        if not readable:
            continue  # timeout keepalive — mantiene el socket activo

        conn.poll()
        while conn.notifies:
            notify = conn.notifies.pop(0)
            logger.info(
                "[Observer] Notificación recibida — canal=%s pid=%d payload=%s",
                notify.channel,
                notify.pid,
                notify.payload,
            )
            threading.Thread(
                target=_procesar_notificacion,
                args=(notify.payload,),
                daemon=True,
            ).start()


if __name__ == "__main__":
    iniciar_observador_emergencias()
