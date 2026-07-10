"""
Consumidor RabbitMQ para solicitudes de asignación de zona.

Escucha la cola 'ml.zone-assign-requests' ligada al exchange 'treasureflow.ml'
con routing key 'zone.assign.requested'. Por cada mensaje reutiliza la misma
lógica de assign_zone() que usa el endpoint HTTP /inference/assign-zone, guarda
el resultado en inference_log y publica la respuesta a 'zone.assign.completed'.

Corre como daemon thread dentro del proceso de FastAPI para compartir el estado
en memoria (_state con centroides) ya cargado en el startup del servidor.
"""
import json
import logging
import threading
import time

import pika

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import config
from inference.predict import assign_zone
from inference.loader import get_state
from db.almacen import save_inference_log

logger = logging.getLogger(__name__)

EXCHANGE        = "treasureflow.ml"
QUEUE           = "ml.zone-assign-requests"
ROUTING_KEY_IN  = "zone.assign.requested"
ROUTING_KEY_OUT = "zone.assign.completed"


def _on_message(ch, method, properties, body):
    pub_id = "unknown"
    try:
        data             = json.loads(body)
        pub_id           = data["publication_id"]
        lat              = float(data["lat"])
        lng              = float(data["lng"])
        material_type_id = data.get("material_type_id")
    except Exception as exc:
        logger.warning("[Consumer] Mensaje malformado (pub=%s): %s — descartado", pub_id, exc)
        ch.basic_ack(delivery_tag=method.delivery_tag)
        return

    # Reutiliza la misma lógica que el endpoint HTTP /inference/assign-zone
    result    = assign_zone(lat, lng, material_type_id)
    state     = get_state()
    mat_key   = str(material_type_id) if material_type_id else None
    model_version = state["active_versions"].get(mat_key) if mat_key else None
    result["model_version"] = model_version

    # Guardar en inference_log — best-effort: si falla, igual publicamos el resultado
    try:
        save_inference_log(
            publication_id=pub_id,
            lat=lat,
            lng=lng,
            zone_id=result["zone_id"],
            distance_meters=result["distance_meters"],
            assigned=result["assigned"],
            model_version=model_version,
            material_type_id=material_type_id,
        )
    except Exception as exc:
        logger.error(
            "[Consumer] Fallo al guardar inference_log (pub=%s): %s", pub_id, exc
        )

    # Publicar resultado — SIEMPRE, incluso en no_model / no_model_for_material
    payload = {
        "publication_id":  pub_id,
        "zone_id":         result["zone_id"],
        "model_version":   model_version,
        "assigned":        result["assigned"],
        "distance_meters": result["distance_meters"],
        "mode":            result["mode"],
    }
    ch.basic_publish(
        exchange=EXCHANGE,
        routing_key=ROUTING_KEY_OUT,
        body=json.dumps(payload),
        properties=pika.BasicProperties(
            content_type="application/json",
            delivery_mode=2,
            correlation_id=str(pub_id),
        ),
    )
    ch.basic_ack(delivery_tag=method.delivery_tag)


def _run_consumer() -> None:
    """Loop bloqueante con reconexión automática ante caídas de conexión."""
    while True:
        try:
            params = pika.URLParameters(config.RABBITMQ_URL)
            conn   = pika.BlockingConnection(params)
            ch     = conn.channel()
            ch.exchange_declare(exchange=EXCHANGE, exchange_type="topic", durable=True)
            ch.queue_declare(queue=QUEUE, durable=True)
            ch.queue_bind(queue=QUEUE, exchange=EXCHANGE, routing_key=ROUTING_KEY_IN)
            ch.basic_qos(prefetch_count=1)
            ch.basic_consume(queue=QUEUE, on_message_callback=_on_message)
            logger.info("[Consumer] Listo — escuchando %s → %s", EXCHANGE, QUEUE)
            ch.start_consuming()
        except Exception as exc:
            logger.error("[Consumer] Conexión perdida, reintentando en 5 s: %s", exc)
            time.sleep(5)


def start_consumer_thread() -> threading.Thread:
    """Arranca el consumidor como daemon thread y retorna la referencia al hilo."""
    t = threading.Thread(target=_run_consumer, name="rabbitmq-consumer", daemon=True)
    t.start()
    return t
