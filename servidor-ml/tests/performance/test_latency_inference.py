"""
Prueba de rendimiento (latencia) sobre POST /inference/assign-zone.

No es un test de pytest con asserts de negocio — es una herramienta de medición para
generar evidencia de latencia media y p95 para el reporte académico.

Uso (con la API corriendo y accesible):
    cd servidor-ml
    python tests/performance/test_latency_inference.py
    python tests/performance/test_latency_inference.py --url http://localhost:8000 --n 200 --warmup 20

Requiere que la API esté arriba (`python main.py` desde servidor-ml/) y que el modelo
tenga al menos un centroide cargado (si no, igual mide latencia, pero todas las
respuestas serán mode='no_model').
"""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import requests

# Coordenadas base tomadas del seed data conocido (mismo patrón que collections/TreasureFlow-ML.postman_collection.json):
# zonas reales de Tuxtla (Norte/Centro/Sur) + offset aleatorio pequeño para no repetir el mismo punto exacto.
COORDS_BASE_EN_ZONA = [
    (16.7823, -93.1156),
    (16.7550, -93.1290),
    (16.7460, -93.1010),
]
COORD_OUTLIER = (16.9500, -93.4000)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def generar_payload(i: int) -> dict:
    # 80% de las peticiones simulan tráfico real cerca de zonas conocidas, 20% outliers,
    # para que la medición de latencia no dependa de un único punto fijo.
    if random.random() < 0.8:
        lat_base, lng_base = random.choice(COORDS_BASE_EN_ZONA)
    else:
        lat_base, lng_base = COORD_OUTLIER

    jitter = lambda: random.uniform(-0.01, 0.01)
    return {
        "publication_id": None,
        "lat": lat_base + jitter(),
        "lng": lng_base + jitter(),
    }


def medir_latencias(base_url: str, n: int, warmup: int) -> list[float]:
    session = requests.Session()

    # Warmup: no se mide, evita que el primer request (handshake TCP, conexión a BD,
    # JIT de import) infle artificialmente la latencia media.
    for _ in range(warmup):
        session.post(f"{base_url}/inference/assign-zone", json=generar_payload(0), timeout=10)

    latencias_ms = []
    for i in range(n):
        payload = generar_payload(i)
        inicio = time.perf_counter()
        resp = session.post(f"{base_url}/inference/assign-zone", json=payload, timeout=10)
        fin = time.perf_counter()

        if resp.status_code != 200:
            raise RuntimeError(
                f"Request {i} devolvió status {resp.status_code} (esperado 200): {resp.text}"
            )
        latencias_ms.append((fin - inicio) * 1000)

    return latencias_ms


def percentil(datos: list[float], p: float) -> float:
    datos_ordenados = sorted(datos)
    k = (len(datos_ordenados) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(datos_ordenados) - 1)
    if f == c:
        return datos_ordenados[f]
    return datos_ordenados[f] + (datos_ordenados[c] - datos_ordenados[f]) * (k - f)


def main():
    parser = argparse.ArgumentParser(description="Mide latencia de POST /inference/assign-zone")
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL de la API")
    parser.add_argument("--n", type=int, default=100, help="Número de peticiones a medir")
    parser.add_argument("--warmup", type=int, default=10, help="Peticiones de calentamiento (no medidas)")
    args = parser.parse_args()

    try:
        health = requests.get(f"{args.url}/health", timeout=5)
    except requests.RequestException as exc:
        print(f"No se pudo conectar a {args.url}/health: {exc}")
        print("Verifica que la API esté corriendo: cd servidor-ml && python main.py")
        sys.exit(1)

    if health.status_code != 200:
        print(f"GET /health devolvió {health.status_code}, abortando medición.")
        sys.exit(1)

    health_json = health.json()
    if health_json.get("mode") == "no_model":
        print(
            "⚠️  Advertencia: la API está en modo 'no_model' (sin centroides cargados). "
            "La latencia medida es válida, pero todas las inferencias serán outliers."
        )

    print(f"Midiendo latencia de POST /inference/assign-zone — n={args.n}, warmup={args.warmup}")
    latencias_ms = medir_latencias(args.url, args.n, args.warmup)

    resumen = {
        "n_requests": len(latencias_ms),
        "latencia_media_ms": round(statistics.mean(latencias_ms), 2),
        "latencia_p50_ms": round(percentil(latencias_ms, 50), 2),
        "latencia_p95_ms": round(percentil(latencias_ms, 95), 2),
        "latencia_p99_ms": round(percentil(latencias_ms, 99), 2),
        "latencia_min_ms": round(min(latencias_ms), 2),
        "latencia_max_ms": round(max(latencias_ms), 2),
        "latencia_stdev_ms": round(statistics.stdev(latencias_ms), 2) if len(latencias_ms) > 1 else 0.0,
    }

    print("\n--- Resumen de latencia ---")
    for k, v in resumen.items():
        print(f"{k}: {v}")

    print("\n--- Para copiar al reporte ---")
    print(f"Latencia media inferencia: {resumen['latencia_media_ms']} ms")
    print(f"Latencia p95: {resumen['latencia_p95_ms']} ms")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    salida = RESULTS_DIR / "latency_report.json"
    with open(salida, "w") as f:
        json.dump(resumen, f, indent=2)
    print(f"\nReporte guardado en: {salida}")


if __name__ == "__main__":
    main()
