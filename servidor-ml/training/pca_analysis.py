import math
import pickle
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

EARTH_RADIUS_M = 6_371_000


def preparar_features(df: pd.DataFrame, eps_meters: float) -> dict:
    """
    Construye el espacio de features combinado para DBSCAN multi-material.

    Proyección equirectangular + one-hot encoding de material_type_id.
    El peso W garantiza que dos puntos de distinto material siempre tengan
    distancia euclidiana > eps_meters, impidiendo que DBSCAN los una.

    Retorna un dict con:
        X_combined   - array para DBSCAN (euclidean): [x_m, y_m, onehot*W]
        X_rad        - array para silueta (haversine): [[lat_rad, lng_rad]]
        lat_ref      - latitud de referencia usada en la proyección
        lng_ref      - longitud de referencia usada en la proyección
        pca          - objeto PCA ajustado (sin W, solo para varianza)
        explained_var- varianza explicada por 2 componentes PCA
        W            - peso aplicado a las columnas one-hot
    """
    lat_ref = float(df["lat"].mean())
    lng_ref = float(df["lng"].mean())

    lats = df["lat"].values.astype(float)
    lngs = df["lng"].values.astype(float)

    x_m = np.radians(lngs - lng_ref) * EARTH_RADIUS_M * math.cos(math.radians(lat_ref))
    y_m = np.radians(lats - lat_ref) * EARTH_RADIUS_M

    material_ids = df["material_type_id"].astype(str).values
    unique_materials = sorted(set(material_ids))
    n_materials = len(unique_materials)
    mat_index = {m: i for i, m in enumerate(unique_materials)}

    onehot = np.zeros((len(df), n_materials), dtype=float)
    for row_idx, mat in enumerate(material_ids):
        onehot[row_idx, mat_index[mat]] = 1.0

    X_pca_input = np.column_stack([x_m, y_m, onehot])
    n_components = min(2, X_pca_input.shape[1], X_pca_input.shape[0])
    pca = PCA(n_components=n_components)
    pca.fit(X_pca_input)
    explained_var = float(pca.explained_variance_ratio_.sum())

    # W asegura que cualquier par de puntos con distinto material tenga
    # distancia euclidiana > eps_meters (la diferencia en la dimensión one-hot
    # entre dos categorías distintas es sqrt(2), multiplicada por W da > eps).
    W = (eps_meters / math.sqrt(2)) * 2
    X_combined = np.column_stack([x_m, y_m, onehot * W])

    X_rad = df[["lat_rad", "lng_rad"]].values.astype(float)

    return {
        "X_combined": X_combined,
        "X_rad": X_rad,
        "lat_ref": lat_ref,
        "lng_ref": lng_ref,
        "pca": pca,
        "explained_var": explained_var,
        "W": W,
    }


def serializar_pca(pca: PCA) -> bytes:
    """Serializa el objeto PCA con pickle para almacenar como BYTEA."""
    return pickle.dumps(pca)
