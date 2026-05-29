import numpy as np
import pandas as pd
from typing import Tuple

def build_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, list]:
    """
    Membangun matriks numerik M ∈ ℝ^(n×3) dari DataFrame.
    
    Kolom matriks: [harga, jarak, rating]
    Setiap baris mewakili satu menu makanan.
    
    Returns:
        M   : numpy array shape (n, 3)
        cols: nama kolom
    """
    cols = ["harga", "jarak", "rating"]
    M = df[cols].values.astype(float)
    return M, cols


def normalize_matrix(M: np.ndarray) -> np.ndarray:
    """
    Normalisasi min-max per kolom:
    m_ij = (x_ij - min_j) / (max_j - min_j)
    
    Untuk budget dan jarak: diinvers (1 - norm) karena lebih kecil lebih baik.
    Untuk rating: langsung (lebih besar lebih baik).
    
    Returns:
        M_norm: matriks ternormalisasi shape (n, 3)
              kolom 0 = budget score (inverted)
              kolom 1 = jarak score (inverted)
              kolom 2 = rating score
    """
    M_norm = np.zeros_like(M)
    for j in range(M.shape[1]):
        col = M[:, j]
        min_v = col.min()
        max_v = col.max()
        denom = max_v - min_v
        if denom == 0:
            M_norm[:, j] = 0.5
        else:
            M_norm[:, j] = (col - min_v) / denom

    M_norm[:, 0] = 1 - M_norm[:, 0]
    M_norm[:, 1] = 1 - M_norm[:, 1]

    return M_norm


def weighted_score(M_norm: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Menghitung skor akhir sebagai kombinasi linear bobot × atribut:
    
    score_i = w1 * budget_score_i + w2 * jarak_score_i + w3 * rating_score_i
    
    Args:
        M_norm  : matriks ternormalisasi (n, 3)
        weights : array bobot [w1, w2, w3] (sudah dinormalisasi total = 1)
    
    Returns:
        scores: array skor akhir shape (n,)
    """
    return M_norm @ weights


def matrix_to_df(M: np.ndarray, names: list, normalized: bool = False) -> pd.DataFrame:
    """
    Konversi matriks numpy ke DataFrame yang lebih mudah dibaca.
    """
    if normalized:
        cols = ["Budget Score", "Jarak Score", "Rating Score"]
    else:
        cols = ["Harga (Rp)", "Jarak (m)", "Rating"]
    df = pd.DataFrame(M, columns=cols)
    df.index = names
    return df
