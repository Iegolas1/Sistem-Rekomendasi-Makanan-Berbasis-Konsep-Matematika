import numpy as np
from typing import Tuple, Optional

def solve_spl(w_budget: int, w_jarak: int, w_rating: int) -> Tuple[Optional[np.ndarray], str]:
    """
    Menyelesaikan SPL 3 variabel untuk mencari bobot optimal w1, w2, w3.
    
    Sistem persamaan:
    (1) w1 + w2 + w3 = 1               → normalisasi total bobot
    (2) w_budget * w1 - w_jarak * w2 = 0  → rasio budget vs jarak
    (3) w_rating * w2 - w_jarak * w3 = 0  → rasio rating vs jarak
    
    Diselesaikan dengan numpy.linalg.solve (eliminasi Gauss)
    
    Args:
        w_budget: preferensi bobot budget dari user (slider 1-10)
        w_jarak : preferensi bobot jarak dari user
        w_rating: preferensi bobot rating dari user
    
    Returns:
        w_sol : array solusi [w1, w2, w3] atau None jika tidak ada solusi unik
        detail: string representasi matriks augmented
    """
    A = np.array([
        [1.0,          1.0,          1.0  ],
        [float(w_budget), -float(w_jarak), 0.0  ],
        [0.0,          float(w_rating), -float(w_jarak)]
    ])
    b = np.array([1.0, 0.0, 0.0])

    try:
        det = np.linalg.det(A)
        if abs(det) < 1e-10:
            return None, "Determinan ≈ 0, sistem tidak memiliki solusi unik."

        w_sol = np.linalg.solve(A, b)

        if np.any(w_sol < 0):
            total = w_budget + w_jarak + w_rating
            w_sol = np.array([w_budget/total, w_jarak/total, w_rating/total])

        w_sol = np.abs(w_sol)
        w_sol = w_sol / w_sol.sum()

        Ab = np.column_stack([A, b])
        detail = _format_augmented(Ab)

        return w_sol, detail

    except np.linalg.LinAlgError as e:
        return None, str(e)


def get_weights_from_spl(w_budget: int, w_jarak: int, w_rating: int) -> np.ndarray:
    """
    Wrapper cepat — mengembalikan array bobot [w1, w2, w3].
    Jika SPL gagal, fallback ke proporsi sederhana.
    """
    w_sol, _ = solve_spl(w_budget, w_jarak, w_rating)
    if w_sol is not None:
        return w_sol
    total = w_budget + w_jarak + w_rating
    return np.array([w_budget/total, w_jarak/total, w_rating/total])


def _format_augmented(Ab: np.ndarray) -> str:
    """
    Format matriks augmented [A|b] sebagai string yang mudah dibaca.
    """
    lines = ["Matriks Augmented [A|b]:"]
    lines.append("-" * 55)
    labels = ["Persamaan 1 (normalisasi):",
              "Persamaan 2 (rasio B vs J):",
              "Persamaan 3 (rasio R vs J):"]
    for i, row in enumerate(Ab):
        row_str = "  ".join([f"{v:8.3f}" for v in row[:-1]])
        row_str += f"  |  {row[-1]:6.3f}"
        lines.append(f"{labels[i]:28s}  [ {row_str} ]")
    lines.append("-" * 55)
    return "\n".join(lines)


def determinant_check(w_budget: int, w_jarak: int, w_rating: int) -> dict:
    """
    Analisis determinan — apakah sistem memiliki solusi unik?
    Berguna untuk tab analisis matriks.
    """
    A = np.array([
        [1.0, 1.0, 1.0],
        [float(w_budget), -float(w_jarak), 0.0],
        [0.0, float(w_rating), -float(w_jarak)]
    ])
    det = np.linalg.det(A)
    return {
        "det": det,
        "unik": abs(det) > 1e-10,
        "status": "Solusi unik ✅" if abs(det) > 1e-10 else "Tidak ada solusi unik ❌"
    }
