import pandas as pd

def evaluate_boolean(B: int, J: int, R: int) -> int:
    """
    Model Boolean dari Mini Riset Kelompok 6:
    F(B, J, R) = B ∧ (J ∨ R)
    
    B = 1 jika budget sesuai (harga <= budget user)
    J = 1 jika jarak dekat (jarak <= jarak max user)
    R = 1 jika rating bagus (rating >= min_rating user)
    
    Returns 1 (direkomendasikan) atau 0 (tidak)
    """
    return int(B and (J or R))


def generate_truth_table() -> pd.DataFrame:
    """
    Menghasilkan tabel kebenaran lengkap untuk F(B,J,R) = B ∧ (J ∨ R)
    8 kombinasi input (2^3)
    """
    rows = []
    for B in [0, 1]:
        for J in [0, 1]:
            for R in [0, 1]:
                JorR = int(J or R)
                F = evaluate_boolean(B, J, R)
                rows.append({
                    "B (Budget Sesuai)": B,
                    "J (Jarak Dekat)": J,
                    "R (Rating Baik)": R,
                    "J ∨ R": JorR,
                    "F = B ∧ (J ∨ R)": F,
                    "Rekomendasi": "✅ Direkomendasikan" if F == 1 else "❌ Tidak"
                })
    return pd.DataFrame(rows)


def explain_decision(B: int, J: int, R: int) -> str:
    """
    Menjelaskan alasan keputusan rekomendasi secara naratif.
    """
    F = evaluate_boolean(B, J, R)
    b_str = "sesuai budget ✓" if B else "melebihi budget ✗"
    j_str = "dekat ✓" if J else "jauh ✗"
    r_str = "bagus ✓" if R else "rendah ✗"

    reason = f"Budget: {b_str} | Jarak: {j_str} | Rating: {r_str}"

    if F == 1:
        if J and R:
            detail = "Budget sesuai, jarak dekat DAN rating bagus → sangat direkomendasikan!"
        elif J:
            detail = "Budget sesuai dan jarak dekat (meski rating rendah) → direkomendasikan."
        else:
            detail = "Budget sesuai dan rating bagus (meski agak jauh) → direkomendasikan."
    else:
        if not B:
            detail = "Budget tidak sesuai → tidak direkomendasikan (syarat mutlak gagal)."
        else:
            detail = "Budget sesuai tapi jarak jauh DAN rating rendah → tidak direkomendasikan."

    return f"{reason}\n→ {detail}"
