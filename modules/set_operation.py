import pandas as pd

def filter_by_sets(df: pd.DataFrame, budget: int, jarak: int, min_rating: float) -> pd.DataFrame:
    """
    Operasi Himpunan:
    A = {menu | harga <= budget}
    B = {menu | jarak <= jarak_max}
    C = {menu | rating >= min_rating}
    
    Hasil = A ∩ (B ∪ C)
    
    Sesuai model Boolean: budget WAJIB, jarak ATAU rating boleh salah satu
    """
    A = set(df[df["harga"] <= budget].index)
    B = set(df[df["jarak"] <= jarak].index)
    C = set(df[df["rating"] >= min_rating].index)

    B_union_C = B | C
    result_idx = A & B_union_C

    return df.loc[sorted(result_idx)].reset_index(drop=True)


def get_set_info(df: pd.DataFrame, budget: int, jarak: int, min_rating: float) -> dict:
    """
    Mengembalikan ukuran setiap himpunan dan operasi turunannya.
    """
    A = set(df[df["harga"] <= budget].index)
    B = set(df[df["jarak"] <= jarak].index)
    C = set(df[df["rating"] >= min_rating].index)

    B_union_C = B | C
    A_inter = A & B_union_C
    A_inter_B = A & B
    A_inter_C = A & C

    all_idx = set(df.index)
    outside = all_idx - (A | B | C)

    return {
        "A": len(A),
        "B": len(B),
        "C": len(C),
        "B_union_C": len(B_union_C),
        "A_inter_B": len(A_inter_B),
        "A_inter_C": len(A_inter_C),
        "result": len(A_inter),
        "outside": len(outside),
        "A_set": A,
        "B_set": B,
        "C_set": C,
    }


def get_complement(df: pd.DataFrame, himpunan: set) -> set:
    """
    Komplemen himpunan terhadap semesta (seluruh data)
    """
    semesta = set(df.index)
    return semesta - himpunan
