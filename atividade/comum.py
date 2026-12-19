from pathlib import Path
import re
import pandas as pd

BASE = Path(__file__).resolve().parent
DADOS = BASE / "dataset_chamados_com_responsavel.csv"
MODELOS = BASE / "modelos"
RESULTADOS = BASE / "resultados"
COLUNAS = ["texto", "categoria", "responsável"]


def limpar_texto(texto: str) -> str:
    """Converte para minúsculas e remove pontuação e espaços extras."""
    return " ".join(re.sub(r"[^\w\s]|_", " ", texto.casefold()).split())


def carregar_dados() -> pd.DataFrame:
    df = pd.read_csv(DADOS, encoding="utf-8-sig")
    faltantes = set(COLUNAS) - set(df.columns)
    if faltantes:
        raise ValueError(f"Colunas ausentes no CSV: {sorted(faltantes)}")
    df = df[COLUNAS].copy()
    if df.isna().any().any():
        raise ValueError("O CSV contém campos vazios.")
    for coluna in COLUNAS:
        df[coluna] = df[coluna].astype(str).str.strip()
    df["texto_limpo"] = df["texto"].map(limpar_texto)
    if (df[COLUNAS + ["texto_limpo"]] == "").any().any():
        raise ValueError("O CSV contém campos vazios após a limpeza.")
    return df

