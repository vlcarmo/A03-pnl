import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from comum import carregar_dados, MODELOS, RESULTADOS

SEMENTE = 42


def dividir_dados(df):
    # Um texto normalizado não pode aparecer em ambos os conjuntos.
    grupos = df[["texto_limpo", "categoria", "responsável"]].drop_duplicates()
    if grupos["texto_limpo"].duplicated().any():
        raise ValueError("Há textos iguais com rótulos diferentes. Revise o CSV.")
    estratos = grupos["categoria"] + " | " + grupos["responsável"]
    treino, teste = train_test_split(
        grupos["texto_limpo"], test_size=0.2, random_state=SEMENTE,
        stratify=estratos
    )
    return df[df["texto_limpo"].isin(treino)], df[df["texto_limpo"].isin(teste)]


def treinar_e_avaliar(treino, teste, coluna, nome):
    modelo = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        RandomForestClassifier(n_estimators=150, random_state=SEMENTE, n_jobs=-1)
    )
    modelo.fit(treino["texto_limpo"], treino[coluna])
    previsto = modelo.predict(teste["texto_limpo"])
    real = teste[coluna]
    classes = list(modelo.classes_)
    acuracia = accuracy_score(real, previsto)
    relatorio = classification_report(real, previsto, labels=classes,
                                      output_dict=True, zero_division=0)
    joblib.dump(modelo, MODELOS / f"modelo_{nome}.pkl")
    pd.DataFrame(relatorio).transpose().to_csv(
        RESULTADOS / f"relatorio_{nome}.csv", encoding="utf-8-sig"
    )
    previsoes = teste[["texto", coluna]].copy()
    previsoes["previsto"] = previsto
    previsoes["correto"] = real.to_numpy() == previsto
    previsoes.to_csv(RESULTADOS / f"previsoes_{nome}.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay.from_predictions(real, previsto, labels=classes,
        display_labels=classes, cmap="Blues", xticks_rotation=45, ax=ax, colorbar=False)
    ax.set_title(f"Matriz de confusão de {nome}")
    fig.tight_layout()
    fig.savefig(RESULTADOS / f"matriz_{nome}.png", dpi=150)
    plt.close(fig)
    print(f"Acurácia de {nome}: {acuracia:.2%}")
    return {"acuracia": acuracia, "por_classe": {
        classe: relatorio[classe] for classe in classes
    }}


def main():
    MODELOS.mkdir(exist_ok=True)
    RESULTADOS.mkdir(exist_ok=True)
    df = carregar_dados()
    df.groupby(["categoria", "responsável"]).size().rename("quantidade").to_csv(
        RESULTADOS / "distribuicao.csv", encoding="utf-8-sig"
    )
    treino, teste = dividir_dados(df)
    resumo = {"total": len(df), "textos_distintos": int(df["texto_limpo"].nunique()),
              "treino": len(treino), "teste": len(teste),
              "categoria": treinar_e_avaliar(treino, teste, "categoria", "categoria"),
              "responsavel": treinar_e_avaliar(treino, teste, "responsável", "responsavel")}
    (RESULTADOS / "resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Treino: {len(treino)} | Teste: {len(teste)}")
    print("Modelos salvos em modelos/ e avaliações em resultados/.")


if __name__ == "__main__":
    main()

