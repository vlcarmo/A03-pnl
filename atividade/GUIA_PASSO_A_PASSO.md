# Guia prático A03 Processamento de Linguagem Natural

## 1 Objetivo da atividade

Construir uma aplicação que recebe a descrição de um chamado técnico e sugere sua categoria e o profissional responsável. O projeto usa dois classificadores Random Forest, representação TF-IDF e uma interface Streamlit.


## 2 Preparar o ambiente no VS Code

1. Instale Python 3.12 e o VS Code, caso ainda não estejam disponíveis.
2. Abra o VS Code e escolha Arquivo → Abrir Pasta.
3. Selecione a pasta A03_Triagem_PNL.
4. Abra Terminal → Novo Terminal. O terminal deve estar na pasta do projeto.
5. Crie o ambiente virtual e instale as bibliotecas, executando os comandos um por vez no PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Se o comando py não existir, confira a instalação com python --version e use python -m venv .venv. No VS Code, pressione Ctrl+Shift+P, procure Python: Select Interpreter e selecione o Python de .venv. Os comandos acima usam o executável diretamente e dispensam ativação do ambiente.

O arquivo requirements.txt contém as dependências.

```text
pandas>=2.2,<4
scikit-learn>=1.5,<2
joblib>=1.4,<2
matplotlib>=3.9,<4
streamlit>=1.40,<2
```

Pandas lê os dados. Scikit-learn fornece TF-IDF, Random Forest e métricas. Joblib salva os modelos. Matplotlib desenha as matrizes. Streamlit cria a interface.

## 3 Etapa 1 Conhecer o dataset

Abra dataset_chamados_com_responsavel.csv no VS Code. As colunas são texto, categoria e responsável. O texto descreve o chamado. As outras duas colunas são as respostas esperadas durante o treinamento.

A base fornecida tem 3.000 linhas e 94 textos distintos. As categorias são Acesso, Hardware, Infraestrutura e Software. A distribuição observada é

| Categoria | Responsável | Quantidade |
| --- | --- | ---: |
| Acesso | Ana Souza | 771 |
| Hardware | Bruno Lima | 719 |
| Infraestrutura | Carla Mendes | 770 |
| Software | Diego Santos | 287 |
| Software | Eduardo Costa | 453 |

Observe que Software tem dois profissionais. O texto precisa fornecer pistas para distingui-los. A pasta resultados recebe a distribuição em CSV quando o treinamento é executado.

## 4 Etapa 2 Preparar os dados

Crie ou abra comum.py. Este módulo reúne os caminhos, a leitura do CSV e a função de limpeza usada tanto no treinamento quanto na interface.

```python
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
```

O comando read_csv carrega a tabela. A validação confere as colunas e rejeita campos vazios. A coluna texto_limpo guarda as descrições preparadas. Para o modelo de categoria, a entrada é texto_limpo e a resposta é categoria. Para o segundo modelo, a entrada é a mesma e a resposta é responsável.

## 5 Etapa 3 Processar os textos

A função limpar_texto converte letras para minúsculas com casefold, remove pontuação e ajusta espaços. Por exemplo, “Meu monitor não liga!” se torna “meu monitor não liga”. O projeto mantém acentos e números, pois podem carregar informação.

O TfidfVectorizer transforma palavras e pares de palavras em números. Termos relevantes para diferenciar documentos recebem pesos conforme sua frequência e sua distribuição na base. O vetorizador aprende somente com o conjunto de treino.

## 6 Etapa 4 Treinar os dois modelos

Abra treinar_modelos.py. O arquivo completo está abaixo.

```python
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
```

A função dividir_dados agrupa textos normalizados iguais e separa aproximadamente 80% dos grupos para treino e 20% para teste. Assim, uma descrição repetida não aparece nos dois conjuntos. A estratificação procura preservar a distribuição das combinações de categoria e responsável. A semente 42 torna a divisão reproduzível.

A função treinar_e_avaliar cria um pipeline com TF-IDF e Random Forest. O método fit aprende a partir dos textos e respostas. O método predict gera as previsões. A função é chamada duas vezes, uma para cada resposta. Os arquivos gerados ficam em modelos/.

Execute no terminal

```powershell
.\.venv\Scripts\python.exe treinar_modelos.py
```

Ao terminar, confira os arquivos modelo_categoria.pkl e modelo_responsavel.pkl. Se alterar o CSV ou o código de processamento, execute o treinamento novamente.

## 7 Etapa 5 Avaliar os resultados

O treinamento grava os resultados na pasta resultados/. Abra resumo.json para as métricas e os arquivos matriz_categoria.png e matriz_responsavel.png para as matrizes de confusão. Os CSVs relatorio_categoria.csv e relatorio_responsavel.csv incluem precisão, recall, F1 e suporte por classe.

A execução realizada neste projeto produziu 2.438 registros de treino e 562 de teste. A proporção por linhas ficou em cerca de 81,3% e 18,7%, devido ao agrupamento dos textos repetidos.

| Modelo | Acurácia no teste |
| --- | ---: |
| Categoria | 100,00% |
| Responsável | 94,31% |

A acurácia é a fração de previsões corretas. Na matriz de confusão, as linhas representam as classes reais e as colunas representam as previstas. A diagonal indica os acertos.

Na execução registrada, Diego Santos teve recall de 44,83%. Dos 58 registros reais dessa classe, 26 foram identificados corretamente e 32 foram atribuídos a Eduardo Costa. As demais classes tiveram recall de 100%. Para examinar exemplos, abra previsoes_responsavel.csv e filtre a coluna correto por False.

Os resultados refletem uma base com muitos textos repetidos e poucos padrões distintos. A avaliação com novos chamados reais pode apresentar desempenho diferente. Uma melhoria é coletar descrições mais variadas e revisar os rótulos de Software.

## 8 Etapa 6 Abrir a interface

Abra app.py. Ele carrega os dois modelos, recebe uma descrição e exibe as previsões com as pontuações estimadas.

```python
import joblib
import streamlit as st
from comum import limpar_texto, MODELOS

st.set_page_config(page_title="Triagem de chamados", page_icon="📋")


@st.cache_resource
def carregar_modelos():
    return (joblib.load(MODELOS / "modelo_categoria.pkl"),
            joblib.load(MODELOS / "modelo_responsavel.pkl"))


st.title("Triagem de chamados")
st.write("Descreva o problema para receber uma categoria e uma indicação de responsável.")
try:
    modelo_categoria, modelo_responsavel = carregar_modelos()
except FileNotFoundError:
    st.error("Execute python treinar_modelos.py antes de abrir a interface.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for mensagem in st.session_state.messages:
    with st.chat_message(mensagem["role"]):
        st.markdown(mensagem["content"])

if prompt := st.chat_input("Ex.: Notebook superaquecendo"):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    texto = limpar_texto(prompt)
    if not texto or modelo_categoria.named_steps["tfidfvectorizer"].transform([texto]).nnz == 0:
        resposta = "Não encontrei termos conhecidos. Descreva o chamado com mais detalhes para triagem manual."
    else:
        categoria = modelo_categoria.predict([texto])[0]
        responsavel = modelo_responsavel.predict([texto])[0]
        p_categoria = modelo_categoria.predict_proba([texto])[0].max()
        p_responsavel = modelo_responsavel.predict_proba([texto])[0].max()
        resposta = (f"**Categoria** {categoria}\n\n"
                   f"**Responsável sugerido** {responsavel}\n\n"
                   f"Pontuação do modelo para categoria {p_categoria:.1%}\n\n"
                   f"Pontuação do modelo para responsável {p_responsavel:.1%}\n\n"
                   "As pontuações são estimativas do modelo. Confirme o encaminhamento.")
    with st.chat_message("assistant"):
        st.markdown(resposta)
    st.session_state.messages.append({"role": "assistant", "content": resposta})
```

Execute no terminal

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

O navegador exibirá a aplicação. Caso não abra automaticamente, utilize o endereço local mostrado no terminal. Para encerrar, pressione Ctrl+C.

Teste as seguintes descrições

- Notebook superaquecendo
- Atualizar versão do Teams
- Meu monitor não liga
- Texto completamente desconhecido

Observe a categoria e o responsável sugerido. Se nenhum termo for reconhecido pelo vocabulário, a interface solicita uma descrição mais detalhada para triagem manual. As pontuações do modelo são estimativas e devem ser verificadas antes de encaminhar um chamado.

## 9 Conferir a entrega

- CSV original com as três colunas.
- comum.py, treinar_modelos.py e app.py.
- requirements.txt e instruções de execução.
- Dois modelos em modelos/ e resultados em resultados/.
- Análise das acurácias e dos erros observados nas matrizes.

Os arquivos PKL devem ser carregados apenas quando forem de origem confiável. Para apresentar a atividade, explique como o texto é limpo, como TF-IDF gera números e como cada modelo aprende sua resposta.

## 10 Problemas comuns

**Python não encontrado** — confira a instalação com python --version ou py --version.

**ModuleNotFoundError** — instale as dependências usando o Python de .venv e o comando pip indicado na seção 2.

**Modelo não encontrado** — execute treinar_modelos.py antes de abrir o Streamlit.

**CSV não encontrado** — mantenha dataset_chamados_com_responsavel.csv na mesma pasta de comum.py.

**Interface com modelo antigo** — após treinar novamente, encerre o Streamlit com Ctrl+C e abra-o outra vez.

