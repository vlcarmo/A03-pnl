# A03 Processamento de Linguagem Natural

Projeto de classificação de chamados para abrir no VS Code. O sistema prevê a categoria e o profissional responsável com dois modelos Random Forest e vetores TF-IDF.

## Arquivos

- dataset_chamados_com_responsavel.csv: base fornecida com texto, categoria e responsável.
- comum.py: leitura, validação e limpeza compartilhada.
- treinar_modelos.py: divisão dos dados, treinamento e avaliação.
- app.py: interface de conversa em Streamlit.
- modelos/: modelos gerados pelo treinamento.
- resultados/: distribuição, previsões, relatórios por classe, matrizes de confusão e resumo.

## Preparar no Windows

Abra esta pasta no VS Code e use Terminal > Novo Terminal. Com Python 3.12 instalado, execute cada comando abaixo.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe treinar_modelos.py
    .\.venv\Scripts\python.exe -m streamlit run app.py

Se o comando py não estiver disponível, use python no primeiro comando e confira a versão com python --version. No VS Code, selecione o interpretador .venv em Ctrl+Shift+P > Python: Select Interpreter. O navegador abrirá a interface. Para encerrar, pressione Ctrl+C no terminal.

## Etapa 1 Conhecendo os dados

A base fornecida contém 3.000 linhas e 94 textos distintos. As categorias são Acesso, Hardware, Infraestrutura e Software. Acesso está associado a Ana Souza, Hardware a Bruno Lima e Infraestrutura a Carla Mendes. Software tem registros de Diego Santos e Eduardo Costa. Consulte resultados/distribuicao.csv após treinar para conferir as quantidades.

## Etapa 2 Preparação

Pandas lê o CSV e valida os três campos. O texto é a entrada. Categoria e responsável são as duas respostas esperadas.

## Etapa 3 Processamento de linguagem

A função limpar_texto converte letras para minúsculas, remove pontuação e normaliza espaços. O TF-IDF representa palavras e pares de palavras por pesos numéricos. Cada modelo ajusta seu vetorizador apenas nos dados de treino.

## Etapa 4 Treinamento

A divisão usa 80% dos textos distintos para treino e 20% para teste, com estratificação por combinação de categoria e responsável e semente 42. Todas as repetições de um texto ficam no mesmo conjunto para reduzir vazamento de dados. A proporção de linhas pode variar. Dois classificadores Random Forest são treinados e salvos em modelos/.

## Etapa 5 Avaliação

Abra resultados/resumo.json para consultar acurácias, tamanhos dos conjuntos e métricas por classe. As imagens matriz_categoria.png e matriz_responsavel.png mostram classes reais nas linhas e previstas nas colunas. A diagonal representa acertos. Compare os valores de recall nos relatórios CSV para identificar classes com mais dificuldades. Os arquivos previsoes_*.csv permitem examinar erros individuais.

A base tem muitas repetições e pouca variedade. Os resultados podem não representar chamados reais. Para melhorar a avaliação, reúna descrições novas e variados exemplos por profissional.

## Etapa 6 Teste da interface

Após iniciar o Streamlit, experimente "Notebook superaquecendo", "Atualizar versão do Teams" e "Meu monitor não liga". A interface exibe as duas previsões e suas pontuações. Revise as sugestões antes de encaminhar chamados reais. Para atualizar os modelos após alterar a base, execute o treinamento novamente e reinicie a interface.

## Entrega

Entregue os arquivos Python, o CSV, requirements.txt e este guia. Inclua os modelos e os resultados gerados se a atividade solicitar evidências. Use as métricas obtidas na execução para escrever sua análise dos erros. Carregue arquivos PKL apenas quando forem de origem confiável.

