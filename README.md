# Airbnb Rent Prediction

Projeto de Machine Learning para predição de preços de aluguel no Airbnb, comparando duas cidades:
- Rio de Janeiro (Brasil)
- Cape Town (África do Sul)

O notebook cobre o pipeline completo de Data Mining, desde aquisição dos dados até comparação de modelos e análise de importância de features.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-1f6feb)
![LightGBM](https://img.shields.io/badge/LightGBM-GBDT-9ACD32)
![CatBoost](https://img.shields.io/badge/CatBoost-Gradient%20Boosting-FFD700)

## Objetivo

Estimar o preço de anúncios do Airbnb usando atributos de hospedagem, host e disponibilidade.

## Escopo do Notebook

O notebook principal executa as etapas:
1. Importações e parâmetros
2. Funções utilitárias
3. Download e carga dos dados
4. Limpeza e transformações (datas, percentuais, preço)
5. EDA (estrutura, missing, distribuições, correlação e relações bivariadas)
6. Pré-processamento com Pipeline do scikit-learn
7. Treino e avaliação de modelos (baseline + boosting)
8. Comparação de resultados entre cidades
9. Feature importance
10. Análise extra de outliers por partição treino/teste

## Pipeline Visual

```mermaid
flowchart LR
	A[Inside Airbnb CSV GZ\nRio + Cape] --> B[Download e descompressao]
	B --> C[Leitura em DataFrame]
	C --> D[Limpeza inicial\nremove colunas e nulos de price]
	D --> E[Split treino/teste]
	E --> F[Conversoes\npercentual data e price]
	F --> G[EDA automatizada]
	F --> H[Preprocessamento\nmap booleanos imputacao one hot scaler]
	H --> I[Modelos\nRidge Poly RandomForest XGBoost CatBoost LightGBM]
	I --> J[Metricas\nR2 MAE RMSE MAPE]
	J --> K[Comparacao Rio x Cape]
	I --> L[Feature importance]
```

## Galeria Visual

Nesta seção, os resultados finais aparecem em um unico print da tabela comparativa.

### 1) Distribuição de Preços

![Distribuicao de precos - Rio](assets/distribuicao-preco-rio.png)
Legenda: Distribuicao da variavel alvo no Rio, com assimetria reduzida apos transformacao logaritmica.

![Distribuicao de precos - Cape Town](assets/distribuicao-preco-cape.png)
Legenda: Distribuicao da variavel alvo em Cape Town, com maior dispersao e presenca de valores extremos.

### 2) Missing Values

![Missing values - Rio](assets/missing-rio.png)
Legenda: Mapa de valores ausentes no dataset do Rio apos limpeza inicial.

![Missing values - Cape Town](assets/missing-cape.png)
Legenda: Mapa de valores ausentes no dataset de Cape Town apos limpeza inicial.

### 3) Correlacao

![Heatmap de correlacao - Rio](assets/correlacao-rio.png)
Legenda: Correlacoes entre variaveis numericas no Rio para apoio a selecao de atributos.

![Heatmap de correlacao - Cape Town](assets/correlacao-cape.png)
Legenda: Correlacoes entre variaveis numericas em Cape Town para apoio a selecao de atributos.

### 4) Comparacao de Modelos

![Comparacao de modelos](assets/comparacao-modelos.png)
Legenda: Print unico da tabela comparativa com metricas de todos os modelos por cidade.

### 5) Feature Importance

![Feature importance - Rio](assets/feature-importance-rio.png)
Legenda: Importancia relativa das features nos modelos de boosting para o Rio.

![Feature importance - Cape Town](assets/feature-importance-cape.png)
Legenda: Importancia relativa das features nos modelos de boosting para Cape Town.

## Resultados

Resumo numerico dos melhores modelos por cidade.

| Cidade | Melhor Modelo | R2 | MAE | RMSE | MAPE |
|---|---|---:|---:|---:|---:|
| Rio de Janeiro | CatBoost Regressor | 0.8099 | 0.20 | 0.39 | 3.28% |
| Cape Town | Random Forest Regressor | -0.6731 | 0.92 | 1.18 | 12.21% |

## Principais Insights

- Insight 1: No Rio de Janeiro, os modelos de boosting performaram muito melhor, com destaque para CatBoost (R2 = 0.8099), indicando boa capacidade preditiva no conjunto de teste.
- Insight 2: Em Cape Town, todos os modelos tiveram R2 negativo no teste, sugerindo dificuldade de generalização e possível desalinhamento entre distribuicoes de treino e teste.
- Insight 3: O gap de desempenho entre as cidades reforca a hipotese investigada no notebook sobre impacto de outliers e heterogeneidade na particao, principalmente no dataset de Cape Town.

## Dados

Fontes usadas no notebook:
- Rio de Janeiro: Inside Airbnb (listings.csv.gz)
- Cape Town: Inside Airbnb (listings.csv.gz)

Os arquivos são baixados automaticamente por URL durante a execução.

## Modelos Avaliados

- Polynomial Regression (Ridge + PolynomialFeatures)
- Random Forest Regressor
- XGBoost Regressor
- CatBoost Regressor
- LightGBM Regressor

Busca de hiperparâmetros com RandomizedSearchCV e validação cruzada K-Fold.

## Métricas

As métricas utilizadas para comparar os modelos são:
- R²
- MAE
- RMSE
- MAPE

## Estrutura do Repositório

- ml-cin-airbnb-rent-prediction.ipynb: notebook principal com todo o pipeline
- README.md: documentação do projeto

## Observações

- O alvo é transformado em log durante o processamento.
- A análise final inclui hipótese de diferença de distribuição de outliers entre treino e teste, especialmente para Cape Town.

## Autores

- Elisson Oliveira
- Fábio Papais
- Josias Netto
- Levi Serrano
