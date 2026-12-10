import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_curve, auc, precision_recall_curve, 
                             f1_score, recall_score)

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)
# leu o csv e armazenou em um dataframe

print("shape", df.shape) 

print(df.head())
# mostra as 5 primeiras linhas do dataframe

print (df['Class'].value_counts(normalize=True))
# mostra o desbalanceamento das classes

df['Class'].value_counts().plot(kind='bar')
# visualiza a distribuição das classes em um gráfico de barras
plt.title('Distribuição das Classes')
# da nome ao grafico
plt.show()
# mostra o grafico


df['amount_log'] = np.log1p(df['Amount'])
#comprime os valores grandes da coluna Amount usando logaritmo natural

X = df.drop(['Class', 'Time', 'Amount'], axis=1)
#remove as colunas ditas, axis=1 informa que é para remover colunas, axis=0 seria para remover linhas

y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
#train_test_split divide o dataset em treino e teste, test_size=0.2 significa que 20% dos dados serão para teste, random_state=42 garante que a divisão seja reproduzível, stratify=y garante que a proporção das classes seja mantida em ambos os conjuntos


scaler = StandardScaler()
#vai transformar cada coluna para ter media 0 e desvio padrao 1, o que ajuda a melhorar a performance de alguns algoritmos de machine learning

X_train_scaled = scaler.fit_transform(X_train)
# calcula a média e o desvio padrão do conjunto de treino e transforma os dados de treino

X_test_scaled = scaler.transform(X_test)
# transforma os dados de teste usando a média e o desvio padrão calculados no conjunto de treino
print("Treino:", X_train_scaled.shape, "| Fraudes no treino:", y_train.sum())
# mostra o tamanho do conjunto de treino e a quantidade de fraudes presentes nele, confirma se o stratify funcionou corretamente

print("Teste:", X_test_scaled.shape, "| Fraudes no teste:", y_test.sum())

lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
# class_weight='balanced' ajusta os pesos das classes para lidar com o desbalanceamento, max_iter=1000 aumenta o número máximo de iterações para garantir a convergência do modelo, random_state=42 garante a reprodutibilidade dos resultados

lr.fit(X_train_scaled, y_train)
# fit treina o modelo ajustando os coefficients da regressão para separar fraude de normal com base nos dados de treino

y_pred_lr = lr.predict(X_test_scaled)
# faz previsões no conjunto de teste usando o modelo treinado

print("---regressão logistica---")

print(classification_report(y_test, y_pred_lr, target_names=['Normal', 'Fraude']))
# mostra métricas de avaliação do modelo, como precisão, recall e f1-score para cada classe

rf = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
# n_estimators=100 define o número de árvores na floresta, class_weight='balanced' ajusta os pesos das classes para lidar com o desbalanceamento, random_state=42 garante a reprodutibilidade dos resultados, n_jobs=-1 permite que o modelo utilize
# todos os núcleos disponíveis do processador para treinamento

rf.fit(X_train_scaled, y_train)
# fit é onde o modelo aprende, ele controi 100 arvores
# cada uma treinada numa amostra aleatoria dos dados de treino, e cada arvore faz uma votação para decidir a classe final

y_pred_rf = rf.predict(X_test_scaled)
# faz previsões no conjunto de teste usando o modelo treinado

print("---Random Forest---")

print(classification_report(y_test, y_pred_rf, target_names=['Normal', 'Fraude']))
# mostra métricas de avaliação do modelo, como precisão, recall e f1-score para cada classe

ratio = (y_train == 0).sum() / (y_train == 1).sum()
# calcula a razão(ratio) entre a quantidade de transaçoes normais e a quantidade de fraudes no conjunto de treino, isso é usado para ajustar o parâmetro scale_pos_weight do XGBoost, que ajuda a lidar com o desbalanceamento das classes

xgb = XGBClassifier(
    scale_pos_weight=ratio,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)
# scale_pos_weight=ratio ajusta o peso da classe positiva (fraude) com base na razão calculada, use_label_encoder=False evita o uso do codificador de rótulos interno do XGBoost, eval_metric='logloss' define a métrica de avaliação como log loss, random_state=42 garante a reprodutibilidade dos resultados

xgb.fit(X_train_scaled, y_train)
# fit treina o modelo ajustando os parâmetros internos do XGBoost para separar fraude de normal com base nos dados de treino

y_pred_xgb = xgb.predict(X_test_scaled)
# faz previsões no conjunto de teste usando o modelo treinado

print("---XGBoost---")

print(classification_report(y_test, y_pred_xgb, target_names=['Normal', 'Fraude']))
# mostra métricas de avaliação do modelo, como precisão, recall e f1-score para cada classe 

y_probs = xgb.predict_proba(X_test_scaled)[:, 1]
# predict_proba retorna as probabilidades de cada classe; [:, 1] pega a coluna 1 (probabilidade de fraude) para cada transação do teste

precision, recall, thresholds = precision_recall_curve(y_test, y_probs)
# calcula precisão, recall e limiares de decisão para vários pontos de corte, comparando as probabilidades com o gabarito (y_test)

plt.figure(figsize=(8, 6))
# cria uma figura de 8x6 polegadas para o gráfico

plt.plot(recall, precision, label='XGBoost')
# plota a curva com recall no eixo x e precisão no eixo y, com rótulo 'XGBoost' na legenda

plt.xlabel('Recall (Fraudes encontradas)')
# define o rótulo do eixo x

plt.ylabel('Precisão (Acertos na marcação)')
# define o rótulo do eixo y

plt.title('Curva Precisão-Recall')
# define o título do gráfico

plt.legend()
# exibe a legenda com o nome definido no plot

plt.grid(True)
# adiciona grade ao gráfico para facilitar a leitura

plt.show()
# exibe o gráfico na tela

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('xgb', XGBClassifier(scale_pos_weight=ratio, eval_metric='logloss', random_state=42))
])
# cria um pipeline com duas etapas: primeiro padroniza os dados (scaler), depois treina o XGBoost com peso para a fraude; o pipeline evita vazamento de dados e facilita o uso em produção

pipeline.fit(X_train, y_train)
# treina o pipeline nos dados brutos de treino; o scaler é ajustado internamente apenas no treino, sem vazamento

y_probs_pipe = pipeline.predict_proba(X_test)[:, 1]
# pega as probabilidades de fraude para o conjunto de teste usando o pipeline treinado

threshold = 0.3
# define o limiar de decisão como 0.3 (em vez do padrão 0.5)

y_pred_adjusted = (y_probs_pipe >= threshold).astype(int)
# vira 1 se a probabilidade for >= 0.3, senão 0; astype(int) converte True/False em 1/0

print(f"=== XGBoost com Limiar {threshold} ===")
# imprime um cabeçalho mostrando o limiar usado

print(classification_report(y_test, y_pred_adjusted, target_names=['Normal', 'Fraude']))
# avalia o modelo com o limiar ajustado, mostrando precisão, recall e f1-score por classe

y_pred_default = (y_probs_pipe >= 0.5).astype(int)
# mesma lógica, mas com o limiar padrão de 0.5

print("\n=== XGBoost com Limiar 0.5 (Padrão) ===")
# cabeçalho para o limiar padrão

print(classification_report(y_test, y_pred_default, target_names=['Normal', 'Fraude']))
# avalia o modelo com o limiar padrão para comparar com o ajustado

param_grid = {
    'xgb__max_depth': [3, 5],
    'xgb__n_estimators': [50, 100],
    'xgb__learning_rate': [0.1, 0.3]
}
# dicionário com os hiperparâmetros a testar: profundidade máxima das árvores (3 ou 5), número de árvores (50 ou 100) e taxa de aprendizado (0.1 ou 0.3); o prefixo xgb__ é o nome da etapa no pipeline

grid = GridSearchCV(
    pipeline,
    param_grid,
    scoring='recall',
    cv=3,
    n_jobs=-1,
    verbose=1
)
# cria a busca em grade: testa todas as combinações do param_grid no pipeline, usando validação cruzada com 3 folds, escolhendo a combinação com maior recall na classe positiva (fraude), usando todos os núcleos e mostrando o progresso

grid.fit(X_train, y_train)
# roda a busca (pode demorar alguns minutos)

print("Melhores parâmetros:", grid.best_params_)
# imprime os melhores hiperparâmetros encontrados

print("Melhor Recall (CV):", grid.best_score_)
# imprime o melhor recall médio na validação cruzada

best_model = grid.best_estimator_
# pega o pipeline já treinado com os melhores parâmetros

y_pred_best = best_model.predict(X_test)
# prevê no teste usando o melhor modelo

print("\n=== Melhor Modelo (GridSearch) ===")
# cabeçalho

print(classification_report(y_test, y_pred_best, target_names=['Normal', 'Fraude']))
# avalia o melhor modelo no teste, mostrando precisão, recall e f1-score por classe

importances = xgb.feature_importances_
# pega a importância de cada feature no modelo XGBoost treinado

indices = np.argsort(importances)[::-1]
# ordena os índices das features da mais importante para a menos importante ([::-1] inverte a ordem)

plt.figure(figsize=(10, 6))
# cria uma figura de 10x6 polegadas

plt.title("Importância das Variáveis (XGBoost)")
# define o título do gráfico

plt.bar(range(X.shape[1]), importances[indices])
# plota barras com as importâncias ordenadas (X.shape[1] é o número de features)

plt.xticks(range(X.shape[1]), X.columns[indices], rotation=90)
# coloca os nomes das features no eixo x, rotacionados 90° para não sobrepor

plt.tight_layout()
# ajusta o layout para não cortar os rótulos

plt.show()
# exibe o gráfico

explainer = shap.TreeExplainer(xgb)
# cria o explicador para modelos de árvore (XGBoost)

shap_values = explainer.shap_values(X_test_scaled[:100])
# calcula os valores SHAP para as primeiras 100 amostras do teste (usamos só 100 para não travar o computador)

shap.summary_plot(shap_values, X_test_scaled[:100], feature_names=X.columns)
# mostra um gráfico que resume o impacto de cada feature nas decisões: cada ponto é uma amostra, vermelho = valor alto da feature, azul = valor baixo; à direita empurra para fraude, à esquerda para normal

