# projeto-detecao-de-anomalias-em-transacoes-python

# Detecção de Fraude em Cartão de Crédito

## 1. O Problema e o Desbalanceamento

O objetivo é treinar um modelo para identificar transações fraudulentas. O grande desafio é que a fraude é rara: cerca de **0,17%** das transações são fraude, enquanto **99,83%** são normais.

**Por que a acurácia engana?** Um modelo que simplesmente responde "não é fraude" para tudo acertaria 99,83% das vezes. Por isso, a avaliação foca na classe de fraude, usando **Recall** (quantas fraudes reais foram encontradas), **Precisão** (quantas das marcadas como fraude eram fraude de verdade) e **F1-Score** (equilíbrio entre as duas).

## 2. Preparação dos Dados

*   **Valor da transação (`Amount`):** Apliquei `np.log1p` para comprimir a escala e reduzir o impacto de valores extremos.
*   **Divisão Treino/Teste:** Usei `train_test_split` com `stratify=y` para garantir que a proporção de fraudes (0,17%) fosse mantida nos dois conjuntos.
*   **Padronização:** Apliquei `StandardScaler` apenas nos dados de treino (`fit_transform`) e usei os mesmos parâmetros no teste (`transform`), evitando vazamento de dados.

## 3. Comparação entre os Modelos (Classe Fraude = 1)

| Modelo | Recall | Precisão | F1-Score |
| :--- | :--- | :--- | :--- |
| Regressão Logística (Baseline) | 0.92 | 0.06 | 0.11 |
| Random Forest | 0.82 | 0.92 | 0.86 |
| **XGBoost** | 0.88 | 0.84 | 0.86 |

*Observação: A Regressão Logística teve recall alto, mas muitos falsos alarmes (precisão baixa). Os modelos baseados em árvores (Random Forest e XGBoost) conseguiram um equilíbrio muito melhor, com F1-Score drasticamente superior.*

## 4. Limiar de Decisão e SHAP

*   **Limiar de Decisão:** O padrão é 0.5. Testei um limiar mais baixo (**0.3**) para priorizar o Recall (pegar mais fraudes), aceitando o trade-off de aumentar os falsos positivos.
*   **SHAP (Explicabilidade):** O gráfico de resumo do SHAP mostrou que as variáveis **V14, V12, V10 e V4** foram as que mais empurraram as decisões do modelo para "fraude" ou "normal". Isso confirma que o modelo está focando em padrões relevantes, mesmo sendo features anonimizadas por PCA.

## 5. O que mudei em relação à Expert

*   *(Exemplo)*: A Expert usou um limiar de 0.3. Eu testei também o limiar padrão (0.5) para comparar o trade-off.
*   *(Exemplo)*: Em vez de apenas o GridSearch padrão, eu foquei a busca (`scoring='recall'`) para alinhar com o objetivo do problema.
