# 📡 Churn Prediction — Telecom

> Pipeline completo de análise, visualização e predição de churn de clientes para uma empresa de telecomunicações. Cobre desde a limpeza dos dados até um modelo de Gradient Boosting pronto para produção, com ROC-AUC de **0.90**.

---

## 📁 Estrutura do Repositório

```
.
├── df_customer_translated.csv     # Base de dados original (7.043 clientes)
├── analise_churn.ipynb            # Notebook de EDA e storytelling
├── churn_xgboost_notebook.ipynb   # Notebook de modelagem completa
├── churn_xgboost_model.pkl        # Modelo serializado (pronto para inferência)
├── dashboard_clientes.html        # Dashboard interativo de análise
└── README.md                      # Este arquivo
```

---

## 🗂️ Descrição dos Dados

O dataset contém **7.043 clientes** com **38 variáveis** cobrindo perfil demográfico, serviços contratados, informações financeiras e status de churn.

| Grupo | Variáveis |
|---|---|
| **Demográfico** | Gênero, Idade, Estado civil, Dependentes |
| **Contrato** | Tipo de contrato, Meses de contrato, Oferta |
| **Serviços** | Telefone, Internet (DSL / Cabo / Fibra), Streaming, Segurança |
| **Financeiro** | Custo mensal, Receita total, Reembolsos, Custos extras |
| **Target** | Status do Cliente → `Cancelou` / `Permaneceu` / `Ingressou` |

### Qualidade dos Dados — Problemas Encontrados e Tratados

| Coluna(s) | Problema | Solução |
|---|---|---|
| `Oferta` | 3.877 nulos (55%) | Preenchido como `"Sem Oferta"` |
| `Múltiplas Linhas`, `Custo Longa Distância` | 682 nulos — clientes sem telefone | `"Sem Serviço Telefônico"` / `0` |
| 9 colunas de internet | 1.526 nulos — clientes sem internet | `"Sem Internet"` / `0` |
| `Categoria de Churn`, `Motivo de Churn` | 5.174 nulos — não cancelaram | `"Não Cancelou"` |
| `Custo Mensal` | 2 valores negativos | Clipado em `0` |

> Após o tratamento: **0 valores nulos**.

---

## 📊 Principais Achados — EDA

### Taxa de Churn Geral

```
Permaneceu   4.720  (67,0%)
Cancelou     1.869  (26,5%)  ← foco da análise
Ingressou      454  ( 6,4%)
```

### Churn por Tipo de Contrato

| Contrato | Churn |
|---|---|
| Mês a Mês | **45,8%** 🔴 |
| Um Ano | 10,7% 🟡 |
| Dois Anos | **2,5%** 🟢 |

> Clientes mensais têm churn **18× maior** que contratos bianuais.

### Churn por Tipo de Internet

| Internet | Churn |
|---|---|
| Fibra Ótica | **40,7%** 🔴 |
| Cabo | 25,7% 🟡 |
| DSL | 18,6% 🟡 |
| Sem Internet | 7,4% 🟢 |

### Churn por Oferta Comercial

| Oferta | Churn |
|---|---|
| Oferta E | **52,9%** 🔴 |
| Sem Oferta | 27,1% |
| Oferta D | 26,7% |
| Oferta C | 22,9% |
| Oferta B | 12,3% |
| Oferta A | **6,7%** 🟢 |

### Top Motivos de Cancelamento

| Rank | Motivo | Qtd |
|---|---|---|
| 1 | Concorrente tinha dispositivos melhores | 313 |
| 2 | Concorrente fez oferta melhor | 311 |
| 3 | Atitude da pessoa de suporte | 220 |
| 4 | Não sei / Outro | 130 |
| 5 | Concorrente ofereceu mais dados | 117 |

### Receita em Risco

| Métrica | Valor |
|---|---|
| Receita total da base | R$ 21.371.131,69 |
| Receita perdida com churn | **R$ 3.684.459,82** |
| Custo médio — clientes que saíram | R$ 73,43 |
| Custo médio — clientes que ficaram | R$ 61,84 |

---

## 🤖 Modelagem — Gradient Boosting

### Algoritmo

`HistGradientBoostingClassifier` (scikit-learn) — gradient boosting baseado em histograma, mesma família do XGBoost. Compatível com substituição direta:

```python
# Para usar XGBoost nativo (requer: pip install xgboost)
from xgboost import XGBClassifier
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    reg_lambda=1.0,
    eval_metric='logloss',
    random_state=42
)
```

### Hiperparâmetros

| Parâmetro | Valor |
|---|---|
| `max_iter` | 300 (early stop em 181) |
| `learning_rate` | 0.05 |
| `max_depth` | 6 |
| `min_samples_leaf` | 20 |
| `l2_regularization` | 1.0 |
| `validation_fraction` | 0.1 |
| `n_iter_no_change` | 20 |

### Split

```
Total: 7.043 amostras  |  Estratificado por target
├── Treino: 5.634 (80%)  →  Churn: 26,5%
└── Teste:  1.409 (20%)  →  Churn: 26,5%
```

### Resultados no Conjunto de Teste

| Métrica | Valor |
|---|---|
| **ROC-AUC** | **0.9001** |
| Acurácia | 0.8439 |
| F1-Score (Churn) | 0.6978 |
| Precision (Churn) | 0.7175 |
| Recall (Churn) | 0.6791 |
| Average Precision | 0.7589 |

### Validação Cruzada — 5-Fold Estratificado

| Métrica | Treino μ | Teste μ | Teste σ |
|---|---|---|---|
| ROC-AUC | 0.9597 | **0.9057** | ±0.0062 |
| F1-Score | 0.8028 | 0.6969 | ±0.0131 |
| Precision | 0.8373 | 0.7328 | ±0.0095 |
| Recall | 0.7711 | 0.6650 | ±0.0256 |

> Baixa variância entre folds (σ < 0.02) indica modelo estável e sem overfitting severo.

### Matriz de Confusão

```
                  Previsto: NÃO   Previsto: SIM
Real: NÃO (1035)     935             100      → 9,7% falso positivo
Real: SIM  (374)     120             254      → 68,0% dos churns detectados
```

### Feature Importance — Permutation Importance (ROC-AUC drop)

| Rank | Feature | Importância |
|---|---|---|
| 1 | **Contrato** | 0.11698 |
| 2 | **Número de Indicações** | 0.07438 |
| 3 | Número de Dependentes | 0.02503 |
| 4 | Custo Mensal | 0.02035 |
| 5 | Idade | 0.01675 |
| 6 | Meses de Contrato | 0.00843 |
| 7 | Suporte Técnico Premium | 0.00489 |
| 8 | Segurança Online | 0.00473 |
| 9 | Método de Pagamento | 0.00413 |
| 10 | Música por Streaming | 0.00342 |

---

## ⚙️ Como Usar

### Requisitos

```bash
pip install pandas numpy scikit-learn matplotlib joblib
# Opcional — para XGBoost nativo:
pip install xgboost
```

### Reproduzir a Análise Completa

```bash
# 1. EDA e storytelling
jupyter notebook analise_churn.ipynb

# 2. Modelagem completa
jupyter notebook churn_xgboost_notebook.ipynb
```

### Inferência com o Modelo Treinado

```python
import joblib
import pandas as pd

# Carregar modelo
artifact = joblib.load('churn_xgboost_model.pkl')
model    = artifact['model']
encoders = artifact['encoders']
features = artifact['features']

# Ou usar a função de pipeline do notebook:
from churn_xgboost_notebook import predict_churn

df_novos_clientes = pd.read_csv('novos_clientes.csv')
resultado = predict_churn(df_novos_clientes)
print(resultado)
# Saída:
#    churn_proba  churn_prediction  risco
# 0       0.8231                 1   Alto
# 1       0.1042                 0  Baixo
# 2       0.4873                 0  Médio
```

### Estrutura do Artefato `.pkl`

```python
artifact = {
    'model':    <HistGradientBoostingClassifier>,
    'encoders': {coluna: <LabelEncoder>, ...},  # 14 encoders
    'features': [...],                           # 30 features em ordem
    'metadata': {
        'roc_auc':       0.9001,
        'f1':            0.6978,
        'avg_precision': 0.7589,
        'n_train':       5634,
        'n_test':        1409,
        'n_features':    30,
        'n_iterations':  181,
        'threshold':     0.5,
    }
}
```

---

## 🎯 Recomendações Estratégicas

| Prioridade | Achado | Ação |
|---|---|---|
| 🔴 Crítica | Oferta E com 52,9% de churn | Redesenhar pricing e benefícios |
| 🔴 Alta | Contratos mensais — 45,8% de churn | Incentivos para migração para planos anuais |
| 🔴 Alta | Fibra Ótica — 40,7% de churn | Onboarding estruturado + checagem nos primeiros 90 dias |
| 🟡 Média | 534 cancelamentos por "atitude" | Treinamento de suporte + NPS por atendimento |
| 🟡 Média | Clientes 61+ anos — 36,5% de churn | Programa de fidelidade sênior |
| 🟡 Média | Clientes novos (1,7 meses médios) | Jornada de ativação nos primeiros 60 dias |
| 🟢 Baixa | Cartão de crédito — menor churn (14,5%) | Incentivar migração de método de pagamento |

---

## 📄 Licença

Projeto desenvolvido para fins de análise interna. Dados fictícios para fins educacionais.
