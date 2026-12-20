# Detecção de intrusões em redes com aprendizado de máquina: generalização para ataques desconhecidos

Trabalho Prático da 3ª Avaliação, Aprendizado de Máquina (UFPA/FACOMP), Prof. Dr. Jefferson Magalhães de Morais.

**Integrantes:** Antonio Esdras Vieira Da Silva · Maria Eduarda Borges Pinheiro · Thiago Leonardo da Silva Correa

Projeto de **classificação binária** (tráfego normal × ataque) com a base **NSL-KDD**, seguindo a metodologia
CRISP-DM. O teste oficial (`KDDTest+`) contém 17 tipos de ataque que não aparecem no treino. Por isso, além
da validação cruzada estratificada, o projeto usa uma **validação cruzada por tipo de ataque**, que simula
ataques desconhecidos usando só o treino. É com ela que escolhemos os hiperparâmetros, o modelo e o limiar
de decisão.

## Estrutura

```
.
├── trabalho_pratico_am.ipynb   # relatório + código (já executado, com todas as saídas)
├── trabalho_pratico_am.md      # mesmo conteúdo em Markdown, para ler direto no GitHub
├── trabalho_pratico_am_files/  # imagens usadas pelo .md
├── data/                       # KDDTrain+.txt e KDDTest+.txt (NSL-KDD)
├── figures/                    # figuras geradas pelo notebook (usadas também no vídeo)
├── requirements.txt
└── README.md
```

## Como executar

Requer Python ≥ 3.11 (testado com Python 3.13 no Linux).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook trabalho_pratico_am.ipynb
# ou, para executar tudo (≈ 9 min em 2 núcleos de CPU):
jupyter nbconvert --to notebook --execute --inplace trabalho_pratico_am.ipynb
```

**Dados:** os arquivos já estão em `data/`. Se a pasta estiver vazia, o notebook baixa os arquivos de
https://github.com/jmnwong/NSL-KDD-Dataset e confere os hashes SHA-256. Fonte oficial da base: Canadian Institute
for Cybersecurity, UNB (https://www.unb.ca/cic/datasets/nsl.html).

## Reprodutibilidade

- Semente fixa `SEED = 42` nas dobras de validação, na divisão dos tipos de ataque entre dobras e nos modelos.
- Todas as transformações aprendidas (one-hot, log, padronização) ficam dentro de `Pipeline`s.
- O conjunto de teste oficial é usado uma única vez, na avaliação final.
- As versões das bibliotecas são impressas na primeira célula de código.

## Principais resultados

| | CV estratificada | CV por tipo de ataque | Teste oficial |
|---|---|---|---|
| Recall (Gradient Boosting, limiar 0,5) | 0,998 | 0,669 | 0,667 |
| ROC-AUC (Gradient Boosting) | 1,000 | 0,982 | 0,958 |

Modelo final: Gradient Boosting com limiar ≈ 0,039 (escolhido para FPR ≤ 1% na CV por tipo de ataque).
No teste: **79,2% de detecção**, com 3,8% de falsos positivos. O baseline (Dummy) detecta 0%.
