# Detecção de intrusões em redes de computadores com aprendizado de máquina: generalização para ataques desconhecidos

## 1. Identificação

**Trabalho Prático – 3ª Avaliação · Aprendizado de Máquina**<br>
Universidade Federal do Pará – Faculdade de Computação · Prof. Dr. Jefferson Magalhães de Morais

**Integrantes**
- Antonio Esdras Vieira Da Silva
- Maria Eduarda Borges Pinheiro
- Thiago Leonardo da Silva Correa

**Trilha:** classificação binária (tráfego normal × ataque) · **Metodologia:** CRISP-DM

### Resumo

Este trabalho investiga se um classificador treinado com conexões de rede rotuladas consegue detectar
intrusões **inclusive de tipos de ataque que não apareceram no treino**, situação inevitável em uma rede
real. Usamos a base NSL-KDD, cujo conjunto de teste oficial contém 17 tipos de ataque ausentes do treino.
Comparamos um baseline (`DummyClassifier`) com Regressão Logística, Árvore de Decisão, Random Forest e
Gradient Boosting em dois protocolos de validação cruzada: o estratificado tradicional e um protocolo
**por tipo de ataque**, que propomos para simular ataques desconhecidos usando apenas os dados de treino.

O protocolo tradicional indicou 99,8% de detecção. O protocolo por tipo de ataque indicou 66,9%, e o teste
oficial confirmou **66,7%**, mostrando que a validação aleatória superestima muito o desempenho real. O
modelo escolhido (Gradient Boosting), com o limiar de decisão ajustado para no máximo 1% de alarmes falsos
na validação, detectou **79,2%** dos ataques do teste, com **3,8%** de falsos positivos; o baseline
detecta 0%. A análise de erros mostra que as falhas se concentram em ataques de acesso remoto (R2L), que
os atributos disponíveis, sem conteúdo dos pacotes, não conseguem distinguir do tráfego normal.

### Como ler este relatório

O relatório segue as fases do CRISP-DM. Cada análise termina com um quadro **Decisão**, que diz o que foi
decidido a partir dela e por quê. A Seção 8.4 reúne todas as decisões em uma única tabela.

| Fase CRISP-DM | Seção |
|---|---|
| Compreensão do negócio | 2 |
| Compreensão dos dados | 3 e 4 |
| Preparação dos dados | 5 |
| Modelagem | 6 e 7 |
| Avaliação | 7 e 8 |
| Implantação (discussão) | 8.5 |

## 2. Introdução e compreensão do problema

**Contexto.** Um **sistema de detecção de intrusão (IDS)** monitora o tráfego de uma rede e gera alertas
quando identifica atividade maliciosa. IDS baseados em assinaturas só reconhecem ataques já catalogados;
uma alternativa é **aprender com dados** a diferença entre conexões normais e maliciosas, a partir de
atributos como protocolo, serviço, volume de bytes, taxa de erros e padrões de conexões recentes ao
mesmo host.

**Questão.** *Um classificador treinado com conexões rotuladas consegue distinguir tráfego normal de ataques
e, principalmente, **continua funcionando quando surgem tipos de ataque que não estavam no treino**?*

A segunda parte é o ponto central do projeto: na prática, um IDS sempre vai encontrar ataques novos, e um
modelo que só reconhece o que já viu tem pouco valor em relação a um IDS de assinaturas.

**Objetivos específicos.**
1. Medir o desempenho de diferentes famílias de modelos na detecção de ataques **conhecidos** e **novos**.
2. Verificar se é possível **estimar, usando só o treino**, o desempenho em ataques novos.
3. Escolher um ponto de operação (limiar) compatível com o custo real dos erros em um IDS.
4. Entender **quais ataques** o modelo não detecta e por quê.

**Hipótese de trabalho.** Como o teste oficial contém ataques ausentes do treino, esperamos que uma
validação cruzada com dobras aleatórias seja otimista, e que uma validação que esconda tipos de ataque
inteiros do treino estime melhor o desempenho no teste.

**Tipo de tarefa.** Classificação supervisionada binária. Classe positiva = **ataque (1)**; negativa = **normal (0)**.

**Custo dos erros.**
- **Falso negativo (FN):** ataque não detectado → a intrusão passa despercebida. É o erro mais grave.
- **Falso positivo (FP):** conexão normal sinalizada → gera alarme falso. Em grande volume, os analistas
  passam a ignorar os alertas (*alert fatigue*), então a taxa de FP também precisa ser controlada.

> **Decisão:** as métricas principais são o **recall da classe ataque** (taxa de detecção) e a **taxa de
> falsos positivos (FPR)** sobre o tráfego normal. A acurácia não é usada para decidir nada, porque ela
> mistura os dois tipos de erro e depende da proporção de ataques, que muda entre treino e teste.


```python
# Configuração geral e reprodutibilidade
import sys, platform, warnings, hashlib, time
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.exceptions import UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)  # precisão do Dummy é indefinida (nunca prevê ataque)

SEED = 42
np.random.seed(SEED)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
DATA = Path("data")
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.precision", 3)

print("Python      ", sys.version.split()[0], "|", platform.system())
for m in (np, pd, matplotlib, sns, sklearn):
    print(f"{m.__name__:<12}", m.__version__)
```

    Python       3.13.18 | Linux
    numpy        2.5.3
    pandas       3.0.5
    matplotlib   3.11.2
    seaborn      0.13.2
    sklearn      1.9.1


## 3. Descrição dos dados

**Fonte.** **NSL-KDD** (Tavallaee et al., 2009), do *Canadian Institute for Cybersecurity* (University of New
Brunswick). É uma versão revisada da KDD Cup 1999, derivada do tráfego simulado pelo MIT Lincoln Laboratory
no programa DARPA 1998. A NSL-KDD remove os registros duplicados da KDD'99 e tem tamanho que permite usar a
base inteira. Usamos os arquivos oficiais `KDDTrain+.txt` e `KDDTest+.txt`, obtidos de um espelho público no
GitHub (as contagens de registros e os *hashes* são verificados abaixo).

**Registros.** Cada linha é uma **conexão** (sequência de pacotes TCP/UDP/ICMP entre dois hosts) descrita
por **41 atributos**:

| Grupo | Exemplos | Significado |
|---|---|---|
| Básicos da conexão | `duration`, `protocol_type`, `service`, `flag`, `src_bytes`, `dst_bytes` | duração, protocolo, serviço de destino, estado da conexão, bytes em cada sentido |
| De conteúdo | `hot`, `num_failed_logins`, `logged_in`, `root_shell` | indícios no conteúdo (logins falhos, acesso root etc.) |
| De tráfego (janela de 2 s) | `count`, `srv_count`, `serror_rate`, `same_srv_rate` | conexões recentes ao mesmo host/serviço e taxas de erro |
| De tráfego (últimas 100 conexões ao host) | `dst_host_count`, `dst_host_serror_rate`, ... | o mesmo, numa janela maior |

**Variável-alvo.** O rótulo original é o nome do ataque (`neptune`, `smurf`, `satan`, ...) ou `normal`.
Criamos o alvo binário `ataque = (label != "normal")`. Os ataques também são agrupados nas 4 categorias
clássicas (DoS, Probe, R2L, U2R) para a análise de erros.

**Divisão oficial.** O conjunto de teste foi construído com **17 tipos de ataque que não existem no
treino**, de propósito, para avaliar a generalização. Usamos essa divisão oficial: `KDDTest+` é o nosso
conjunto de teste, usado uma única vez.


```python
COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
        "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
        "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
        "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
        "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
        "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
        "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
        "label","difficulty"]

MIRROR = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/"
SHA256 = {"KDDTrain+.txt": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
          "KDDTest+.txt":  "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84"}

def carregar(nome):
    caminho = DATA / nome
    if not caminho.exists():                       # baixa só se a pasta data/ não tiver o arquivo
        import urllib.request
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MIRROR + nome.replace("+", "%2B"), caminho)
    h = hashlib.sha256(caminho.read_bytes()).hexdigest()
    assert h == SHA256[nome], f"hash inesperado para {nome}"
    return pd.read_csv(caminho, names=COLS)

train_raw = carregar("KDDTrain+.txt")
test_raw  = carregar("KDDTest+.txt")
print("Treino:", train_raw.shape, "| Teste:", test_raw.shape, "| hashes conferidos")
train_raw.head()
```

    Treino: (125973, 43) | Teste: (22544, 43) | hashes conferidos





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>duration</th>
      <th>protocol_type</th>
      <th>service</th>
      <th>flag</th>
      <th>src_bytes</th>
      <th>dst_bytes</th>
      <th>land</th>
      <th>wrong_fragment</th>
      <th>urgent</th>
      <th>hot</th>
      <th>...</th>
      <th>dst_host_same_srv_rate</th>
      <th>dst_host_diff_srv_rate</th>
      <th>dst_host_same_src_port_rate</th>
      <th>dst_host_srv_diff_host_rate</th>
      <th>dst_host_serror_rate</th>
      <th>dst_host_srv_serror_rate</th>
      <th>dst_host_rerror_rate</th>
      <th>dst_host_srv_rerror_rate</th>
      <th>label</th>
      <th>difficulty</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>tcp</td>
      <td>ftp_data</td>
      <td>SF</td>
      <td>491</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0.17</td>
      <td>0.03</td>
      <td>0.17</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.05</td>
      <td>0.00</td>
      <td>normal</td>
      <td>20</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>udp</td>
      <td>other</td>
      <td>SF</td>
      <td>146</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0.00</td>
      <td>0.60</td>
      <td>0.88</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>normal</td>
      <td>15</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>tcp</td>
      <td>private</td>
      <td>S0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>0.10</td>
      <td>0.05</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>neptune</td>
      <td>19</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>tcp</td>
      <td>http</td>
      <td>SF</td>
      <td>232</td>
      <td>8153</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>1.00</td>
      <td>0.00</td>
      <td>0.03</td>
      <td>0.04</td>
      <td>0.03</td>
      <td>0.01</td>
      <td>0.00</td>
      <td>0.01</td>
      <td>normal</td>
      <td>21</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0</td>
      <td>tcp</td>
      <td>http</td>
      <td>SF</td>
      <td>199</td>
      <td>420</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>...</td>
      <td>1.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>normal</td>
      <td>21</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 43 columns</p>
</div>




```python
# Mapeamento dos tipos de ataque para as 4 categorias clássicas.
# Os tipos que só aparecem no teste seguem a convenção mais usada na literatura;
# alguns deles (ex.: httptunnel) aparecem em categorias diferentes conforme o autor.
CATEGORIA = {
    "normal": "normal",
    # DoS – negação de serviço
    **{a: "DoS" for a in ["back","land","neptune","pod","smurf","teardrop",
                          "apache2","mailbomb","processtable","udpstorm"]},
    # Probe – varredura/reconhecimento
    **{a: "Probe" for a in ["ipsweep","nmap","portsweep","satan","mscan","saint"]},
    # R2L – acesso remoto não autorizado
    **{a: "R2L" for a in ["ftp_write","guess_passwd","imap","multihop","phf","spy","warezclient",
                          "warezmaster","named","sendmail","snmpgetattack","snmpguess","worm",
                          "xlock","xsnoop"]},
    # U2R – escalada de privilégio
    **{a: "U2R" for a in ["buffer_overflow","loadmodule","perl","rootkit",
                          "httptunnel","ps","sqlattack","xterm"]},
}
for df in (train_raw, test_raw):
    df["categoria"] = df["label"].map(CATEGORIA)
    df["ataque"] = (df["label"] != "normal").astype(int)
assert train_raw["categoria"].notna().all() and test_raw["categoria"].notna().all()

novos = sorted(set(test_raw.label) - set(train_raw.label))
test_raw["tipo_novo"] = test_raw["label"].isin(novos)
print(f"{len(novos)} tipos de ataque existem só no teste:", novos)
print("Registros de teste com ataque de tipo novo:", int(test_raw.tipo_novo.sum()),
      f"({test_raw.tipo_novo.mean():.1%} do teste)")
```

    17 tipos de ataque existem só no teste: ['apache2', 'httptunnel', 'mailbomb', 'mscan', 'named', 'processtable', 'ps', 'saint', 'sendmail', 'snmpgetattack', 'snmpguess', 'sqlattack', 'udpstorm', 'worm', 'xlock', 'xsnoop', 'xterm']
    Registros de teste com ataque de tipo novo: 3750 (16.6% do teste)


> **Decisão:** o alvo do modelo é **binário** (ataque × normal), porque a pergunta operacional de um IDS é
> "devo alertar?". As 4 categorias e os 39 tipos de ataque não são usados no treino como alvo, mas são
> usados (i) para construir o protocolo de validação por tipo de ataque (Seção 6) e (ii) para a análise de
> erros (Seção 8). A coluna `tipo_novo` marca os registros de teste cujo tipo de ataque não existe no treino.

**Limitações da base.**
- O tráfego é **simulado** (rede militar do DARPA em 1998) e os ataques são de **mais de 25 anos atrás**.
  Não representa tráfego atual nem de dispositivos IoT, criptografia em massa ou ataques modernos.
- A KDD'99, da qual a NSL-KDD deriva, recebeu críticas metodológicas conhecidas (McHugh, 2000), como
  artefatos da simulação que tornam algumas classes artificialmente fáceis.
- Mesmo assim, a NSL-KDD continua sendo uma referência para **comparar métodos** e, por causa dos ataques
  novos no teste, é útil para estudar **generalização**, que é o foco deste trabalho.

**Aspectos éticos e de privacidade.** Os dados são simulados e não têm conteúdo de pacotes nem informações
de pessoas reais (não há IPs nem *payload*, só atributos agregados por conexão), então não há risco de
privacidade. Do ponto de vista de uso: um IDS com taxa alta de FP pode bloquear usuários legítimos, e um
modelo treinado com dados antigos pode dar uma falsa sensação de segurança. Os resultados aqui não devem ser
tomados como desempenho esperado em uma rede real.

**Coluna `difficulty`.** O último campo indica quantos dos 21 classificadores usados pelos autores da base
acertaram aquele registro. É um **metadado da construção da base**, e não uma medida do tráfego. Usá-lo como
atributo seria **vazamento de informação**, então ele é descartado (Seção 5).

## 4. Análise exploratória (EDA)

> As decisões de preparação (Seção 5) usam apenas o conjunto de **treino**. O teste aparece na EDA só para
> **descrever** a mudança de distribuição entre os dois arquivos, que já está documentada pelos autores da
> base, e não para escolher transformações ou modelos.


```python
print("Valores ausentes – treino:", int(train_raw.isna().sum().sum()), "| teste:", int(test_raw.isna().sum().sum()))
print("Linhas duplicadas no treino (sem 'difficulty'):", int(train_raw.drop(columns="difficulty").duplicated().sum()))
const = [c for c in COLS[:-2] if train_raw[c].nunique() == 1]
print("Atributos constantes no treino:", const)

dist = pd.concat({
    "treino": train_raw["categoria"].value_counts(),
    "teste": test_raw["categoria"].value_counts()}, axis=1).fillna(0).astype(int)
dist_pct = (dist / dist.sum() * 100).round(1)
display(pd.concat({"n": dist, "%": dist_pct}, axis=1))

fig, ax = plt.subplots(figsize=(8, 3.6))
dist_pct.loc[["normal", "DoS", "Probe", "R2L", "U2R"]].plot.bar(ax=ax, color=["#4C72B0", "#DD8452"], rot=0)
ax.set_ylabel("% dos registros"); ax.set_title("Distribuição por categoria: treino × teste oficial")
for c in ax.containers: ax.bar_label(c, fmt="%.1f", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "01_categorias.png", dpi=150); plt.show()
```

    Valores ausentes – treino: 0 | teste: 0


    Linhas duplicadas no treino (sem 'difficulty'): 0


    Atributos constantes no treino: ['num_outbound_cmds']



<div>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="2" halign="left">n</th>
      <th colspan="2" halign="left">%</th>
    </tr>
    <tr>
      <th></th>
      <th>treino</th>
      <th>teste</th>
      <th>treino</th>
      <th>teste</th>
    </tr>
    <tr>
      <th>categoria</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>normal</th>
      <td>67343</td>
      <td>9711</td>
      <td>53.5</td>
      <td>43.1</td>
    </tr>
    <tr>
      <th>DoS</th>
      <td>45927</td>
      <td>7458</td>
      <td>36.5</td>
      <td>33.1</td>
    </tr>
    <tr>
      <th>Probe</th>
      <td>11656</td>
      <td>2421</td>
      <td>9.3</td>
      <td>10.7</td>
    </tr>
    <tr>
      <th>R2L</th>
      <td>995</td>
      <td>2754</td>
      <td>0.8</td>
      <td>12.2</td>
    </tr>
    <tr>
      <th>U2R</th>
      <td>52</td>
      <td>200</td>
      <td>0.0</td>
      <td>0.9</td>
    </tr>
  </tbody>
</table>
</div>



    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_9_4.png)
    


**Leitura.** O treino é aproximadamente **balanceado na classe binária** (53,5% normal, 46,5% ataque), mas
muito desbalanceado **entre categorias**: R2L é 0,8% e U2R é 0,04% do treino, enquanto no teste esses
valores sobem para 12,2% e 0,9%. Além disso, a proporção de normais cai de 53,5% para 43,1%. Treino e teste,
portanto, **não seguem a mesma distribuição**, e o desempenho no teste deve ser diferente do medido no treino.

> **Decisão:** **não aplicar técnicas de balanceamento** (pesos de classe, SMOTE, subamostragem). A classe
> binária já está equilibrada no treino, e o desequilíbrio que importa (entre categorias e entre treino e
> teste) não se resolve reamostrando o treino: replicar os 52 exemplos de U2R não cria os tipos de U2R que
> só existem no teste. O problema real é de **generalização**, tratado pelo protocolo de validação da Seção 6.


```python
top = train_raw.loc[train_raw.ataque == 1, "label"].value_counts()
print("Tipos de ataque no treino:", len(top), "| neptune sozinho =", f"{top.iloc[0] / top.sum():.0%}", "dos ataques")

fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for ax, col in zip(axes, ["protocol_type", "flag"]):
    ct = pd.crosstab(train_raw[col], train_raw["categoria"], normalize="index") * 100
    ct = ct.loc[train_raw[col].value_counts().index[:8], ["normal", "DoS", "Probe", "R2L", "U2R"]]
    ct.plot.barh(stacked=True, ax=ax, width=.8, colormap="tab10", legend=(col == "flag"))
    ax.set_xlabel("% dentro de cada valor"); ax.set_title(f"Categoria por {col} (treino)"); ax.invert_yaxis()
axes[1].legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "02_categoricas.png", dpi=150, bbox_inches="tight"); plt.show()
print("Valores distintos de 'service' no treino:", train_raw.service.nunique())
```

    Tipos de ataque no treino: 22 | neptune sozinho = 70% dos ataques



    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_11_1.png)
    


    Valores distintos de 'service' no treino: 70


**Leitura.** Três padrões chamam atenção no treino:
- O `neptune` (um *SYN flood*) sozinho representa **70% de todos os ataques**. Um modelo pode atingir alto
  desempenho apenas aprendendo a reconhecer esse ataque.
- O `flag` é muito informativo: das 34.851 conexões com `flag = S0` (SYN enviado, sem resposta), 99,0% são
  ataques, quase todas `neptune`; conexões `REJ` (rejeitadas) são 76% ataques.
- Conexões `icmp` são 84% ataques (sobretudo `smurf` e varreduras com *ping*).

> **Decisão:** codificar `protocol_type`, `service` (70 valores) e `flag` com **one-hot encoding**.
> Alternativas descartadas: *label/ordinal encoding* criaria uma ordem artificial entre serviços (`http` < `ftp`?),
> o que prejudica a regressão logística; *target encoding* usaria o alvo para criar o atributo e exigiria
> cuidado extra contra vazamento. Usamos `handle_unknown="ignore"` para que um serviço nunca visto no treino
> vire um vetor de zeros, em vez de quebrar o modelo.
>
> **Consequência para a validação:** como o `neptune` domina, uma validação aleatória sempre terá muitos
> `neptune` no treino e na validação, o que deixa o problema fácil demais. Isso reforça a necessidade de um
> protocolo que esconda tipos de ataque inteiros (Seção 6).


```python
# Atributos numéricos: escalas muito diferentes e caudas extremamente longas
num_cols = [c for c in COLS[:-2] if c not in ("protocol_type", "service", "flag")]
desc = train_raw[num_cols].describe().T[["mean", "50%", "max"]]
desc["assimetria"] = train_raw[num_cols].skew()
desc["% zeros"] = (train_raw[num_cols] == 0).mean() * 100
display(desc.sort_values("assimetria", ascending=False).head(12))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, col in zip(axes, ["src_bytes", "dst_bytes", "duration"]):
    for cls, cor, nome in [(0, "#4C72B0", "normal"), (1, "#C44E52", "ataque")]:
        v = np.log1p(train_raw.loc[train_raw.ataque == cls, col])
        ax.hist(v, bins=50, alpha=.55, color=cor, label=nome, density=True)
    ax.set_title(f"log(1 + {col})"); ax.set_yscale("log")
axes[0].legend(); fig.suptitle("Distribuições após log(1+x) (treino; eixo y em escala log)", y=1.02)
plt.tight_layout(); plt.savefig(FIG / "03_bytes.png", dpi=150, bbox_inches="tight"); plt.show()
```


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>50%</th>
      <th>max</th>
      <th>assimetria</th>
      <th>% zeros</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>is_host_login</th>
      <td>7.938e-06</td>
      <td>0.0</td>
      <td>1.000e+00</td>
      <td>354.927</td>
      <td>99.999</td>
    </tr>
    <tr>
      <th>dst_bytes</th>
      <td>1.978e+04</td>
      <td>0.0</td>
      <td>1.310e+09</td>
      <td>290.053</td>
      <td>53.954</td>
    </tr>
    <tr>
      <th>num_compromised</th>
      <td>2.793e-01</td>
      <td>0.0</td>
      <td>7.479e+03</td>
      <td>250.108</td>
      <td>98.979</td>
    </tr>
    <tr>
      <th>num_root</th>
      <td>3.022e-01</td>
      <td>0.0</td>
      <td>7.468e+03</td>
      <td>236.914</td>
      <td>99.485</td>
    </tr>
    <tr>
      <th>src_bytes</th>
      <td>4.557e+04</td>
      <td>44.0</td>
      <td>1.380e+09</td>
      <td>190.669</td>
      <td>39.208</td>
    </tr>
    <tr>
      <th>urgent</th>
      <td>1.111e-04</td>
      <td>0.0</td>
      <td>3.000e+00</td>
      <td>149.915</td>
      <td>99.993</td>
    </tr>
    <tr>
      <th>land</th>
      <td>1.985e-04</td>
      <td>0.0</td>
      <td>1.000e+00</td>
      <td>70.965</td>
      <td>99.980</td>
    </tr>
    <tr>
      <th>num_shells</th>
      <td>4.128e-04</td>
      <td>0.0</td>
      <td>2.000e+00</td>
      <td>59.592</td>
      <td>99.963</td>
    </tr>
    <tr>
      <th>num_file_creations</th>
      <td>1.267e-02</td>
      <td>0.0</td>
      <td>4.300e+01</td>
      <td>55.665</td>
      <td>99.772</td>
    </tr>
    <tr>
      <th>num_failed_logins</th>
      <td>1.222e-03</td>
      <td>0.0</td>
      <td>5.000e+00</td>
      <td>53.764</td>
      <td>99.903</td>
    </tr>
    <tr>
      <th>num_access_files</th>
      <td>4.096e-03</td>
      <td>0.0</td>
      <td>9.000e+00</td>
      <td>45.555</td>
      <td>99.705</td>
    </tr>
    <tr>
      <th>su_attempted</th>
      <td>1.103e-03</td>
      <td>0.0</td>
      <td>2.000e+00</td>
      <td>42.436</td>
      <td>99.936</td>
    </tr>
  </tbody>
</table>
</div>



    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_13_1.png)
    


**Leitura.** Os atributos numéricos têm escalas muito diferentes (taxas entre 0 e 1, contagens até 511,
bytes até 1,4 × 10⁹) e caudas extremamente longas: vários têm assimetria acima de 50 e mais de 99% de zeros.
Nos histogramas em escala logarítmica, ataques e tráfego normal ocupam faixas diferentes de `src_bytes` e
`dst_bytes`.

> **Decisão:** aplicar **`log1p` (log(1 + x))** aos atributos de contagem e volume com cauda longa. A regra é
> objetiva e calculada só no treino: assimetria > 5 e valor máximo > 1 (para não transformar as taxas, que já
> estão entre 0 e 1). Resultado: 13 atributos transformados, listados na Seção 5.
> Alternativas consideradas: (i) só padronizar, o que não resolve as caudas, porque um valor de 10⁹ continua
> dominando; (ii) remover outliers, descartado porque volumes extremos são justamente a assinatura de ataques
> como `back` e transbordamentos de buffer; (iii) `QuantileTransformer`, que também funcionaria, mas é menos
> interpretável. O efeito do `log1p` é testado no experimento da Seção 7.2.


```python
# Separação univariada de cada atributo numérico (AUC sozinho; 0,5 = não separa)
from sklearn.metrics import roc_auc_score
auc_uni = train_raw[num_cols].apply(lambda c: roc_auc_score(train_raw.ataque, c))
sep = (auc_uni - 0.5).abs().sort_values(ascending=False) + 0.5
pd.DataFrame({"AUC (|separação|)": sep, "direção": np.where(auc_uni[sep.index] > .5, "↑ ataque", "↓ ataque")}).head(10)
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>AUC (|separação|)</th>
      <th>direção</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>dst_bytes</th>
      <td>0.900</td>
      <td>↓ ataque</td>
    </tr>
    <tr>
      <th>src_bytes</th>
      <td>0.899</td>
      <td>↓ ataque</td>
    </tr>
    <tr>
      <th>dst_host_srv_count</th>
      <td>0.892</td>
      <td>↓ ataque</td>
    </tr>
    <tr>
      <th>same_srv_rate</th>
      <td>0.874</td>
      <td>↓ ataque</td>
    </tr>
    <tr>
      <th>dst_host_same_srv_rate</th>
      <td>0.865</td>
      <td>↓ ataque</td>
    </tr>
    <tr>
      <th>diff_srv_rate</th>
      <td>0.845</td>
      <td>↑ ataque</td>
    </tr>
    <tr>
      <th>logged_in</th>
      <td>0.838</td>
      <td>↓ ataque</td>
    </tr>
    <tr>
      <th>dst_host_diff_srv_rate</th>
      <td>0.827</td>
      <td>↑ ataque</td>
    </tr>
    <tr>
      <th>count</th>
      <td>0.821</td>
      <td>↑ ataque</td>
    </tr>
    <tr>
      <th>dst_host_serror_rate</th>
      <td>0.811</td>
      <td>↑ ataque</td>
    </tr>
  </tbody>
</table>
</div>



**Leitura.** Medimos a AUC de cada atributo sozinho (0,5 = não separa; 1,0 = separa perfeitamente). Os mais
discriminativos são o **volume de dados** (`dst_bytes`, `src_bytes`, AUC ≈ 0,90) e os **padrões de repetição
de serviço** (`dst_host_srv_count`, `same_srv_rate`). A direção "↓ ataque" indica que ataques tendem a ter
valores menores: muitos ataques DoS e varreduras trocam pouco ou nenhum dado (por exemplo, conexões SYN sem
resposta), enquanto conexões normais transferem conteúdo. Nenhum atributo isolado passa de 0,90, ou seja, o
problema exige combinar atributos.

> **Decisão:** **não fazer seleção de atributos.** Os atributos com pouca separação global (como
> `num_failed_logins`, `hot`, `root_shell`) quase sempre são zero, mas são exatamente os que poderiam
> indicar ataques raros de acesso remoto e escalada de privilégio (R2L e U2R). Uma seleção baseada em
> separação global os descartaria. Os modelos de árvore e a regularização da regressão logística já lidam
> com atributos pouco úteis.


```python
corr = train_raw[[c for c in num_cols if c not in const]].corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, cbar_kws={"shrink": .7},
            xticklabels=True, yticklabels=True, ax=ax)
ax.tick_params(labelsize=7); ax.set_title("Correlação entre atributos numéricos (treino)")
plt.tight_layout(); plt.savefig(FIG / "04_correlacao.png", dpi=150); plt.show()
pares = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().rename("r")
         .reset_index().query("abs(r) > 0.95").sort_values("r", ascending=False))
print("Pares com |r| > 0,95:", len(pares)); pares.head(8)
```


    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_17_0.png)
    


    Pares com |r| > 0,95: 10





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>level_0</th>
      <th>level_1</th>
      <th>r</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>345</th>
      <td>num_compromised</td>
      <td>num_root</td>
      <td>0.999</td>
    </tr>
    <tr>
      <th>761</th>
      <td>serror_rate</td>
      <td>srv_serror_rate</td>
      <td>0.993</td>
    </tr>
    <tr>
      <th>837</th>
      <td>rerror_rate</td>
      <td>srv_rerror_rate</td>
      <td>0.989</td>
    </tr>
    <tr>
      <th>811</th>
      <td>srv_serror_rate</td>
      <td>dst_host_srv_serror_rate</td>
      <td>0.986</td>
    </tr>
    <tr>
      <th>1255</th>
      <td>dst_host_serror_rate</td>
      <td>dst_host_srv_serror_rate</td>
      <td>0.985</td>
    </tr>
    <tr>
      <th>774</th>
      <td>serror_rate</td>
      <td>dst_host_srv_serror_rate</td>
      <td>0.981</td>
    </tr>
    <tr>
      <th>773</th>
      <td>serror_rate</td>
      <td>dst_host_serror_rate</td>
      <td>0.979</td>
    </tr>
    <tr>
      <th>810</th>
      <td>srv_serror_rate</td>
      <td>dst_host_serror_rate</td>
      <td>0.978</td>
    </tr>
  </tbody>
</table>
</div>



**Leitura.** Há 10 pares de atributos com |r| > 0,95, quase todos do grupo de **taxas de erro**: a mesma
taxa de erro calculada em janelas diferentes (2 segundos × últimas 100 conexões) ou para o host × para o
serviço (`serror_rate` × `srv_serror_rate` × `dst_host_serror_rate`). Também `num_compromised` e `num_root`
são praticamente idênticos (r = 0,999).

> **Decisão:** **manter os atributos correlacionados.** Árvores escolhem um dos atributos redundantes em
> cada divisão sem prejuízo para a predição, e a regressão logística usa regularização L2, que distribui o
> peso entre atributos correlacionados em vez de produzir coeficientes instáveis. O custo da redundância
> fica na **interpretação**: a importância de um grupo pode se dividir entre seus membros (considerado na
> Seção 8.2).

**Síntese da EDA: achados e decisões**

| # | Achado | Decisão |
|---|---|---|
| 1 | Sem ausentes e sem duplicados; `num_outbound_cmds` constante (sempre 0) | sem imputação; descartar `num_outbound_cmds` |
| 2 | Coluna `difficulty` é metadado de construção da base | descartar (vazamento de informação) |
| 3 | 3 atributos categóricos; `flag` e `protocol_type` muito informativos | one-hot com `handle_unknown="ignore"` |
| 4 | Escalas e caudas extremas em contagens e volumes | `log1p` em 13 atributos (regra objetiva no treino) |
| 5 | Outliers concentrados em ataques | manter outliers |
| 6 | Grupos de taxas de erro com \|r\| > 0,95 | manter; considerar na interpretação |
| 7 | Classe binária equilibrada no treino | não balancear |
| 8 | `neptune` = 70% dos ataques; teste com 17 tipos novos e muito mais R2L/U2R | validação por tipo de ataque (Seção 6) |

## 5. Preparação dos dados

A tabela resume as transformações aplicadas, as alternativas consideradas e a justificativa da escolha.

| Decisão | Alternativa considerada | Justificativa |
|---|---|---|
| Descartar `difficulty` | usar como atributo | é metadado da construção da base (quantos classificadores acertaram o registro) → vazamento |
| Descartar `num_outbound_cmds` | manter | constante no treino, não carrega informação |
| Alvo binário `ataque` | alvo com 5 categorias | o IDS precisa decidir se alerta; categorias ficam para validação e análise de erros |
| One-hot em `protocol_type`, `service`, `flag` | ordinal / target encoding | categorias sem ordem; one-hot não usa o alvo; `handle_unknown="ignore"` tolera serviços novos |
| `log1p` em 13 atributos de cauda longa | só padronizar; `QuantileTransformer` | reduz a influência de valores de até 10⁹ mantendo a ordem dos valores; efeito testado na Seção 7.2 |
| `StandardScaler` só na regressão logística | padronizar para todos | modelos lineares regularizados dependem da escala; árvores não |
| Manter outliers | remover por IQR | volumes extremos são sinal de ataque |
| Manter atributos correlacionados | remover um de cada par | árvores e regularização L2 toleram redundância (Seção 4) |
| Sem balanceamento | SMOTE / pesos de classe | a classe binária já é equilibrada (Seção 4) |

**Prevenção de vazamento.** Todas as transformações que aprendem algo dos dados (as categorias do one-hot e
as médias e desvios do `StandardScaler`) ficam em um `ColumnTransformer` **dentro do `Pipeline`** do modelo.
Assim, em cada dobra da validação cruzada elas são ajustadas apenas com os dados de treino daquela dobra, e o
conjunto de teste nunca é usado para ajustar nada. A lista de atributos com `log1p` foi definida pela regra
da Seção 4 aplicada ao treino.


```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

CAT = ["protocol_type", "service", "flag"]
DROP = ["difficulty", "num_outbound_cmds", "label", "categoria", "ataque"]
FEATS = [c for c in COLS if c not in DROP]
NUM = [c for c in FEATS if c not in CAT]
# cauda longa = assimetria > 5 no treino (contagens e volumes; as taxas ficam entre 0 e 1)
LOG = [c for c in NUM if train_raw[c].skew() > 5 and train_raw[c].max() > 1]
LIN = [c for c in NUM if c not in LOG]
print(f"{len(FEATS)} atributos de entrada: {len(CAT)} categóricos, {len(LOG)} com log1p, {len(LIN)} numéricos restantes")
print("Com log1p:", LOG)

X_train, y_train = train_raw[FEATS], train_raw["ataque"]
X_test,  y_test  = test_raw[FEATS],  test_raw["ataque"]

def preproc(escalar: bool, log: bool = True):
    num_log = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] if log else []
    esc = [("sc", StandardScaler())] if escalar else []
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("log", Pipeline(num_log + esc) if (num_log or esc) else "passthrough", LOG),
        ("num", Pipeline(esc) if esc else "passthrough", LIN),
    ])

n_saida = preproc(True).fit(X_train).transform(X_train.head(1)).shape[1]
print("Dimensão após o pré-processamento:", n_saida)
```

    40 atributos de entrada: 3 categóricos, 13 com log1p, 24 numéricos restantes
    Com log1p: ['duration', 'src_bytes', 'dst_bytes', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'num_compromised', 'su_attempted', 'num_root', 'num_file_creations', 'num_shells', 'num_access_files']


    Dimensão após o pré-processamento: 121


**Leitura.** Os 40 atributos de entrada viram **121 colunas** depois do pré-processamento: os três
categóricos geram 84 colunas de one-hot (3 protocolos + 70 serviços + 11 *flags*), e os 37 numéricos
continuam como uma coluna cada. A mesma função `preproc` monta o pré-processamento de todos os modelos,
mudando apenas se há padronização (`escalar`) e se há `log1p` (`log`), o que garante que todos recebem os
mesmos dados.

## 6. Metodologia

### 6.1 Baseline e modelos

**Baseline (obrigatório).** `DummyClassifier(strategy="most_frequent")`: sempre prevê a classe mais
frequente do treino ("normal"). Ele mostra o desempenho de um modelo que não aprende nada: detecção de 0%.
Como referência simples adicional, usamos uma **árvore de decisão** com parâmetros padrão.

| Modelo | Por que incluir | Hiperparâmetros ajustados (grade) |
|---|---|---|
| Regressão Logística (L2) | modelo linear e interpretável; testa se uma fronteira simples basta | `C` ∈ {0,01; 1; 100} (inverso da força de regularização) |
| Árvore de Decisão | regras legíveis; baseline não linear | nenhum (parâmetros padrão) |
| Random Forest | média de muitas árvores treinadas em amostras diferentes (*bagging*); reduz a variância de uma árvore única | `max_features` ∈ {√n; 30%} (atributos sorteados por divisão), `min_samples_leaf` ∈ {1; 5} (tamanho mínimo das folhas) |
| Gradient Boosting (`HistGradientBoostingClassifier`) | árvores treinadas em sequência, cada uma corrigindo os erros das anteriores; em geral o mais forte em dados tabulares | `learning_rate` ∈ {0,03; 0,1}, `max_leaf_nodes` ∈ {15; 31} (complexidade de cada árvore) |

**Modelos não incluídos.** KNN e SVM com kernel foram descartados por custo: com 126 mil exemplos, o SVM
com kernel tem tempo de treino que cresce aproximadamente entre o quadrado e o cubo do número de exemplos, e o KNN precisa comparar
cada conexão de teste com todo o treino. Além disso, ambos dependem de distâncias, que são pouco confiáveis
com 84 colunas de one-hot e atributos quase sempre zero.

As grades são pequenas de propósito: cada combinação exige 5 treinamentos, e o objetivo é verificar a
sensibilidade dos modelos à regularização, não espremer décimos de AUC.

### 6.2 Protocolos de validação

Usamos o arquivo de teste oficial (`KDDTest+`) **uma única vez**, na Seção 7.4. Todas as escolhas são feitas
com validação cruzada **dentro do treino**, com dois protocolos:

1. **CV estratificada (5 dobras).** O treino é dividido aleatoriamente em 5 partes com a mesma proporção de
   ataques; cada parte serve uma vez de validação. Todos os tipos de ataque aparecem no treino e na
   validação, então esse protocolo mede o desempenho em **ataques de tipos já conhecidos**.
2. **CV por tipo de ataque (5 dobras)**, proposta neste trabalho. Os 22 **tipos de ataque** do treino são
   sorteados entre as 5 dobras; o tráfego normal é dividido aleatoriamente. Na dobra *k*, a validação contém
   os normais da dobra *k* e **somente os ataques dos tipos sorteados para a dobra *k***, e o treino contém
   todos os outros dados. Assim, **todo ataque avaliado é de um tipo que o modelo nunca viu**. Esse protocolo
   reproduz, usando só o treino, a situação do teste oficial e do uso real.

> **Decisão:** a **CV por tipo de ataque** é o protocolo usado para escolher os hiperparâmetros, o modelo
> final e o limiar. A CV estratificada é reportada para comparação, para mostrar o quanto ela superestima o
> desempenho. A semente é fixa (`SEED = 42`) para que as dobras sejam as mesmas para todos os modelos.

### 6.3 Métricas

Com VP = ataques detectados, FN = ataques não detectados, FP = normais sinalizados e VN = normais aceitos:

| Métrica | Fórmula | Pergunta que responde | Uso |
|---|---|---|---|
| **Recall** (taxa de detecção) | VP / (VP + FN) | que fração dos ataques foi detectada? | métrica principal |
| **FPR** (taxa de falsos positivos) | FP / (FP + VN) | que fração do tráfego normal gerou alarme falso? | restrição operacional |
| Precisão | VP / (VP + FP) | dos alertas, quantos eram ataques? | complementar |
| F1 | média harmônica de precisão e recall | equilíbrio entre as duas | complementar |
| **ROC-AUC** | área sob a curva recall × FPR | o modelo dá probabilidade maior a ataques do que a normais? | **seleção de modelos** |
| Acurácia | acertos / total | — | só referência |

> **Decisão:** selecionar modelos e hiperparâmetros pela **ROC-AUC**, e não pelo recall. O recall depende do
> limiar (0,5 por padrão), e nós vamos escolher o limiar depois, de acordo com o custo dos erros. A ROC-AUC
> mede a qualidade da **ordenação** em todos os limiares ao mesmo tempo, que é o que importa nessa etapa.

### 6.4 Limiar de decisão

O classificador devolve uma probabilidade de ataque; o limiar transforma essa probabilidade em alerta. O
valor 0,5 não tem nada de especial: ele não leva em conta que um FN (intrusão não detectada) custa mais que
um FP (alarme falso), nem que os ataques novos podem receber probabilidades baixas.

> **Decisão:** escolher o limiar que **maximiza o recall mantendo a FPR ≤ 1%**, calculado com as
> probabilidades fora da dobra (*out-of-fold*) da CV por tipo de ataque. O teto de 1% é uma restrição
> operacional: em uma rede com milhões de conexões por dia, cada ponto percentual de FPR são dezenas de
> milhares de alarmes falsos, e um IDS com alarmes demais deixa de ser usado.

### 6.5 Limitação metodológica assumida

Os hiperparâmetros são escolhidos com a mesma CV por tipo de ataque usada para comparar os modelos, então as
médias dos modelos ajustados ficam **levemente otimistas**. A alternativa correta seria a CV aninhada, que
multiplicaria o custo computacional por cerca de 5. Como as grades são pequenas e o teste oficial, intocado,
serve de confirmação independente, aceitamos esse viés e o reportamos.


```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score, make_scorer

def fpr(y, p):  # taxa de falsos positivos
    y, p = np.asarray(y), np.asarray(p)
    return ((p == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)

SCORING = {"recall": "recall", "fpr": make_scorer(fpr), "precision": "precision",
           "f1": "f1", "roc_auc": "roc_auc", "accuracy": "accuracy"}

# --- Protocolo 1: CV estratificada
cv_estrat = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# --- Protocolo 2: CV por tipo de ataque (cada dobra de validação só tem tipos de ataque não vistos)
def cv_por_tipo(labels, n_splits=5, seed=SEED):
    rng = np.random.RandomState(seed)
    tipos = rng.permutation(sorted(labels[labels != "normal"].unique()))
    dobra_tipo = {t: i % n_splits for i, t in enumerate(tipos)}
    grupo = np.where(labels == "normal", rng.randint(0, n_splits, len(labels)),
                     labels.map(dobra_tipo).fillna(-1)).astype(int)
    return [(np.where(grupo != k)[0], np.where(grupo == k)[0]) for k in range(n_splits)]

cv_tipo = cv_por_tipo(train_raw["label"])
tab = pd.DataFrame({"tipos de ataque": [sorted(train_raw.label.iloc[v][train_raw.ataque.iloc[v] == 1].unique()) for _, v in cv_tipo],
                    "ataques na validação": [int(y_train.iloc[v].sum()) for _, v in cv_tipo],
                    "normais na validação": [int((y_train.iloc[v] == 0).sum()) for _, v in cv_tipo]})
tab["tipos de ataque"] = tab["tipos de ataque"].apply(", ".join)
tab
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>tipos de ataque</th>
      <th>ataques na validação</th>
      <th>normais na validação</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>back, ipsweep, neptune, smurf, teardrop</td>
      <td>49307</td>
      <td>13562</td>
    </tr>
    <tr>
      <th>1</th>
      <td>land, phf, pod, warezclient, warezmaster</td>
      <td>1133</td>
      <td>13455</td>
    </tr>
    <tr>
      <th>2</th>
      <td>loadmodule, multihop, perl, spy</td>
      <td>21</td>
      <td>13240</td>
    </tr>
    <tr>
      <th>3</th>
      <td>buffer_overflow, guess_passwd, nmap, satan</td>
      <td>5209</td>
      <td>13405</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ftp_write, imap, portsweep, rootkit</td>
      <td>2960</td>
      <td>13681</td>
    </tr>
  </tbody>
</table>
</div>



**Leitura.** As dobras da CV por tipo de ataque são muito diferentes entre si: a dobra 0 recebeu `neptune` e
`smurf` (49.307 ataques), enquanto a dobra 2 ficou com apenas 21 ataques (`loadmodule`, `multihop`, `perl`,
`spy`). Isso é inevitável quando se sorteiam tipos de ataque com tamanhos tão desiguais.

> **Decisão:** aceitar a heterogeneidade e, por isso, (i) reportar média **e desvio-padrão** das 5 dobras, e
> (ii) para escolher o limiar, juntar as previsões fora da dobra de todas as dobras em vez de usar a média
> por dobra, para que a dobra com 21 ataques não tenha o mesmo peso que a dobra com 49 mil.


```python
def tuned(pipe, grid):
    return GridSearchCV(pipe, grid, cv=cv_tipo, scoring="roc_auc", n_jobs=1, refit=True)

models = {
    "Baseline (Dummy)": DummyClassifier(strategy="most_frequent"),
    "Árvore (padrão)": Pipeline([("pre", preproc(False)),
                                 ("clf", DecisionTreeClassifier(random_state=SEED))]),
    "Reg. Logística": tuned(
        Pipeline([("pre", preproc(True)), ("clf", LogisticRegression(max_iter=3000, random_state=SEED))]),
        {"clf__C": [0.01, 1, 100]}),
    "Random Forest": tuned(
        Pipeline([("pre", preproc(False)),
                  ("clf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED))]),
        {"clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 5]}),
    "Gradient Boosting": tuned(
        Pipeline([("pre", preproc(False)), ("clf", HistGradientBoostingClassifier(random_state=SEED))]),
        {"clf__learning_rate": [0.03, 0.1], "clf__max_leaf_nodes": [15, 31]}),
}

t0 = time.time()
for nome, m in models.items():
    if isinstance(m, GridSearchCV):
        m.fit(X_train, y_train)
        print(f"{nome:<18} melhores hiperparâmetros: {m.best_params_}  (AUC CV-tipo = {m.best_score_:.3f})")
print(f"tempo total do ajuste: {time.time() - t0:.0f} s")

# A partir daqui, cada modelo ajustado é usado com os hiperparâmetros fixos escolhidos acima
final_pipes = {n: (m.best_estimator_ if isinstance(m, GridSearchCV) else m) for n, m in models.items()}
```

    Reg. Logística     melhores hiperparâmetros: {'clf__C': 0.01}  (AUC CV-tipo = 0.883)


    Random Forest      melhores hiperparâmetros: {'clf__max_features': 'sqrt', 'clf__min_samples_leaf': 5}  (AUC CV-tipo = 0.978)


    Gradient Boosting  melhores hiperparâmetros: {'clf__learning_rate': 0.1, 'clf__max_leaf_nodes': 15}  (AUC CV-tipo = 0.982)
    tempo total do ajuste: 274 s


**Leitura dos hiperparâmetros escolhidos.** Nos três modelos ajustados, a busca preferiu, em pelo menos um
hiperparâmetro, a opção **mais regularizada** da grade: `C = 0,01` (a regularização mais forte) na regressão
logística, folhas com no mínimo 5 exemplos no Random Forest e árvores com 15 folhas (em vez de 31) no Gradient
Boosting. Faz sentido: avaliados em ataques que nunca viram, modelos mais simples, que memorizam menos os
detalhes dos ataques do treino, generalizam melhor.

> **Decisão:** a partir daqui, cada modelo é usado com os hiperparâmetros fixos acima (`final_pipes`).

## 7. Experimentos e resultados

### 7.1 Comparação dos modelos nos dois protocolos de validação


```python
from sklearn.base import clone
cv_res, linhas = {}, []
for proto, cv in [("estratificada", cv_estrat), ("por tipo", cv_tipo)]:
    for nome, pipe in final_pipes.items():
        r = cross_validate(clone(pipe), X_train, y_train, cv=cv, scoring=SCORING, n_jobs=1)
        cv_res[(proto, nome)] = r
        linhas.append({"protocolo": proto, "modelo": nome,
                       **{m: f"{r['test_'+m].mean():.3f} ± {r['test_'+m].std():.3f}"
                          for m in ["recall", "fpr", "f1", "roc_auc"]}})
res_cv = pd.DataFrame(linhas).set_index(["protocolo", "modelo"])
res_cv
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>recall</th>
      <th>fpr</th>
      <th>f1</th>
      <th>roc_auc</th>
    </tr>
    <tr>
      <th>protocolo</th>
      <th>modelo</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="5" valign="top">estratificada</th>
      <th>Baseline (Dummy)</th>
      <td>0.000 ± 0.000</td>
      <td>0.000 ± 0.000</td>
      <td>0.000 ± 0.000</td>
      <td>0.500 ± 0.000</td>
    </tr>
    <tr>
      <th>Árvore (padrão)</th>
      <td>0.998 ± 0.000</td>
      <td>0.001 ± 0.000</td>
      <td>0.998 ± 0.000</td>
      <td>0.999 ± 0.000</td>
    </tr>
    <tr>
      <th>Reg. Logística</th>
      <td>0.978 ± 0.001</td>
      <td>0.018 ± 0.001</td>
      <td>0.979 ± 0.001</td>
      <td>0.997 ± 0.000</td>
    </tr>
    <tr>
      <th>Random Forest</th>
      <td>0.997 ± 0.000</td>
      <td>0.001 ± 0.000</td>
      <td>0.998 ± 0.000</td>
      <td>1.000 ± 0.000</td>
    </tr>
    <tr>
      <th>Gradient Boosting</th>
      <td>0.998 ± 0.000</td>
      <td>0.001 ± 0.000</td>
      <td>0.998 ± 0.000</td>
      <td>1.000 ± 0.000</td>
    </tr>
    <tr>
      <th rowspan="5" valign="top">por tipo</th>
      <th>Baseline (Dummy)</th>
      <td>0.600 ± 0.490</td>
      <td>0.600 ± 0.490</td>
      <td>0.090 ± 0.120</td>
      <td>0.500 ± 0.000</td>
    </tr>
    <tr>
      <th>Árvore (padrão)</th>
      <td>0.572 ± 0.266</td>
      <td>0.001 ± 0.000</td>
      <td>0.641 ± 0.245</td>
      <td>0.785 ± 0.133</td>
    </tr>
    <tr>
      <th>Reg. Logística</th>
      <td>0.567 ± 0.299</td>
      <td>0.016 ± 0.004</td>
      <td>0.590 ± 0.360</td>
      <td>0.883 ± 0.153</td>
    </tr>
    <tr>
      <th>Random Forest</th>
      <td>0.561 ± 0.300</td>
      <td>0.001 ± 0.000</td>
      <td>0.643 ± 0.288</td>
      <td>0.978 ± 0.033</td>
    </tr>
    <tr>
      <th>Gradient Boosting</th>
      <td>0.669 ± 0.296</td>
      <td>0.001 ± 0.000</td>
      <td>0.712 ± 0.286</td>
      <td>0.982 ± 0.024</td>
    </tr>
  </tbody>
</table>
</div>




```python
resumo = pd.DataFrame([{"protocolo": p, "modelo": n, "recall": r["test_recall"].mean(), "ROC-AUC": r["test_roc_auc"].mean()}
                       for (p, n), r in cv_res.items() if n != "Baseline (Dummy)"])
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, met in zip(axes, ["recall", "ROC-AUC"]):
    sns.barplot(data=resumo, x="modelo", y=met, hue="protocolo", ax=ax, palette=["#4C72B0", "#C44E52"])
    ax.set_ylim(0.4 if met == "recall" else 0.7, 1.06); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15)
    for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=8)
    ax.set_title("recall médio (limiar 0,5)" if met == "recall" else "ROC-AUC média (independe do limiar)")
    ax.legend(loc="lower left", fontsize=9, title="CV")
plt.tight_layout(); plt.savefig(FIG / "05_comparacao_cv.png", dpi=150); plt.show()
```


    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_30_0.png)
    


**Leitura da comparação.**
- Na **CV estratificada**, todos os modelos de árvore passam de 0,997 de recall e de ROC-AUC, com FPR de
  0,1%. Por esse protocolo, o problema pareceria resolvido.
- Na **CV por tipo de ataque**, o recall no limiar 0,5 cai para 0,56–0,67. A ROC-AUC da árvore única cai
  para 0,785 e a da regressão logística para 0,883. Os modelos de **conjunto** (Random Forest e Gradient
  Boosting) mantêm ROC-AUC ≈ 0,98: ainda **ordenam** bem os ataques novos (dão a eles probabilidade maior que
  ao tráfego normal), mas essa probabilidade muitas vezes fica abaixo de 0,5, e por isso o recall no limiar
  padrão cai.
- O desvio-padrão alto (± 0,3 no recall) vem da heterogeneidade das dobras, discutida acima.
- O **baseline** tem recall de 0,60 ± 0,49 na CV por tipo, mas isso não indica aprendizado. Quando a dobra
  de validação esconde poucos ataques, os ataques são maioria no treino daquela dobra, e o Dummy passa a
  prever "ataque" para tudo (recall = 1 e FPR = 1). Nas demais dobras ele prevê "normal" para tudo (recall = 0).
  Por isso o F1 médio dele é 0,09.

> **Decisão:** descartar a **árvore única** e a **regressão logística** como candidatas a modelo final. Ambas
> têm ROC-AUC bem menor na CV por tipo de ataque (0,785 e 0,883 contra ≈ 0,98) e a regressão logística tem
> FPR 16 vezes maior. A escolha fica entre Random Forest e Gradient Boosting.

### 7.2 Experimento de configuração: transformação logarítmica

A transformação `log1p` foi motivada pela EDA. Testamos se ela de fato ajuda na regressão logística (modelo
sensível à escala) e no gradient boosting (que, em princípio, não deveria se importar com transformações
monotônicas), sempre pela CV por tipo de ataque.


```python
cfgs = {}
for nome, base in [("Reg. Logística", final_pipes["Reg. Logística"]), ("Gradient Boosting", final_pipes["Gradient Boosting"])]:
    escalar = nome == "Reg. Logística"
    for log in (True, False):
        p = clone(base).set_params(pre=preproc(escalar, log=log))
        r = cross_validate(p, X_train, y_train, cv=cv_tipo, scoring=["recall", "roc_auc"], n_jobs=1)
        cfgs[(nome, "com log1p" if log else "sem log1p")] = {
            "recall": f"{r['test_recall'].mean():.3f} ± {r['test_recall'].std():.3f}",
            "roc_auc": f"{r['test_roc_auc'].mean():.3f} ± {r['test_roc_auc'].std():.3f}"}
pd.DataFrame(cfgs).T
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>recall</th>
      <th>roc_auc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="2" valign="top">Reg. Logística</th>
      <th>com log1p</th>
      <td>0.567 ± 0.299</td>
      <td>0.883 ± 0.153</td>
    </tr>
    <tr>
      <th>sem log1p</th>
      <td>0.548 ± 0.270</td>
      <td>0.842 ± 0.169</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">Gradient Boosting</th>
      <th>com log1p</th>
      <td>0.669 ± 0.296</td>
      <td>0.982 ± 0.024</td>
    </tr>
    <tr>
      <th>sem log1p</th>
      <td>0.669 ± 0.296</td>
      <td>0.982 ± 0.024</td>
    </tr>
  </tbody>
</table>
</div>



**Leitura.** O `log1p` aumentou a ROC-AUC da regressão logística de 0,842 para 0,883 na CV por tipo de
ataque, e não mudou nada no Gradient Boosting (resultados idênticos). Os dois resultados eram esperados: o
modelo linear é sensível às caudas longas, enquanto o `HistGradientBoosting` divide cada atributo em faixas
pelos quantis, e uma transformação que preserva a ordem dos valores (como o log) não altera os quantis.

> **Decisão:** **manter o `log1p` em todos os pipelines.** Ele melhora o modelo linear e é neutro para as
> árvores, então mantê-lo deixa o pré-processamento igual para todos os modelos sem custo.

### 7.3 Escolha do modelo final e do limiar de decisão


```python
from sklearn.metrics import roc_curve

auc_tipo = {n: cv_res[("por tipo", n)]["test_roc_auc"].mean() for n in final_pipes if n != "Baseline (Dummy)"}
FINAL_NAME = max(auc_tipo, key=auc_tipo.get)
print("Maior ROC-AUC na CV por tipo de ataque:", FINAL_NAME, f"({auc_tipo[FINAL_NAME]:.3f})")

# probabilidades fora da dobra na CV por tipo de ataque (só treino)
oof = np.zeros(len(y_train))
for tr_idx, va_idx in cv_tipo:
    m = clone(final_pipes[FINAL_NAME]).fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
    oof[va_idx] = m.predict_proba(X_train.iloc[va_idx])[:, 1]

FPR_MAX = 0.01
fpr_c, tpr_c, thr_c = roc_curve(y_train, oof)
ok = fpr_c <= FPR_MAX
THRESH = float(thr_c[ok][np.argmax(tpr_c[ok])])
for t in (0.5, THRESH):
    p = (oof >= t).astype(int)
    print(f"  limiar {t:.3f}: recall = {recall_score(y_train, p):.3f}   FPR = {fpr(y_train, p):.4f}   precisão = {precision_score(y_train, p):.3f}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ts = np.linspace(0.005, 0.95, 120)
ax.plot(ts, [recall_score(y_train, oof >= t) for t in ts], label="recall")
ax.plot(ts, [fpr(y_train, (oof >= t).astype(int)) for t in ts], label="FPR")
ax.axvline(0.5, ls=":", c="gray", label="limiar 0,5")
ax.axvline(THRESH, ls="--", c="#C44E52", label=f"limiar escolhido ({THRESH:.3f})")
ax.axhline(FPR_MAX, ls=":", c="#C44E52", lw=.8)
ax.set_xlabel("limiar de probabilidade (ataque)"); ax.set_title(f"{FINAL_NAME}: recall e FPR × limiar\n(previsões fora da dobra, CV por tipo de ataque)")
ax.legend(); plt.tight_layout(); plt.savefig(FIG / "06_limiar.png", dpi=150); plt.show()
```

    Maior ROC-AUC na CV por tipo de ataque: Gradient Boosting (0.982)


      limiar 0.500: recall = 0.819   FPR = 0.0009   precisão = 0.999
      limiar 0.039: recall = 0.933   FPR = 0.0100   precisão = 0.988



    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_36_2.png)
    


**Escolha do modelo.** Pelo critério definido na metodologia (maior ROC-AUC na CV por tipo de ataque), o
escolhido foi o **Gradient Boosting**: ROC-AUC de 0,982 ± 0,024, contra 0,978 ± 0,033 do Random Forest. A
diferença na AUC é pequena diante do desvio-padrão, então os dois seriam opções razoáveis; o desempate a
favor do Gradient Boosting vem de ele ter o maior recall nesse protocolo (0,669 contra 0,561) com a mesma FPR
(0,1%).

**Escolha do limiar.** Com as previsões fora da dobra da CV por tipo de ataque:
- no limiar 0,5, o modelo detecta 81,9% dos ataques de tipos não vistos, com FPR de 0,09%;
- o maior limiar com FPR ≤ 1% é **0,039**, que eleva a detecção para **93,3%** com FPR de 1,0%.

O gráfico mostra a troca: à medida que o limiar desce de 0,95 até perto de 0,05, o recall sobe de forma
contínua e a FPR continua praticamente zero; abaixo de ≈ 0,04 a FPR começa a subir rapidamente. O limiar
escolhido fica no ponto em que a FPR atinge 1%. Um limiar tão baixo confirma o diagnóstico da Seção
7.1: diante de ataques novos, o modelo fica "inseguro" e atribui probabilidades baixas, mas ainda maiores que
as do tráfego normal.

> **Decisão:** modelo final = **Gradient Boosting** (`learning_rate = 0,1`, `max_leaf_nodes = 15`) com
> **limiar 0,039**. Tudo foi decidido antes de olhar o conjunto de teste.

### 7.4 Avaliação final no conjunto de teste oficial (KDDTest+, usado uma única vez)

Os modelos são reajustados no treino completo com os hiperparâmetros escolhidos e avaliados no teste
oficial. Mostramos todos no limiar 0,5, para comparação, e o modelo final também no limiar escolhido na
Seção 7.3. Nenhum resultado desta seção foi usado para mudar escolhas anteriores.


```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, classification_report

def resumo_teste(nome, pred, proba=None):
    return {"modelo": nome, "recall": recall_score(y_test, pred, zero_division=0),
            "FPR": fpr(y_test, pred), "precisão": precision_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0), "acurácia": accuracy_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba) if proba is not None else 0.5,
            "FN": int(((pred == 0) & (y_test == 1)).sum()), "FP": int(((pred == 1) & (y_test == 0)).sum())}

fitted, proba_test, linhas = {}, {}, []
for nome, pipe in final_pipes.items():
    fitted[nome] = clone(pipe).fit(X_train, y_train)
    pr = fitted[nome].predict_proba(X_test)[:, 1] if nome != "Baseline (Dummy)" else None
    proba_test[nome] = pr
    pred = fitted[nome].predict(X_test) if pr is None else (pr >= 0.5).astype(int)
    linhas.append(resumo_teste(f"{nome} – limiar 0,5", pred, pr))

p_final = proba_test[FINAL_NAME]
pred_final = (p_final >= THRESH).astype(int)
linhas.append(resumo_teste(f"{FINAL_NAME} – limiar {THRESH:.3f}", pred_final, p_final))
res_test = pd.DataFrame(linhas).set_index("modelo")
res_test.round(3)
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>recall</th>
      <th>FPR</th>
      <th>precisão</th>
      <th>F1</th>
      <th>acurácia</th>
      <th>ROC-AUC</th>
      <th>FN</th>
      <th>FP</th>
    </tr>
    <tr>
      <th>modelo</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Baseline (Dummy) – limiar 0,5</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.431</td>
      <td>0.500</td>
      <td>12833</td>
      <td>0</td>
    </tr>
    <tr>
      <th>Árvore (padrão) – limiar 0,5</th>
      <td>0.681</td>
      <td>0.039</td>
      <td>0.959</td>
      <td>0.796</td>
      <td>0.801</td>
      <td>0.821</td>
      <td>4099</td>
      <td>377</td>
    </tr>
    <tr>
      <th>Reg. Logística – limiar 0,5</th>
      <td>0.612</td>
      <td>0.073</td>
      <td>0.917</td>
      <td>0.734</td>
      <td>0.747</td>
      <td>0.877</td>
      <td>4983</td>
      <td>713</td>
    </tr>
    <tr>
      <th>Random Forest – limiar 0,5</th>
      <td>0.605</td>
      <td>0.028</td>
      <td>0.966</td>
      <td>0.744</td>
      <td>0.763</td>
      <td>0.965</td>
      <td>5065</td>
      <td>271</td>
    </tr>
    <tr>
      <th>Gradient Boosting – limiar 0,5</th>
      <td>0.667</td>
      <td>0.027</td>
      <td>0.970</td>
      <td>0.790</td>
      <td>0.799</td>
      <td>0.958</td>
      <td>4278</td>
      <td>262</td>
    </tr>
    <tr>
      <th>Gradient Boosting – limiar 0.039</th>
      <td>0.792</td>
      <td>0.038</td>
      <td>0.965</td>
      <td>0.870</td>
      <td>0.865</td>
      <td>0.958</td>
      <td>2672</td>
      <td>371</td>
    </tr>
  </tbody>
</table>
</div>




```python
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
for ax, pred, tit in [(axes[0], (p_final >= .5).astype(int), "limiar 0,5"), (axes[1], pred_final, f"limiar {THRESH:.3f}")]:
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["normal", "ataque"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{FINAL_NAME} – teste ({tit})"); ax.grid(False); ax.set_xlabel("previsto"); ax.set_ylabel("real")
for nome in final_pipes:
    if nome != "Baseline (Dummy)":
        RocCurveDisplay.from_predictions(y_test, proba_test[nome], ax=axes[2], name=nome)
axes[2].plot([0, 1], [0, 1], ":", c="gray"); axes[2].set_title("Curvas ROC – teste oficial")
axes[2].set_xlabel("taxa de falsos positivos"); axes[2].set_ylabel("taxa de detecção (recall)")
axes[2].legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(FIG / "07_teste.png", dpi=150); plt.show()
print(classification_report(y_test, pred_final, target_names=["normal", "ataque"], digits=3))
```


    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_40_0.png)
    


                  precision    recall  f1-score   support
    
          normal      0.778     0.962     0.860      9711
          ataque      0.965     0.792     0.870     12833
    
        accuracy                          0.865     22544
       macro avg      0.871     0.877     0.865     22544
    weighted avg      0.884     0.865     0.866     22544
    



```python
# Quanto cada protocolo de validação "previu" o desempenho no teste? (modelo final, limiar 0,5)
comp = pd.DataFrame({
    "CV estratificada": {m: cv_res[("estratificada", FINAL_NAME)]["test_" + k].mean() for m, k in [("recall", "recall"), ("ROC-AUC", "roc_auc")]},
    "CV por tipo de ataque": {m: cv_res[("por tipo", FINAL_NAME)]["test_" + k].mean() for m, k in [("recall", "recall"), ("ROC-AUC", "roc_auc")]},
    "Teste oficial": {"recall": res_test.loc[f"{FINAL_NAME} – limiar 0,5", "recall"],
                      "ROC-AUC": res_test.loc[f"{FINAL_NAME} – limiar 0,5", "ROC-AUC"]}})
comp.round(3)
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>CV estratificada</th>
      <th>CV por tipo de ataque</th>
      <th>Teste oficial</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>recall</th>
      <td>0.998</td>
      <td>0.669</td>
      <td>0.667</td>
    </tr>
    <tr>
      <th>ROC-AUC</th>
      <td>1.000</td>
      <td>0.982</td>
      <td>0.958</td>
    </tr>
  </tbody>
</table>
</div>



**Leitura dos resultados no teste.**

- **Modelo final.** Com o limiar escolhido, o Gradient Boosting detectou **79,2%** dos ataques (contra
  66,7% no limiar 0,5), com FPR de **3,8%** (contra 2,7%), precisão de 96,5% e ROC-AUC de 0,958. Em números
  absolutos: 2.672 ataques não detectados e 371 alarmes falsos em 22.544 conexões. O novo limiar recuperou
  1.606 ataques ao custo de 109 alarmes falsos a mais. O baseline não detecta nenhum ataque.
- **A validação por tipo de ataque previu o teste; a estratificada, não.** No limiar 0,5, a CV estratificada
  indicava recall de 0,998, a CV por tipo indicava 0,669 e o teste deu **0,667**. Isso confirma a hipótese
  da Seção 2 e é o principal resultado metodológico do trabalho: **a forma de validar importa mais do que a
  escolha do algoritmo**. A validação aleatória mede uma situação (ataques conhecidos) que não é a de uso real.
- **A ROC-AUC caiu menos que o recall** (0,982 na CV por tipo → 0,958 no teste). O teste é ainda mais difícil
  que a simulação, porque também tem tráfego normal com perfil diferente (Seção 8.1).
- **Por que não a árvore única, que teve recall maior no limiar 0,5 (0,681)?** Porque no limiar 0,5 os
  modelos operam com FPR diferentes. A árvore precisou de 3,9% de FPR para detectar 68,1%; o Gradient
  Boosting, com FPR praticamente igual (3,8%), detecta 79,2%. A ROC-AUC, que compara todos os limiares,
  mostra a mesma coisa (0,821 contra 0,958).
- **Random Forest.** Teve ROC-AUC um pouco maior no teste (0,965 contra 0,958). Não trocamos de modelo por
  isso: escolher pelo resultado do teste o transformaria em validação, e o desempenho reportado deixaria de
  ser uma estimativa honesta.

## 8. Discussão

### 8.1 Análise de erros por categoria e por tipo de ataque


```python
ana = test_raw[["label", "categoria", "tipo_novo", "service", "ataque"]].copy()
ana["p"] = p_final; ana["pred"] = pred_final
atq = ana[ana.ataque == 1]

por_cat = atq.groupby(["categoria", "tipo_novo"]).agg(n=("pred", "size"), detectados=("pred", "sum"))
por_cat["recall"] = por_cat.detectados / por_cat.n
por_cat = por_cat.rename(index={False: "conhecido", True: "novo"}, level=1)
display(por_cat.round(3))

fig, ax = plt.subplots(figsize=(8, 3.8))
pc = por_cat.reset_index()
sns.barplot(data=pc, x="categoria", y="recall", hue="tipo_novo", order=["DoS", "Probe", "R2L", "U2R"],
            palette={"conhecido": "#4C72B0", "novo": "#C44E52"}, ax=ax)
for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8)
ax.set_ylim(0, 1.25); ax.set_title(f"Taxa de detecção no teste por categoria\n({FINAL_NAME}, limiar {THRESH:.3f})")
ax.legend(title="tipo de ataque", ncol=2, loc="upper center"); plt.tight_layout(); plt.savefig(FIG / "08_erros_categoria.png", dpi=150); plt.show()
```


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>n</th>
      <th>detectados</th>
      <th>recall</th>
    </tr>
    <tr>
      <th>categoria</th>
      <th>tipo_novo</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="2" valign="top">DoS</th>
      <th>conhecido</th>
      <td>5741</td>
      <td>5741</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>novo</th>
      <td>1717</td>
      <td>1171</td>
      <td>0.682</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">Probe</th>
      <th>conhecido</th>
      <td>1106</td>
      <td>1106</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>novo</th>
      <td>1315</td>
      <td>1149</td>
      <td>0.874</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">R2L</th>
      <th>conhecido</th>
      <td>2199</td>
      <td>842</td>
      <td>0.383</td>
    </tr>
    <tr>
      <th>novo</th>
      <td>555</td>
      <td>15</td>
      <td>0.027</td>
    </tr>
    <tr>
      <th rowspan="2" valign="top">U2R</th>
      <th>conhecido</th>
      <td>37</td>
      <td>25</td>
      <td>0.676</td>
    </tr>
    <tr>
      <th>novo</th>
      <td>163</td>
      <td>112</td>
      <td>0.687</td>
    </tr>
  </tbody>
</table>
</div>



    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_44_1.png)
    



```python
por_tipo = atq.groupby("label").agg(categoria=("categoria", "first"), novo=("tipo_novo", "first"),
                                    n=("pred", "size"), recall=("pred", "mean"))
por_tipo["não detectados"] = (por_tipo.n * (1 - por_tipo.recall)).round().astype(int)
print("Tipos de ataque com mais registros NÃO detectados no teste:")
display(por_tipo.sort_values("não detectados", ascending=False).head(10).round(3))

fp = ana[(ana.ataque == 0) & (ana.pred == 1)]
print(f"Falsos positivos: {len(fp)} de {int((ana.ataque == 0).sum())} conexões normais")
display(pd.concat({"FP": fp.service.value_counts().head(6),
                   "% dos normais desse serviço": (fp.service.value_counts() / ana[ana.ataque == 0].service.value_counts()).reindex(fp.service.value_counts().head(6).index) * 100},
                  axis=1).round(1))
```

    Tipos de ataque com mais registros NÃO detectados no teste:



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>categoria</th>
      <th>novo</th>
      <th>n</th>
      <th>recall</th>
      <th>não detectados</th>
    </tr>
    <tr>
      <th>label</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>guess_passwd</th>
      <td>R2L</td>
      <td>False</td>
      <td>1231</td>
      <td>0.029</td>
      <td>1195</td>
    </tr>
    <tr>
      <th>snmpguess</th>
      <td>R2L</td>
      <td>True</td>
      <td>331</td>
      <td>0.009</td>
      <td>328</td>
    </tr>
    <tr>
      <th>mailbomb</th>
      <td>DoS</td>
      <td>True</td>
      <td>293</td>
      <td>0.235</td>
      <td>224</td>
    </tr>
    <tr>
      <th>processtable</th>
      <td>DoS</td>
      <td>True</td>
      <td>685</td>
      <td>0.708</td>
      <td>200</td>
    </tr>
    <tr>
      <th>snmpgetattack</th>
      <td>R2L</td>
      <td>True</td>
      <td>178</td>
      <td>0.000</td>
      <td>178</td>
    </tr>
    <tr>
      <th>mscan</th>
      <td>Probe</td>
      <td>True</td>
      <td>996</td>
      <td>0.833</td>
      <td>166</td>
    </tr>
    <tr>
      <th>warezmaster</th>
      <td>R2L</td>
      <td>False</td>
      <td>944</td>
      <td>0.840</td>
      <td>151</td>
    </tr>
    <tr>
      <th>apache2</th>
      <td>DoS</td>
      <td>True</td>
      <td>737</td>
      <td>0.834</td>
      <td>122</td>
    </tr>
    <tr>
      <th>httptunnel</th>
      <td>U2R</td>
      <td>True</td>
      <td>133</td>
      <td>0.692</td>
      <td>41</td>
    </tr>
    <tr>
      <th>sendmail</th>
      <td>R2L</td>
      <td>True</td>
      <td>14</td>
      <td>0.071</td>
      <td>13</td>
    </tr>
  </tbody>
</table>
</div>


    Falsos positivos: 371 de 9711 conexões normais



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>FP</th>
      <th>% dos normais desse serviço</th>
    </tr>
    <tr>
      <th>service</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>private</th>
      <td>173</td>
      <td>20.3</td>
    </tr>
    <tr>
      <th>other</th>
      <td>43</td>
      <td>66.2</td>
    </tr>
    <tr>
      <th>http</th>
      <td>32</td>
      <td>0.5</td>
    </tr>
    <tr>
      <th>ecr_i</th>
      <td>32</td>
      <td>66.7</td>
    </tr>
    <tr>
      <th>ftp_data</th>
      <td>30</td>
      <td>9.4</td>
    </tr>
    <tr>
      <th>smtp</th>
      <td>17</td>
      <td>2.8</td>
    </tr>
  </tbody>
</table>
</div>


**Onde o modelo erra (por categoria).**
- **DoS e Probe conhecidos: 100% de detecção.** São ataques volumosos com assinatura estatística forte
  (muitas conexões, erros `S0`/`REJ`).
- **DoS e Probe novos: 68% e 87%.** Varreduras novas (`mscan`, `saint`) se parecem com as conhecidas.
  `mailbomb` (23,5% detectado) e `processtable` (70,8%) são DoS que não geram o padrão de erro de conexão
  típico do `neptune`/`smurf`.
- **R2L é a falha principal: 38% nos tipos conhecidos e 3% nos novos.** O caso mais claro é `guess_passwd`:
  tem 53 registros no treino e 1.231 no teste, e só 2,9% foram detectados. Ou seja, mesmo um tipo
  "conhecido" muda de perfil entre os arquivos. `snmpguess` e `snmpgetattack` (509 registros juntos)
  praticamente não são detectados: em atributos de conexão, uma consulta SNMP maliciosa é quase idêntica a
  uma legítima. Detectá-los exigiria olhar o conteúdo (por exemplo, a *community string*), que não está na base.
- **U2R: ≈ 68%**, sobre amostras pequenas (37 conhecidos, 163 novos).

**Falsos positivos.** A FPR subiu de 1% (CV) para 3,8% (teste), porque o tráfego **normal** também mudou de
distribuição. O caso típico é o serviço `private`: no treino, 95,5% das conexões `private` são ataques e só
1,5% das conexões normais usam esse serviço. No teste, 8,8% das normais são `private`, e o modelo
sinaliza 20% delas. O modelo aprendeu um atalho ("`private` ⇒ ataque") que vale no treino, mas não fora dele.

> **Conclusão da análise de erros:** os erros não se distribuem ao acaso. Os ataques de **alto volume**
> (DoS, Probe) são bem detectados mesmo quando novos; os de **baixo volume** (R2L), em que uma conexão
> maliciosa isolada se parece com uma normal, são o ponto cego. Isso indica que melhorar o algoritmo traria
> pouco ganho nessa categoria: seriam necessários **atributos diferentes** (conteúdo, sequência de comandos,
> histórico de autenticação). Os falsos positivos, por sua vez, vêm de **atalhos** aprendidos no treino, o que
> mostra a necessidade de monitorar e re-treinar o modelo em uso.

### 8.2 O que o modelo aprendeu (importância por permutação)

Importância de cada atributo **original** (o one-hot de `service` conta como um atributo só), medida como a
queda de ROC-AUC quando o atributo é embaralhado. Calculada em uma amostra estratificada do teste, para
manter o custo baixo.


```python
from sklearn.inspection import permutation_importance
amostra = X_test.sample(6000, random_state=SEED)
pi = permutation_importance(fitted[FINAL_NAME], amostra, y_test.loc[amostra.index], scoring="roc_auc",
                            n_repeats=5, random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 5))
imp.head(15)[::-1].plot.barh(ax=ax, color="#55A868", xerr=pd.Series(pi.importances_std, index=FEATS)[imp.head(15).index][::-1])
ax.set_title(f"Importância por permutação – {FINAL_NAME}\n(queda média de ROC-AUC, amostra do teste)")
plt.tight_layout(); plt.savefig(FIG / "09_importancia.png", dpi=150); plt.show()
imp.head(8).round(4)
```


    
![figura](trabalho_pratico_am_files/trabalho_pratico_am_48_0.png)
    





    src_bytes               0.044
    dst_host_srv_count      0.028
    service                 0.018
    dst_bytes               0.009
    dst_host_rerror_rate    0.007
    protocol_type           0.006
    hot                     0.006
    rerror_rate             0.004
    dtype: float64



**Leitura.** Os atributos mais importantes são `src_bytes`, `dst_host_srv_count`, `service` e `dst_bytes`,
os mesmos que lideraram a separação univariada na EDA (Seção 4). O modelo se apoia em **volume de dados** e
em **padrões de repetição de serviço** no host de destino, que distinguem bem DoS e varreduras. Esses
atributos dizem pouco sobre ataques de "baixo volume" como R2L, em que uma única conexão maliciosa tem volume
e padrão de serviço normais, o que é coerente com a análise de erros. A presença de `service` entre os mais
importantes também é coerente com o atalho do serviço `private` visto nos falsos positivos.

Dois cuidados de interpretação: (i) importância indica o que o modelo **usa**, não uma relação de causa; e
(ii) como as taxas de erro são muito correlacionadas entre si, a importância desse grupo fica dividida entre
seus membros, e cada um isoladamente parece menos importante do que o grupo é.

### 8.3 Limitações e riscos de generalização

- **Base antiga e simulada.** O tráfego de 1998 não reflete redes atuais nem IoT (tráfego criptografado,
  protocolos e ataques modernos). Os números absolutos não se transferem para redes reais; o que se transfere
  é a **lição metodológica** sobre validação e generalização.
- **Atributos agregados por conexão.** Sem *payload*, ataques que só diferem no conteúdo (R2L, SNMP) são
  essencialmente indistinguíveis. Isso é um limite dos dados, não de um algoritmo específico.
- **Mudança de distribuição também no tráfego normal**, o que aumentou a FPR no teste. Em produção, o modelo
  precisaria de **monitoramento e re-treino** periódicos.
- **Limiar escolhido por simulação.** A CV por tipo de ataque é uma aproximação: nada garante que os ataques
  futuros se pareçam com os tipos de ataque deixados de fora em cada dobra. O limiar muito baixo (≈ 0,04) é sensível a
  pequenas mudanças de calibração.
- **Seleção de hiperparâmetros sem CV aninhada.** As médias da CV por tipo para os modelos ajustados são
  levemente otimistas (Seção 6). No teste, o Random Forest teve ROC-AUC um pouco maior (0,965 contra 0,958);
  não trocamos o modelo por isso, porque escolher pelo teste o tornaria uma validação, e não uma avaliação.
- **Mapeamento de categorias.** A categoria de alguns ataques do teste (ex.: `httptunnel`) varia na
  literatura. Isso afeta apenas a tabela por categoria, não as métricas binárias.

### 8.4 Registro de decisões

| Fase | Decisão | Alternativa descartada | Evidência / justificativa | Seção |
|---|---|---|---|---|
| Negócio | Métricas principais: recall e FPR | acurácia | custo diferente de FN e FP; acurácia depende da proporção de ataques | 2 |
| Dados | Usar a divisão oficial `KDDTrain+` / `KDDTest+` | dividir o treino aleatoriamente | o teste oficial tem 17 tipos de ataque novos: é o cenário de interesse | 3 |
| Dados | Alvo binário; categorias só para validação e análise | alvo com 5 categorias | a decisão do IDS é alertar ou não | 3 |
| Preparação | Descartar `difficulty` e `num_outbound_cmds` | manter | vazamento; atributo constante | 3, 5 |
| Preparação | One-hot com `handle_unknown="ignore"` | ordinal / target encoding | sem ordem entre categorias; robustez a serviços novos | 4, 5 |
| Preparação | `log1p` em 13 atributos de cauda longa | só padronizar; remover outliers | +0,041 de ROC-AUC na regressão logística; neutro nas árvores | 4, 7.2 |
| Preparação | Manter outliers e atributos correlacionados | remover | outliers são sinal de ataque; árvores e L2 toleram redundância | 4 |
| Preparação | Sem balanceamento de classes | SMOTE / pesos | classe binária equilibrada; o problema é generalização | 4 |
| Modelagem | Baseline `DummyClassifier` + 4 modelos | KNN, SVM | custo com 126 mil exemplos e distâncias pouco confiáveis com one-hot | 6.1 |
| Validação | **CV por tipo de ataque** para todas as escolhas | CV estratificada | a estratificada previu recall de 0,998; o teste deu 0,667; a por tipo previu 0,669 | 6.2, 7.4 |
| Seleção | Critério de seleção: ROC-AUC | recall no limiar 0,5 | o limiar é escolhido depois; a AUC avalia a ordenação | 6.3 |
| Seleção | Hiperparâmetros mais regularizados | os mais complexos da grade | melhor AUC em ataques não vistos | 6.1, 7 |
| Seleção | Modelo final: Gradient Boosting | Random Forest | maior AUC (0,982) e maior recall (0,669) na CV por tipo | 7.1, 7.3 |
| Operação | Limiar 0,039 (FPR ≤ 1% na validação) | limiar 0,5 | detecção no teste de 66,7% → 79,2%, com FPR de 2,7% → 3,8% | 6.4, 7.3, 7.4 |
| Avaliação | Não trocar de modelo após o teste | trocar pelo Random Forest (AUC de teste maior) | o teste deve ser uma estimativa independente | 7.4 |

### 8.5 Implantação: como o modelo seria usado

Esta seção corresponde à fase de implantação do CRISP-DM. O modelo não deve ser implantado como está (ver
limitações na Seção 8.3), mas o estudo permite dizer **como** uma solução desse tipo deveria ser usada:

1. **Como complemento, não como substituto, de um IDS por assinaturas.** O modelo detecta todos os DoS e
   Probe conhecidos e a maior parte dos novos, mas tem um ponto cego em ataques de baixo volume (R2L), que
   precisam de inspeção de conteúdo.
2. **Para priorizar alertas, não para bloquear tráfego automaticamente.** Com FPR de 3,8% no teste, um
   bloqueio automático afetaria usuários legítimos. A probabilidade dada pelo modelo pode ordenar a fila de
   análise, colocando primeiro as conexões mais suspeitas.
3. **Com o limiar como parâmetro de operação.** O limiar deve ser recalibrado com dados da própria rede, de
   acordo com quantos alertas por dia a equipe consegue analisar.
4. **Com monitoramento contínuo.** Os falsos positivos do serviço `private` mostram que mudanças no tráfego
   normal degradam o modelo. É preciso acompanhar a taxa de alertas e a distribuição dos atributos, e
   re-treinar periodicamente com tráfego atual rotulado.
5. **Com validação por tipo de ataque em cada re-treino**, para que a estimativa de desempenho continue
   refletindo ataques novos, e não apenas os já conhecidos.

## 9. Conclusão

**Resposta à questão.** Um classificador treinado com conexões rotuladas distingue muito bem tráfego normal
de ataques **conhecidos**, mas perde parte da capacidade diante de **tipos de ataque novos**: o modelo final
detectou 79,2% dos ataques do teste oficial, com 3,8% de alarmes falsos, contra 0% do baseline. A perda se
concentra em ataques de baixo volume (R2L) e se deve principalmente aos atributos disponíveis.

Para ataques **conhecidos**, os modelos de árvore passam de 99,7% de detecção com cerca de 0,1% de alarmes
falsos (CV estratificada). Para ataques **novos**, o desempenho cai muito, e a forma de medir essa queda foi
o principal aprendizado do trabalho.

**Principais achados:**
1. **A validação precisa imitar o cenário de uso.** A CV por tipo de ataque, construída só com o treino,
   previu o recall do teste (0,669 contra 0,667). A CV estratificada o superestimou em mais de 30 pontos.
2. Modelos de **conjunto de árvores** generalizam melhor que a árvore única e que a regressão logística
   (ROC-AUC ≈ 0,96 no teste contra 0,82–0,88), e as versões **mais regularizadas** foram as preferidas.
3. Diante de ataques novos, os modelos ainda **ordenam** bem, mas ficam pouco confiantes. Por isso,
   **ajustar o limiar** com dados que simulam ataques novos aumentou a detecção no teste de 67% para 79%.
4. A principal falha (R2L, especialmente `guess_passwd` e SNMP) vem do **limite dos atributos**, e não do
   algoritmo.

**Trabalhos futuros:** avaliar em bases mais recentes e de IoT (ex.: CIC-IDS2017, TON_IoT, CICIoT2023);
combinar o classificador com **detecção de anomalias** (modelo treinado só com tráfego normal) para ataques
novos; calibrar as probabilidades; usar CV aninhada na seleção de hiperparâmetros; e incluir atributos de
conteúdo ou de fluxo mais ricos.

## 10. Referências e declaração de fontes

**Dados**
- Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). A detailed analysis of the KDD CUP 99 data
  set. *IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA)*.
- NSL-KDD dataset. Canadian Institute for Cybersecurity, University of New Brunswick. https://www.unb.ca/cic/datasets/nsl.html
- Cópia dos arquivos `KDDTrain+.txt` e `KDDTest+.txt` usada neste trabalho: https://github.com/jmnwong/NSL-KDD-Dataset
  (integridade verificada por SHA-256 no notebook; contagens de 125.973 e 22.544 registros iguais às da base oficial).

**Métodos e ferramentas**
- McHugh, J. (2000). Testing intrusion detection systems: a critique of the 1998 and 1999 DARPA intrusion
  detection system evaluations as performed by Lincoln Laboratory. *ACM Transactions on Information and
  System Security*, 3(4), 262–294.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830. https://scikit-learn.org
- Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS.
- pandas, NumPy, SciPy, Matplotlib e seaborn (versões impressas na primeira célula de código).

**Declaração de uso de IA generativa**

Utilizamos o assistente Claude (Anthropic) como apoio na implementação do código do notebook, na estruturação dos experimentos, na redação de partes do relatório e na preparação do material de apresentação. A escolha do tema, a revisão de todas as etapas, a execução e a verificação dos resultados foram feitas pela equipe, que compreende e se responsabiliza pelo código, pelas decisões metodológicas e pelas conclusões apresentadas.
