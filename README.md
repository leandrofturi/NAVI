# 🧬 NAVI - Navigation for Attention-based Visual Insights

Este projeto implementa um ambiente para interação com **Whole-Slide Images (.svs)** usando
[OpenSlide](https://openslide.org/).\
A ideia é simular um agente que navega sobre um WSI, escolhendo **tiles
(regiões)** para analisar em profundidade, inspirado em trabalhos como
[**RLogist**](https://doi.org/10.48550/arXiv.2212.01737).

------------------------------------------------------------------------

## ✨ Funcionalidades

-   **Compatível com [Gymnasium](https://gymnasium.farama.org/)**
    -   `reset()` retorna `(obs, info)`
    -   `step()` retorna `(obs, reward, terminated, truncated, info)`.

-   **Leitura de WSIs (`.svs`) via
    [openslide-python](https://pypi.org/project/openslide-python/)**.

-   **Observação**: matriz `(N_tiles, 6)` onde cada tile tem:

        [mean_R, mean_G, mean_B, x_norm, y_norm, visited_flag]

    -   `mean_RGB`: cor média em baixa magnificação
    -   `x_norm`, `y_norm`: posição normalizada do tile
    -   `visited_flag`: se o tile já foi observado em detalhe

-   **Ação**: índice do tile a observar em zoom

-   **Recompensa**: fração de tecido no tile observado (heurística HSV)

-   **Término**: número máximo de passos ou se todos tiles foram visitados

-   **Parâmetros ajustáveis**:

    -   `scan_level`: nível de varredura (baixa magnificação)
    -   `tile_size` / `stride`: granularidade e overlap dos tiles
    -   `zoom_read_limit`: tamanho máximo de leitura no nível 0
    -   `max_steps`: limite de passos por episódio

------------------------------------------------------------------------

## 📦 Instalação

### Dependências Python 3.12.3

``` bash
pip install gymnasium==1.2.1 \
    numpy==2.2.6 \
    pillow==11.3.0 \
    openslide-python==1.4.2 \
    openslide-bin==4.0.0.8 \
    matplotlib==3.10.6 \
    PyYAML==6.0.3
```

### Sistema Operacional

-   **Linux (Ubuntu/Debian):**

``` bash
sudo apt-get install openslide-tools libopenslide0
```

### Reinforcement Learning

``` bash
pip install stable-baselines3[extra]==2.7.0
```

------------------------------------------------------------------------

## 📂 Estrutura dos arquivos

    ├── wsi_env.py        # Definição do ambiente WSIObservationEnv
    ├── run_random.py     # Teste simples com política aleatória
    └── train_ppo.py      # Treino PPO minimalista

------------------------------------------------------------------------

## 🚀 Uso

### 1. Ajuste o caminho dos `.svs`

Preencha o arquivo de configuração `config.yaml`


### 2. Estruturas dos rótulos

Monte um CSV como:

``` csv
slide_path,label
/home/user/wsis/slide_001.svs,0
/home/user/wsis/slide_002.svs,1
/home/user/wsis/slide_003.svs,0
```

-   `slide_path`: nome do arquivo\
-   `label`: rótulo inteiro (0 = negativo, 1 = positivo)

### 3. Rodar episódios

``` bash
python run_random.py
```

Exemplo de saída:

    [Episódio 1] slide=slide_001.svs | steps=20 | reward=5.217
    [Episódio 2] slide=slide_002.svs | steps=20 | reward=4.932

### 4. Treinar com PPO (opcional)

``` bash
python train_ppo.py
```

Exemplo de saída:

    ------------------------------
    | time/steps | 10000         |
    | reward     | 6.12          |
    ------------------------------
    Recompensa do episódio (PPO): 6.48

```
tensorboard --logdir tb_logs
```

------------------------------------------------------------------------

## 🛠️ Extensões futuras

-   **VectorEnv**: paralelização em múltiplos WSIs para acelerar o
    treinamento.
-   **Features avançadas**: substituir `mean_RGB` por embeddings
    extraídos de um CNN pré-treinado.
