# 🧬 NAVI - Navigation for Attention-based Visual Insights

Este projeto implementa um ambiente para interação com **Whole-Slide Images**.\
A ideia é simular um agente que navega sobre um WSI, escolhendo **tiles
(regiões)** para analisar em profundidade, inspirado em trabalhos como
[**RLogist**](https://doi.org/10.48550/arXiv.2212.01737).

------------------------------------------------------------------------

## ✨ Funcionalidades

-   **Compatível com [Gymnasium](https://gymnasium.farama.org/)**
    -   `reset()` retorna `(obs, info)`
    -   `step()` retorna `(obs, reward, terminated, truncated, info)`.

-   **Leitura de WSI via
    [TIA Toolbox](https://tia-toolbox.readthedocs.io/en/latest/)**.

-   **Leitura de Zeiss CZI via
    [aicspylibczi](https://github.com/AllenCellModeling/aicspylibczi)**.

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
pip install -r requirements.txt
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

## 🚀 Uso

### 1. Ajuste o caminho das imagens

Preencha o arquivo de configuração `configs/default.yaml`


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
pip install -e .
python scripts/run_random.py
```

``` bash
PYTHONPATH=src python scripts/run_random.py
```

Exemplo de saída:

    [Episódio 1] slide=slide_001.svs | steps=20 | reward=5.217
    [Episódio 2] slide=slide_002.svs | steps=20 | reward=4.932


### 4. Treinar com PPO (opcional)

``` bash
python scripts/train_ppo.py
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
