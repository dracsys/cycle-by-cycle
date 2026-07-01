# Cycle-by-Cycle — Análise de Ritmo Theta em LFP (Esteira)

Reescrita do notebook `cycle_by_cycle.ipynb` como scripts `.py` organizados
por responsabilidade, para rodar fora do Colab/Jupyter e ser mais compreensível e amplamente utilizável
por qualquer pesquisador.

## Estrutura

| Arquivo       | Responsabilidade                                                        |
|---------------|--------------------------------------------------------------------------|
| `config.py`   | Parâmetros do algoritmo (thresholds do bycycle) e do protocolo (fases). |
| `simulate.py` | Sinais simulados para demonstração/ensino (não usa dados reais).       |
| `core.py`     | Filtragem + ajuste do bycycle + enriquecimento do DataFrame de ciclos. |
| `io_mat.py`   | Leitura de `.mat` (formato "simples" e formato cell array/"complexo"). |
| `batch.py`    | Processamento em lote de vários trials + exportação para CSV.          |
| `viz.py`      | Gráficos de segmentação de ciclos.                                      |
| `stats.py`    | Estatísticas: burst vs. não-burst e densidade de burst por fase.       |
| `pipeline.py` | Ponto de entrada (CLI) que liga tudo.                                   |

## Instalação

```bash
pip install -r requirements.txt
```

> **Nota:** `pandas` é fixado em `<3` porque o `bycycle` 1.2.0 quebra com o
> Copy-on-Write que passou a ser padrão no pandas 3.0 (`ValueError:
> assignment destination is read-only` ao detectar bursts). Se uma versão
> futura do bycycle corrigir isso, o pin pode ser removido.

## Uso

Rode a partir desta pasta (ou adicione-a ao `PYTHONPATH`):

```bash
# Demonstração com sinal simulado (não precisa de arquivo .mat)
python pipeline.py demo

# Explorar as variáveis de um .mat antes de processar
python pipeline.py inspect caminho/para/arquivo.mat

# Processar um .mat "simples" (uma matriz tempo x trials, ex.: rato4.mat)
python pipeline.py simple rato4.mat --variable Ch1_Vel3 --fs 1000

# Visualizar apenas um trial específico em vez de processar tudo
python pipeline.py simple rato4.mat --variable Ch1_Vel3 --fs 1000 --plot-trial 14

# Processar um .mat "complexo" (cell array, ex.: LongLFPs.mat)
python pipeline.py complex LongLFPs.mat --condition LFPallVtrials
```

Cada subcomando de processamento em lote (`simple`/`complex`) gera dois
CSVs: um com todos os ciclos detectados (`--cycles-output`) e outro com o
resumo por trial (`--summary-output`).

Além da coluna `trial_id` (rótulo legível, ex.:
`LFPallVtrials_L0_C2_Trial004`), os dois CSVs trazem as informações que
esse rótulo codifica já separadas em colunas próprias, para facilitar
filtros/agrupamentos sem precisar reinterpretar a string:

| Coluna       | Tipo    | Preenchida quando...                                      |
|--------------|---------|------------------------------------------------------------|
| `trial_num`  | numérico| formato simples: número sequencial do trial                |
| `condicao`   | texto   | formato complexo: nome da cell array (ex.: `LFPallVtrials`) |
| `linha`      | numérico| formato complexo: linha da célula na matriz                |
| `coluna`     | numérico| formato complexo: coluna da célula na matriz                |
| `sub_trial`  | numérico| formato complexo: só quando a célula tinha sub-matriz       |

Colunas que não se aplicam ao formato de origem do trial ficam em branco
(`NaN`) — por exemplo, um trial do formato simples não tem
`condicao`/`linha`/`coluna`.