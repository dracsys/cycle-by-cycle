"""Carregamento de sinais a partir de arquivos .mat exportados do MATLAB.

O laboratório usa dois formatos de arquivo diferentes:

* **Formato "simples"**: uma única variável 2D (tempo x trials), por
  exemplo `Ch1_Vel3` num arquivo tipo `rato4.mat`. Cada coluna é uma corrida.
* **Formato "complexo"**: uma cell array do MATLAB (ex.: `LFPallAtrials`,
  `LFPallVtrials` em `LongLFPs.mat`), onde cada célula pode conter um único
  trial ou uma sub-matriz com vários sub-trials.

Ambos os formatos, quando salvos como .mat v7.3, são lidos com `h5py`
(`iter_trials_simple` / `iter_trials_complex`). Para arquivos .mat mais
antigos (v7 ou anterior), `h5py` não funciona — use `scipy.io.loadmat` /
`whosmat` manualmente, ou apenas `inspect_mat_file` para explorar as
variáveis disponíveis (ela tenta os dois formatos).

As duas funções `iter_trials_*` são geradores que produzem objetos `Trial`
(sinal + fs + id). O restante da pipeline (filtragem, bycycle, estatísticas)
não precisa saber qual dos dois formatos originou o trial — ver `batch.py`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator, Optional

import h5py
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Trial:
    """Um único sinal 1D pronto para ser processado pelo bycycle, com metadados de origem.

    `trial_id` continua existindo como um rótulo legível (ex.:
    "LFPallVtrials_L0_C2_Trial004"), mas as informações que ele codifica
    também ficam disponíveis já separadas em campos próprios, para que
    `core.py` possa gravá-las como colunas individuais no CSV final em vez
    de uma única string a ser reinterpretada depois.

    Os campos abaixo ficam `None` quando não se aplicam ao formato de onde
    o trial veio:

    * formato "simples" -> só `trial_num` é preenchido;
    * formato "complexo" -> `condicao`, `linha` e `coluna` são sempre
      preenchidos; `sub_trial` só quando a célula continha uma sub-matriz
      de vários sub-trials (fica `None` para célula com um trial único).
    """

    trial_id: str
    sig: np.ndarray
    fs: float
    trial_num: Optional[int] = None
    condicao: Optional[str] = None
    linha: Optional[int] = None
    coluna: Optional[int] = None
    sub_trial: Optional[int] = None


def inspect_mat_file(caminho_arquivo: str) -> None:
    """Imprime as variáveis disponíveis em um arquivo .mat, tentando h5py e scipy.io.

    Útil para descobrir o nome da variável/condição antes de escrever a
    chamada real de processamento — é uma ferramenta de exploração manual,
    não faz parte da análise em si.
    """
    try:
        with h5py.File(caminho_arquivo, "r") as f:
            logger.info("Arquivo (formato v7.3/HDF5): %s", caminho_arquivo)
            for key in f.keys():
                if key == "#refs#":
                    continue
                item = f[key]
                if isinstance(item, h5py.Dataset):
                    logger.info("  - %s: shape %s", key, item.shape)
                else:
                    logger.info("  - %s: grupo HDF5 (sem shape direto)", key)
        return
    except OSError:
        pass  # Não é HDF5 -- tenta o formato clássico do MATLAB abaixo.

    from scipy.io import whosmat

    logger.info("Arquivo (formato MATLAB clássico): %s", caminho_arquivo)
    for nome, shape, dtype in whosmat(caminho_arquivo):
        logger.info("  - %s: shape %s (%s)", nome, shape, dtype)


def _garantir_tempo_x_trials(matriz: np.ndarray) -> np.ndarray:
    """Garante orientação (tempo, trials): transpõe se a matriz vier deitada."""
    return matriz.T if matriz.shape[0] < matriz.shape[1] else matriz


def iter_trials_simple(
    caminho_arquivo: str,
    nome_variavel: str,
    fs: float,
) -> Iterator[Trial]:
    """Itera sobre os trials de um .mat no formato "simples" (matriz 2D, v7.3/HDF5).

    Parameters
    ----------
    caminho_arquivo : caminho do .mat.
    nome_variavel : nome da variável que contém a matriz (tempo x trials).
    fs : frequência de amostragem do sinal, em Hz (não fica salva no
        arquivo neste formato, então precisa ser informada manualmente).
    """
    with h5py.File(caminho_arquivo, "r") as f:
        dado_bruto = _garantir_tempo_x_trials(f[nome_variavel][()])
        n_trials = dado_bruto.shape[1]
        logger.info("Formato simples: %d trials encontrados em '%s'.", n_trials, nome_variavel)

        for trial_idx in range(n_trials):
            sig = dado_bruto[:, trial_idx].squeeze()
            yield Trial(
                trial_id=f"Trial_{trial_idx + 1:03d}",
                sig=sig,
                fs=fs,
                trial_num=trial_idx + 1,
            )


def iter_trials_complex(
    caminho_arquivo: str,
    condicao: str,
    fs_variable: str = "srate",
) -> Iterator[Trial]:
    """Itera sobre os trials de um .mat no formato "complexo" (cell array, v7.3/HDF5).

    Cada célula da matriz `condicao` pode conter um único trial (vetor 1D)
    ou uma sub-matriz com vários sub-trials; ambos os casos são resolvidos
    automaticamente.

    Parameters
    ----------
    caminho_arquivo : caminho do .mat.
    condicao : nome da cell array a processar, ex.: 'LFPallAtrials'.
    fs_variable : nome da variável escalar que guarda a frequência de
        amostragem dentro do arquivo (default: 'srate').

    Notes
    -----
    Em `LongLFPs.mat` (o arquivo real do laboratório), `condicao` é
    `'LFPallAtrials'` (estímulo Auditivo) ou `'LFPallVtrials'` (estímulo
    Visual) — cada uma é uma cell array 3x6, onde:

    * `linha` (0-2) é o **animal/rato** (3 sujeitos no experimento);
    * `coluna` (0-5) é a **área/eletrodo cerebral**, na ordem de `NewAreas`:
      lCA3, lDG, lCA1, rCA3, rDG, rCA1 (subcampos do hipocampo esquerdo e
      direito);
    * cada célula guarda uma matriz (amostras x trials) — 30000 amostras
      (30 s a 1000 Hz) por um número de trials que varia por animal (ver
      `GOODTRIALS_A`/`GOODTRIALS_V` no .mat); `sub_trial` é o número dessa
      corrida (1, 2, 3...) dentro da célula.

    Ou seja, uma linha do CSV com `condicao='LFPallAtrials', linha=1,
    coluna=2, sub_trial=45` é: animal #2, área lCA1, condição Auditiva,
    45ª corrida registrada para essa combinação.
    """
    with h5py.File(caminho_arquivo, "r") as f:
        fs = float(f[fs_variable][()][0, 0])
        matriz_celulas = f[condicao]
        n_linhas, n_colunas = matriz_celulas.shape
        logger.info(
            "Formato complexo: condição '%s' com matriz %dx%d de células (fs=%.1f Hz).",
            condicao, n_linhas, n_colunas, fs,
        )

        for i in range(n_linhas):
            for j in range(n_colunas):
                dado_real = f[matriz_celulas[i, j]][()]

                is_trial_unico = dado_real.ndim == 1 or (dado_real.ndim == 2 and min(dado_real.shape) == 1)
                if is_trial_unico:
                    yield Trial(
                        trial_id=f"{condicao}_L{i}_C{j}",
                        sig=dado_real.squeeze(),
                        fs=fs,
                        condicao=condicao,
                        linha=i,
                        coluna=j,
                    )
                    continue

                is_transposed = dado_real.shape[0] < dado_real.shape[1]
                n_subtrials = dado_real.shape[0] if is_transposed else dado_real.shape[1]
                for sub_idx in range(n_subtrials):
                    sig = (dado_real[sub_idx, :] if is_transposed else dado_real[:, sub_idx]).squeeze()
                    yield Trial(
                        trial_id=f"{condicao}_L{i}_C{j}_Trial{sub_idx + 1:03d}",
                        sig=sig,
                        fs=fs,
                        condicao=condicao,
                        linha=i,
                        coluna=j,
                        sub_trial=sub_idx + 1,
                    )
