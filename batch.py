"""Processamento em lote: roda a análise ciclo-a-ciclo sobre vários trials.

Estas funções consomem um iterável de `Trial` (ver `io_mat.py`) e devolvem dois DataFrames:

* `df_all_cycles`: um ciclo por linha, todos os trials concatenados.
* `df_summary`: uma linha por trial, com as métricas macro por fase.
"""

from __future__ import annotations

import logging
from typing import Iterable, Tuple

import pandas as pd

from config import DEFAULT_PHASES, DEFAULT_THRESHOLDS, THETA_BAND_HZ, BycycleThresholds, ExperimentPhases
from core import analisar_ciclos_trial, extrair_resumo_trial
from io_mat import Trial

logger = logging.getLogger(__name__)


def process_trials(
    trials: Iterable[Trial],
    freq_band=THETA_BAND_HZ,
    thresholds: BycycleThresholds = DEFAULT_THRESHOLDS,
    phases: ExperimentPhases = DEFAULT_PHASES,
    log_every: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Roda `analisar_ciclos_trial` + `extrair_resumo_trial` para cada trial.

    Parameters
    ----------
    trials : iterável de `Trial` (tipicamente `iter_trials_simple` ou
        `iter_trials_complex`, de `io_mat.py`).
    freq_band, thresholds, phases : parâmetros repassados à análise de cada
        trial — ver `core.analisar_ciclos_trial`.
    log_every : intervalo (em número de trials) para mensagens de progresso.

    Returns
    -------
    df_all_cycles : DataFrame com um ciclo por linha (todos os trials).
    df_summary : DataFrame com uma linha por trial (métricas por fase).

    Notes
    -----
    Trials que falham na análise (ex.: sinal curto demais, erro do bycycle)
    são pulados e reportados no log, sem interromper o restante do lote.
    """
    lista_df_ciclos = []
    lista_resumos = []
    n_processados = 0
    n_falhas = 0

    for trial in trials:
        try:
            df_trial = analisar_ciclos_trial(trial, freq_band, thresholds, phases)
            resumo = extrair_resumo_trial(df_trial, trial, phases)
        except Exception:
            n_falhas += 1
            logger.exception("Falha ao processar o trial '%s' — pulando.", trial.trial_id)
            continue

        lista_df_ciclos.append(df_trial)
        lista_resumos.append(resumo)
        n_processados += 1

        if n_processados % log_every == 0:
            logger.info("Processados %d trials...", n_processados)

    if not lista_df_ciclos:
        raise RuntimeError("Nenhum trial foi processado com sucesso.")

    logger.info("Concluído: %d trials processados, %d falharam.", n_processados, n_falhas)

    df_all_cycles = pd.concat(lista_df_ciclos, ignore_index=True)
    df_summary = pd.DataFrame(lista_resumos)
    return df_all_cycles, df_summary


def save_results(
    df_cycles: pd.DataFrame,
    df_summary: pd.DataFrame,
    cycles_path: str,
    summary_path: str,
) -> None:
    """Salva os dois DataFrames de saída como CSV (Excel, R, SPSS, etc.)."""
    df_cycles.to_csv(cycles_path, index=False)
    df_summary.to_csv(summary_path, index=False)
    logger.info("Salvo: %s", cycles_path)
    logger.info("Salvo: %s", summary_path)