"""Núcleo da análise ciclo-a-ciclo: filtragem, ajuste do bycycle e resumo estatístico.

Estas são as únicas funções que efetivamente chamam o bycycle. Tanto a
demonstração com sinal simulado quanto a análise de dados reais (qualquer
formato de .mat) passam por aqui — qualquer mudança de parâmetro do
algoritmo (filtro, banda de frequência, thresholds) só precisa ser feita
neste módulo.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from bycycle import Bycycle
from neurodsp.filt import filter_signal

from config import (
    DEFAULT_PHASES,
    DEFAULT_THRESHOLDS,
    LOWPASS_CUTOFF_HZ,
    LOWPASS_FILTER_SECONDS,
    THETA_BAND_HZ,
    BycycleThresholds,
    ExperimentPhases,
)
from io_mat import Trial

logger = logging.getLogger(__name__)


def preprocess_signal(
    sig: np.ndarray,
    fs: float,
    lowpass_hz: float = LOWPASS_CUTOFF_HZ,
    filter_seconds: float = LOWPASS_FILTER_SECONDS,
) -> np.ndarray:
    """Aplica o filtro passa-baixa que serve de base para a detecção de ciclos.

    O bycycle detecta picos e vales diretamente na forma de onda, então
    ruído de alta frequência sobreposto ao ritmo de interesse (theta, alpha,
    etc.) pode criar falsos picos/vales. Um passa-baixa suave resolve isso
    sem distorcer a fase do ritmo de interesse.
    """
    return filter_signal(sig, fs, "lowpass", lowpass_hz, n_seconds=filter_seconds, remove_edges=False)


def fit_bycycle(
    sig: np.ndarray,
    fs: float,
    freq_band=THETA_BAND_HZ,
    thresholds: BycycleThresholds = DEFAULT_THRESHOLDS,
) -> Bycycle:
    """Ajusta o modelo bycycle a um sinal já filtrado.

    Parameters
    ----------
    sig : sinal 1D (idealmente já filtrado — ver `preprocess_signal`).
    fs : frequência de amostragem em Hz.
    freq_band : faixa de frequência de interesse, ex.: (5, 12) para theta.
    thresholds : critérios de qualidade para classificar ciclos como burst.

    Returns
    -------
    bm : instância `Bycycle` já ajustada (`bm.df_features` tem os ciclos).
    """
    bm = Bycycle(thresholds=thresholds.to_dict())
    bm.fit(sig, fs, freq_band)
    return bm


def analisar_ciclos_trial(
    trial: Trial,
    freq_band=THETA_BAND_HZ,
    thresholds: BycycleThresholds = DEFAULT_THRESHOLDS,
    phases: ExperimentPhases = DEFAULT_PHASES,
) -> pd.DataFrame:
    """Roda o bycycle em um único trial e devolve o DataFrame de ciclos enriquecido.

    Além das colunas nativas do bycycle (amostras de pico/vale, amplitude,
    período...), adiciona:
      - `trial_id`: identificador legível do trial (ex.:
        "LFPallVtrials_L0_C2_Trial004"), para concatenar vários trials num
        único DataFrame sem perder a rastreabilidade;
      - as informações que esse identificador codifica, já separadas em
        colunas próprias e numéricas (`linha`, `coluna`, `sub_trial`,
        `trial_num`) mais a `condicao` (texto) — ver `Trial` em
        `io_mat.py`. Isso evita ter que reinterpretar a string `trial_id`
        mais tarde para filtrar/agrupar por corrida;
      - colunas de tempo em segundos e milissegundos (mais fáceis de ler
        do que "número da amostra");
      - `freq_hz`: frequência instantânea do ciclo;
      - `fase_exp`: rótulo comportamental (Repouso_Pre/Corrida/Repouso_Pos)
        derivado de `phases`.
    """
    sig_low = preprocess_signal(trial.sig, trial.fs)
    bm = fit_bycycle(sig_low, trial.fs, freq_band, thresholds)
    df = bm.df_features.copy()

    df.insert(0, "trial_id", trial.trial_id)
    df.insert(1, "condicao", trial.condicao)
    df.insert(2, "linha", trial.linha)
    df.insert(3, "coluna", trial.coluna)
    df.insert(4, "sub_trial", trial.sub_trial)
    df.insert(5, "trial_num", trial.trial_num)

    df["time_peak_s"] = df["sample_peak"] / trial.fs
    df["time_last_trough_s"] = df["sample_last_trough"] / trial.fs
    df["time_next_trough_s"] = df["sample_next_trough"] / trial.fs
    df["period_ms"] = (df["period"] / trial.fs) * 1000
    df["freq_hz"] = trial.fs / df["period"]

    conditions = [
        df["time_peak_s"] < phases.t_start_run,
        (df["time_peak_s"] >= phases.t_start_run) & (df["time_peak_s"] < phases.t_stop_run),
        df["time_peak_s"] >= phases.t_stop_run,
    ]
    df["fase_exp"] = np.select(conditions, ["Repouso_Pre", "Corrida", "Repouso_Pos"], default="Desconhecido")

    return df


def extrair_resumo_trial(
    df_ciclos: pd.DataFrame,
    trial: Trial,
    phases: ExperimentPhases = DEFAULT_PHASES,
) -> dict:
    """Resume o DataFrame de ciclos de um trial em métricas macro por fase.

    O resumo carrega os mesmos identificadores de `analisar_ciclos_trial`
    (`trial_id`, `condicao`, `linha`, `coluna`, `sub_trial`, `trial_num`),
    para que o CSV de resumo por trial possa ser filtrado ou cruzado com o
    CSV de ciclos usando as mesmas colunas.

    Para cada fase (Repouso_Pre, Corrida, Repouso_Pos), calcula: número de
    ciclos em burst, densidade temporal (% do tempo da fase ocupado por
    bursts), amplitude média e frequência média dos bursts.
    """
    resumo = {
        "trial_id": trial.trial_id,
        "condicao": trial.condicao,
        "linha": trial.linha,
        "coluna": trial.coluna,
        "sub_trial": trial.sub_trial,
        "trial_num": trial.trial_num,
    }
    duracoes = {
        "Repouso_Pre": phases.t_pre,
        "Corrida": phases.t_run,
        "Repouso_Pos": phases.t_post,
    }

    df_bursts = df_ciclos[df_ciclos["is_burst"]]

    for fase, t_fase in duracoes.items():
        bursts_fase = df_bursts[df_bursts["fase_exp"] == fase]
        n_ciclos = len(bursts_fase)
        tempo_total_burst_s = (bursts_fase["period_ms"].sum() / 1000) if n_ciclos > 0 else 0.0

        resumo[f"{fase}_densidade_pct"] = (tempo_total_burst_s / t_fase) * 100
        resumo[f"{fase}_n_ciclos"] = n_ciclos
        resumo[f"{fase}_amp_media_uV"] = bursts_fase["volt_amp"].mean() if n_ciclos > 0 else np.nan
        resumo[f"{fase}_freq_media_hz"] = bursts_fase["freq_hz"].mean() if n_ciclos > 0 else np.nan

    return resumo
