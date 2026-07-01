"""Estatísticas descritivas: burst vs. não-burst, e densidade de burst por fase.

Cada análise é dividida em duas partes:

* `compute_*`: só calcula, devolve estruturas de dados (dataclass/dict) e
  não desenha nem imprime nada — fácil de testar e de reaproveitar em
  outros scripts.
* `plot_*` / `print_*`: consome o resultado de `compute_*` e mostra.

Essa separação foi a principal limpeza feita aqui: no notebook original,
cálculo, print e plot estavam todos misturados dentro da mesma função,
duplicada uma vez para cada formato de arquivo (`_complexo`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DEFAULT_PHASES, ExperimentPhases

logger = logging.getLogger(__name__)


@dataclass
class BurstComparison:
    """Resultado da comparação burst vs. não-burst durante a fase de corrida."""

    amp_burst: np.ndarray
    amp_nao_burst: np.ndarray
    dur_burst_ms: np.ndarray
    dur_nao_burst_ms: np.ndarray
    n_total: int


def compute_burst_vs_nonburst(
    df_features: pd.DataFrame,
    fs: float,
    phases: ExperimentPhases = DEFAULT_PHASES,
) -> Optional[BurstComparison]:
    """Compara amplitude e duração dos ciclos em burst vs. não-burst, na fase de corrida.

    Returns
    -------
    Um `BurstComparison`, ou `None` se não houver ciclos suficientes de um
    dos dois grupos para comparar (situação esperada em trials curtos ou
    sem oscilação — registrada via log, não como exceção).
    """
    amostra_inicio = phases.t_start_run * fs
    amostra_fim = phases.t_stop_run * fs

    df_corrida = df_features[
        (df_features["sample_peak"] >= amostra_inicio) & (df_features["sample_peak"] <= amostra_fim)
    ]
    bursts = df_corrida[df_corrida["is_burst"]]
    nao_bursts = df_corrida[~df_corrida["is_burst"]]

    if len(bursts) == 0 or len(nao_bursts) == 0:
        logger.warning("Ciclos insuficientes de um dos grupos (burst/não-burst) para comparar.")
        return None

    return BurstComparison(
        amp_burst=bursts["volt_amp"].values,
        amp_nao_burst=nao_bursts["volt_amp"].values,
        dur_burst_ms=(bursts["period"].values / fs) * 1000,
        dur_nao_burst_ms=(nao_bursts["period"].values / fs) * 1000,
        n_total=len(df_corrida),
    )


def plot_burst_vs_nonburst(comparison: BurstComparison, title: str = "Comparação de Ciclos na Fase de Corrida") -> None:
    """Desenha os boxplots de amplitude e duração para burst vs. não-burst."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    bplot1 = ax1.boxplot([comparison.amp_burst, comparison.amp_nao_burst],
                         tick_labels=["Burst", "Não Burst"], patch_artist=True)
    ax1.set_title("A. Amplitude do Ciclo")
    ax1.set_ylabel(r"Amplitude ($\mu$V)")
    ax1.grid(True, alpha=0.3, axis="y")

    bplot2 = ax2.boxplot([comparison.dur_burst_ms, comparison.dur_nao_burst_ms],
                         tick_labels=["Burst", "Não Burst"], patch_artist=True)
    ax2.set_title("B. Duração do Ciclo (Período)")
    ax2.set_ylabel("Duração (ms)")
    ax2.grid(True, alpha=0.3, axis="y")

    cores = ["#2ca02c", "#7f7f7f"]
    for bplot in (bplot1, bplot2):
        for patch, color in zip(bplot["boxes"], cores):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for median in bplot["medians"]:
            median.set(color="black", linewidth=2)

    plt.tight_layout()
    plt.show()


def print_burst_vs_nonburst(comparison: BurstComparison, phases: ExperimentPhases = DEFAULT_PHASES) -> None:
    """Imprime um resumo textual da comparação (útil em scripts sem interface gráfica)."""
    n_burst, n_nao_burst = len(comparison.amp_burst), len(comparison.amp_nao_burst)
    print("\n" + "=" * 50)
    print(f"ESTATÍSTICAS DA CORRIDA ({phases.t_start_run}s a {phases.t_stop_run}s)")
    print("=" * 50)
    print(f"Total de ciclos analisados: {comparison.n_total}")
    print(f" - Ciclos em Burst:      {n_burst} ({n_burst / comparison.n_total * 100:.1f}%)")
    print(f" - Ciclos Não-Burst:     {n_nao_burst} ({n_nao_burst / comparison.n_total * 100:.1f}%)")
    print("-" * 50)
    print("AMPLITUDE MÉDIA:")
    print(f" - Burst:      {comparison.amp_burst.mean():.2f} uV")
    print(f" - Não-Burst:  {comparison.amp_nao_burst.mean():.2f} uV")
    print("-" * 50)
    print("DURAÇÃO MÉDIA (Período):")
    print(f" - Burst:      {comparison.dur_burst_ms.mean():.2f} ms (~{1000 / comparison.dur_burst_ms.mean():.1f} Hz)")
    print(f" - Não-Burst:  {comparison.dur_nao_burst_ms.mean():.2f} ms (~{1000 / comparison.dur_nao_burst_ms.mean():.1f} Hz)")
    print("=" * 50 + "\n")


def compute_phase_quantification(
    df_features: pd.DataFrame,
    fs: float,
    phases: ExperimentPhases = DEFAULT_PHASES,
) -> Dict[str, dict]:
    """Quantifica número de ciclos, duração média e densidade de bursts por fase.

    Returns
    -------
    Dict mapeando cada fase ('Repouso Pré', 'Corrida', 'Repouso Pós') a um
    dict com `n_ciclos`, `duracao_media_ms`, `tempo_total_s`, `ocupacao_pct`.
    """
    df = df_features.copy()
    amostra_inicio_corrida = phases.t_start_run * fs
    amostra_fim_corrida = phases.t_stop_run * fs

    condicoes = [
        df["sample_peak"] < amostra_inicio_corrida,
        (df["sample_peak"] >= amostra_inicio_corrida) & (df["sample_peak"] < amostra_fim_corrida),
        df["sample_peak"] >= amostra_fim_corrida,
    ]
    nomes_fase = ["Repouso Pré", "Corrida", "Repouso Pós"]
    df["fase"] = np.select(condicoes, nomes_fase, default="Desconhecido")

    df_burst = df[df["is_burst"]]
    duracoes_fase = {"Repouso Pré": phases.t_pre, "Corrida": phases.t_run, "Repouso Pós": phases.t_post}

    resultados = {}
    for fase in nomes_fase:
        df_fase = df_burst[df_burst["fase"] == fase]
        n_ciclos = len(df_fase)

        duracao_media_ms = (df_fase["period"].mean() / fs * 1000) if n_ciclos > 0 else 0.0
        tempo_total_s = (df_fase["period"].sum() / fs) if n_ciclos > 0 else 0.0
        tempo_fase_s = duracoes_fase[fase]

        resultados[fase] = {
            "n_ciclos": n_ciclos,
            "duracao_media_ms": duracao_media_ms,
            "tempo_total_s": tempo_total_s,
            "ocupacao_pct": (tempo_total_s / tempo_fase_s) * 100,
        }

    return resultados


def print_phase_quantification(resultados: Dict[str, dict]) -> None:
    """Imprime a quantificação de bursts por fase em formato de relatório."""
    print("\n" + "=" * 60)
    print("QUANTIFICAÇÃO DE BURSTS POR FASE")
    print("=" * 60)
    for fase, r in resultados.items():
        print(f"[{fase.upper()}]")
        print(f" - Número de ciclos em Burst: {r['n_ciclos']} ciclos")
        print(f" - Duração média do ciclo:    {r['duracao_media_ms']:.1f} ms")
        print(f" - Tempo total do Burst:      {r['tempo_total_s']:.2f} segundos")
        print(f" - Densidade (% do tempo):    {r['ocupacao_pct']:.1f}% do tempo nesta fase")
        print("-" * 60)


def plot_phase_quantification(resultados: Dict[str, dict], title: str = "Dinâmica do Ritmo (Bursts): Repouso vs Corrida") -> None:
    """Desenha os gráficos de barra (nº de ciclos e densidade temporal) por fase."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    nomes = list(resultados.keys())
    n_ciclos_list = [resultados[f]["n_ciclos"] for f in nomes]
    ocupacao_list = [resultados[f]["ocupacao_pct"] for f in nomes]
    cores = ["#1f77b4", "#ff7f0e", "#1f77b4"]

    bars1 = ax1.bar(nomes, n_ciclos_list, color=cores, alpha=0.8, edgecolor="black")
    ax1.set_title("A. Total de Ciclos (Burst)")
    ax1.set_ylabel("Número de Ciclos")
    ax1.grid(True, alpha=0.3, axis="y", linestyle="--")

    bars2 = ax2.bar(nomes, ocupacao_list, color=cores, alpha=0.8, edgecolor="black")
    ax2.set_title("B. Densidade Temporal (% de ocupação)")
    ax2.set_ylabel("% do tempo da fase em Burst")
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3, axis="y", linestyle="--")

    max_ciclos = max(n_ciclos_list) if max(n_ciclos_list) > 0 else 1
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, yval + max_ciclos * 0.02,
                  int(yval), ha="center", va="bottom", fontweight="bold")

    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, yval + 2,
                  f"{yval:.1f}%", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.show()
