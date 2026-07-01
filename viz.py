"""Funções de visualização da segmentação ciclo-a-ciclo.

Todas as funções aqui recebem um objeto `Bycycle` já ajustado (`bm`) e
apenas desenham — nenhuma delas roda o algoritmo ou carrega dados. Isso
mantém a lógica de análise (`core.py`, `io_mat.py`) e a lógica de plotagem
completamente desacopladas, então dá para testar/reaproveitar uma sem a
outra.
"""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from bycycle import Bycycle

from config import DEFAULT_PHASES, ExperimentPhases

_COLOR_BOUNDARY = "#1f77b4"
_COLOR_BURST = "green"


def _ciclos_burst(df, times, starts, ends):
    """Retorna os intervalos (início, fim) em segundos dos ciclos marcados como burst."""
    burst_idx = df.index[df["is_burst"]].tolist()
    if not burst_idx:
        return []
    return list(zip(times[starts[burst_idx]], times[ends[burst_idx]]))


def plot_cycle_boundaries(
    bm: Bycycle,
    xlim: Optional[Tuple[float, float]] = None,
    title: str = "Segmentação de ciclos",
) -> None:
    """Plota o sinal e marca os limites (vale-a-vale) de cada ciclo detectado.

    Versão de painel único, útil para uma primeira inspeção rápida do sinal
    bruto (sem comparação com o sinal filtrado).
    """
    df = bm.df_features
    sig = bm.sig
    times = np.arange(len(sig)) / bm.fs

    starts = df["sample_last_trough"].values.astype(int)
    ends = df["sample_next_trough"].values.astype(int)

    plt.figure(figsize=(15, 4))
    plt.plot(times, sig, color="black", alpha=0.6, lw=1.5, label="Sinal Bruto")
    plt.vlines(times[starts], ymin=sig.min(), ymax=sig.max(),
               colors=_COLOR_BOUNDARY, linestyles="--", alpha=0.5, lw=1, label="Limites do Ciclo (Vales)")

    for start, end in _ciclos_burst(df, times, starts, ends):
        plt.axvspan(start, end, color=_COLOR_BURST, alpha=0.1, lw=0)

    plt.plot(times[starts], sig[starts], "bo", markersize=4, label="Início/Fim (Vale)")
    plt.xlim(xlim if xlim else (0, times[-1]))
    plt.title(title)
    plt.xlabel("Tempo (s)")
    plt.ylabel("Voltagem")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_cycle_segmentation(
    bm: Bycycle,
    sig_raw: np.ndarray,
    sig_low: np.ndarray,
    lowpass_hz: float,
    xlim: Optional[Tuple[float, float]] = None,
    titles: Tuple[str, str] = ("Sinal original segmentado", "Sinal filtrado (base da detecção)"),
) -> None:
    """Compara o sinal bruto com o sinal filtrado, marcando ciclos, picos e bursts.

    Dois painéis compartilhando o eixo X: o de cima mostra o sinal como
    adquirido, o de baixo mostra o sinal pré-processado que efetivamente
    alimenta o bycycle (com os marcadores de pico/vale sobrepostos).
    """
    df = bm.df_features
    times = np.arange(len(sig_raw)) / bm.fs

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True, constrained_layout=True)

    ax1.plot(times, sig_raw, color="black", alpha=0.6, lw=1, label="Sinal Bruto")
    ax1.set_ylabel("Amplitude (uV)")
    ax1.set_title(titles[0])
    ax1.grid(True, alpha=0.2)

    ax2.plot(times, sig_low, color="#333333", lw=2, label=f"Filtrado (Lowpass {lowpass_hz} Hz)")
    ax2.set_ylabel("Amplitude (uV)")
    ax2.set_title(titles[1])
    ax2.set_xlabel("Tempo (s)")
    ax2.grid(True, alpha=0.2)

    starts = df["sample_last_trough"].values.astype(int)
    ends = df["sample_next_trough"].values.astype(int)
    peaks = df["sample_peak"].values.astype(int)

    for ax, current_sig in zip([ax1, ax2], [sig_raw, sig_low]):
        ax.vlines(times[starts], ymin=current_sig.min(), ymax=current_sig.max(),
                  colors=_COLOR_BOUNDARY, linestyles="--", alpha=0.5, lw=1, label="Limites (Vales)")
        for start, end in _ciclos_burst(df, times, starts, ends):
            ax.axvspan(start, end, color=_COLOR_BURST, alpha=0.1, lw=0)

    ax2.plot(times[peaks], sig_low[peaks], "go", markersize=5, zorder=5, label="Picos")
    ax2.plot(times[starts], sig_low[starts], "bo", markersize=5, zorder=5, label="Vales")

    for ax in (ax1, ax2):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right")

    if xlim:
        ax1.set_xlim(xlim)
    plt.show()


def plot_trial_with_phases(
    bm: Bycycle,
    sig_raw: np.ndarray,
    sig_low: np.ndarray,
    fs: float,
    phases: ExperimentPhases = DEFAULT_PHASES,
    trial_label: str = "",
    freq_band_label: str = "",
) -> None:
    """Plota um trial completo com o contexto comportamental (repouso/corrida) sobreposto.

    Substitui as antigas `plot_run_analysis` e `visualizar_trial_complexo` do
    notebook original, que eram praticamente idênticas: a única diferença
    real entre as duas era a origem do dado (arquivo simples vs. cell
    array), o que já foi resolvido antes de chegar aqui (ver `io_mat.py`).
    """
    df = bm.df_features
    times = np.arange(len(sig_raw)) / fs

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True, constrained_layout=True)

    ax1.plot(times, sig_raw, "k", alpha=0.5, lw=0.8, label="Sinal Bruto")
    ax1.set_title(f"Sinal Original {trial_label}".strip())
    ax1.set_ylabel(r"Amplitude ($\mu$V)")

    ax2.plot(times, sig_low, "#333333", lw=1.5, label="Sinal filtrado")
    ax2.set_title(f"Segmentação de Ciclos e Detecção de Bursts {freq_band_label}".strip())
    ax2.set_ylabel(r"Amplitude ($\mu$V)")
    ax2.set_xlabel("Tempo (s)")

    for ax in (ax1, ax2):
        ax.axvspan(0, phases.t_start_run, color="blue", alpha=0.05, label="Repouso (Pré)")
        ax.axvspan(phases.t_start_run, phases.t_stop_run, color="orange", alpha=0.05, label="Corrida")
        ax.axvspan(phases.t_stop_run, phases.t_total, color="blue", alpha=0.05, label="Repouso (Pós)")
        ax.axvline(phases.t_start_run, color="k", linestyle=":", alpha=0.5)
        ax.axvline(phases.t_stop_run, color="k", linestyle=":", alpha=0.5)

    starts = df["sample_last_trough"].values.astype(int)
    peaks = df["sample_peak"].values.astype(int)
    ends = df["sample_next_trough"].values.astype(int)

    ax2.vlines(times[starts], sig_low.min(), sig_low.max(), colors=_COLOR_BOUNDARY, linestyles="--", alpha=0.3, lw=0.8)

    burst_spans = _ciclos_burst(df, times, starts, ends)
    for idx, (start, end) in enumerate(burst_spans):
        ax2.axvspan(start, end, color=_COLOR_BURST, alpha=0.4, lw=0, label="Burst Detectado" if idx == 0 else None)

    ax2.plot(times[peaks], sig_low[peaks], "go", ms=3, zorder=5)
    ax2.plot(times[starts], sig_low[starts], "bo", ms=3, zorder=5)

    for ax in (ax1, ax2):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right")

    plt.xlim(0, phases.t_total)
    plt.show()
