"""Ponto de entrada em linha de comando da pipeline de análise ciclo-a-ciclo.

Substitui o notebook `cycle_by_cycle.ipynb`: mesma análise (filtro
passa-baixa -> bycycle -> classificação de bursts -> estatísticas por fase),
agora como uma aplicação de linha de comando organizada em módulos
(`config`, `simulate`, `core`, `io_mat`, `batch`, `viz`, `stats`).

Uso típico (rodar a partir desta pasta):

    # 1) Demonstração com sinal simulado (não precisa de nenhum arquivo).
    python pipeline.py demo

    # 2) Explorar as variáveis de um .mat antes de processar.
    python pipeline.py inspect caminho/para/arquivo.mat

    # 3) Processar um arquivo "simples" (uma matriz tempo x trials).
    python pipeline.py simple rato4.mat --variable Ch1_Vel3 --fs 1000

    # 4) Visualizar um trial específico em vez de processar tudo.
    python pipeline.py simple rato4.mat --variable Ch1_Vel3 --fs 1000 --plot-trial 14

    # 5) Processar um arquivo "complexo" (cell array do MATLAB).
    python pipeline.py complex LongLFPs.mat --condition LFPallVtrials

Cada subcomando de processamento em lote gera dois CSVs (ver
`--cycles-output` / `--summary-output`): um com todos os ciclos detectados
e outro com o resumo por trial.
"""

from __future__ import annotations

import argparse
import logging
import sys

import stats
import viz
from batch import process_trials, save_results
from config import DEFAULT_PHASES, DEFAULT_THRESHOLDS, THETA_BAND_HZ, ExperimentPhases
from core import fit_bycycle, preprocess_signal
from io_mat import Trial, inspect_mat_file, iter_trials_complex, iter_trials_simple
from simulate import simulate_running_protocol

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def _run_demo() -> None:
    """Roda a demonstração completa com sinal simulado: fit + 3 estilos de gráfico + estatísticas."""
    logger.info("Gerando sinal simulado de demonstração...")
    fs = 1000
    sig_raw = simulate_running_protocol(fs=fs, freq=8)
    sig_low = preprocess_signal(sig_raw, fs)

    bm = fit_bycycle(sig_low, fs, THETA_BAND_HZ, DEFAULT_THRESHOLDS)

    viz.plot_cycle_boundaries(bm, xlim=(0, DEFAULT_PHASES.t_total), title="Demonstração: segmentação de ciclos")
    viz.plot_cycle_segmentation(bm, sig_raw, sig_low, lowpass_hz=30, xlim=(0, DEFAULT_PHASES.t_total))
    viz.plot_trial_with_phases(bm, sig_raw, sig_low, fs, DEFAULT_PHASES, trial_label="(Demo)")

    comparison = stats.compute_burst_vs_nonburst(bm.df_features, fs, DEFAULT_PHASES)
    if comparison:
        stats.print_burst_vs_nonburst(comparison, DEFAULT_PHASES)
        stats.plot_burst_vs_nonburst(comparison)

    quantificacao = stats.compute_phase_quantification(bm.df_features, fs, DEFAULT_PHASES)
    stats.print_phase_quantification(quantificacao)
    stats.plot_phase_quantification(quantificacao)


def _analyze_and_plot_trial(trial: Trial, phases: ExperimentPhases, freq_band) -> None:
    """Roda o bycycle em um trial isolado e mostra gráfico + estatísticas de burst."""
    sig_low = preprocess_signal(trial.sig, trial.fs)
    bm = fit_bycycle(sig_low, trial.fs, freq_band, DEFAULT_THRESHOLDS)
    viz.plot_trial_with_phases(bm, trial.sig, sig_low, trial.fs, phases, trial_label=trial.trial_id)

    comparison = stats.compute_burst_vs_nonburst(bm.df_features, trial.fs, phases)
    if comparison:
        stats.print_burst_vs_nonburst(comparison, phases)
        stats.plot_burst_vs_nonburst(comparison, title=f"Comparação de Ciclos: {trial.trial_id}")


def _run_simple(args: argparse.Namespace) -> None:
    trials = list(iter_trials_simple(args.file, args.variable, args.fs))

    if args.plot_trial is not None:
        _analyze_and_plot_trial(trials[args.plot_trial], DEFAULT_PHASES, THETA_BAND_HZ)
        return

    df_cycles, df_summary = process_trials(trials, THETA_BAND_HZ, DEFAULT_THRESHOLDS, DEFAULT_PHASES)
    save_results(df_cycles, df_summary, args.cycles_output, args.summary_output)


def _run_complex(args: argparse.Namespace) -> None:
    trials = list(iter_trials_complex(args.file, args.condition))

    if args.plot_trial is not None:
        _analyze_and_plot_trial(trials[args.plot_trial], DEFAULT_PHASES, THETA_BAND_HZ)
        return

    df_cycles, df_summary = process_trials(trials, THETA_BAND_HZ, DEFAULT_THRESHOLDS, DEFAULT_PHASES)
    save_results(df_cycles, df_summary, args.cycles_output, args.summary_output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Roda a demonstração com sinal simulado (não precisa de arquivo).")

    p_inspect = sub.add_parser("inspect", help="Lista as variáveis disponíveis em um .mat.")
    p_inspect.add_argument("file")

    p_simple = sub.add_parser("simple", help="Processa um .mat no formato simples (matriz tempo x trials).")
    p_simple.add_argument("file")
    p_simple.add_argument("--variable", required=True, help="Nome da variável com a matriz de sinais.")
    p_simple.add_argument("--fs", type=float, default=1000, help="Frequência de amostragem em Hz (default: 1000).")
    p_simple.add_argument("--cycles-output", default="resultados_ciclo_a_ciclo.csv")
    p_simple.add_argument("--summary-output", default="resultados_resumo_corridas.csv")
    p_simple.add_argument("--plot-trial", type=int, default=None,
                           help="Índice do trial para visualizar (em vez de processar tudo).")

    p_complex = sub.add_parser("complex", help="Processa um .mat no formato complexo (cell array).")
    p_complex.add_argument("file")
    p_complex.add_argument("--condition", required=True, help="Nome da cell array a processar, ex.: LFPallVtrials.")
    p_complex.add_argument("--cycles-output", default="resultados_ciclo_a_ciclo.csv")
    p_complex.add_argument("--summary-output", default="resultados_resumo_corridas.csv")
    p_complex.add_argument("--plot-trial", type=int, default=None,
                            help="Índice do trial para visualizar (em vez de processar tudo).")

    return parser


def _garantir_saida_utf8() -> None:
    """Reconfigura stdout/stderr para UTF-8.

    Consoles Windows costumam usar codepages legados (cp1252/cp850) que não
    representam todos os caracteres acentuados/gregos usados nas mensagens
    da pipeline, o que pode derrubar o processo com `UnicodeEncodeError`.
    `reconfigure` está disponível desde o Python 3.7 e evita esse crash em
    qualquer máquina do laboratório.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv=None) -> int:
    _garantir_saida_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        _run_demo()
    elif args.command == "inspect":
        inspect_mat_file(args.file)
    elif args.command == "simple":
        _run_simple(args)
    elif args.command == "complex":
        _run_complex(args)

    return 0


if __name__ == "__main__":
    sys.exit(main())
