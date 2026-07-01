"""Configurações centrais da pipeline de análise ciclo-a-ciclo (bycycle).

Reunir os parâmetros do experimento e do algoritmo em um único lugar evita
que cada função tenha "números mágicos" espalhados pelo código — para
ajustar a análise a um novo protocolo, mexa só aqui.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

# Frequência de amostragem usada nas simulações de demonstração (Hz).
DEMO_SAMPLING_RATE_HZ = 1000

# Filtro passa-baixa aplicado antes da detecção de ciclos: remove ruído de
# alta frequência que atrapalha a identificação de picos e vales.
LOWPASS_CUTOFF_HZ = 30
LOWPASS_FILTER_SECONDS = 0.2

# Bandas de frequência de interesse.
THETA_BAND_HZ: Tuple[float, float] = (5, 12)


@dataclass(frozen=True)
class BycycleThresholds:
    """Critérios de qualidade que o bycycle usa para aceitar um ciclo como "burst".

    Os valores default abaixo são os validados ao longo da análise deste
    experimento (esteira/corrida). Veja a documentação do bycycle para o
    significado de cada critério: https://bycycle-tools.github.io/bycycle/
    """

    amp_fraction: float = 0.3
    amp_consistency: float = 0.4
    period_consistency: float = 0.5
    monotonicity: float = 0.8
    min_n_cycles: int = 3

    def to_dict(self) -> Dict[str, float]:
        """Converte para o dict que a API do bycycle espera em `Bycycle(thresholds=...)`."""
        return {
            "amp_fraction": self.amp_fraction,
            "amp_consistency": self.amp_consistency,
            "period_consistency": self.period_consistency,
            "monotonicity": self.monotonicity,
            "min_n_cycles": self.min_n_cycles,
        }


DEFAULT_THRESHOLDS = BycycleThresholds()


@dataclass(frozen=True)
class ExperimentPhases:
    """Janela temporal do protocolo comportamental: repouso -> corrida -> repouso.

    Ajuste os três valores (em segundos) para descrever outros protocolos;
    o restante da pipeline (rótulos de fase, sombreado nos gráficos,
    estatísticas por fase) deriva automaticamente destes três números.
    """

    t_pre: float = 5.0
    t_run: float = 20.0
    t_post: float = 5.0

    @property
    def t_start_run(self) -> float:
        """Instante (s) em que a fase de corrida começa."""
        return self.t_pre

    @property
    def t_stop_run(self) -> float:
        """Instante (s) em que a fase de corrida termina."""
        return self.t_pre + self.t_run

    @property
    def t_total(self) -> float:
        """Duração total esperada do trial (s)."""
        return self.t_pre + self.t_run + self.t_post


DEFAULT_PHASES = ExperimentPhases()