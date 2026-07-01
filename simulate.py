"""Geração de sinais simulados para fins de demonstração e ensino.

Estas funções não fazem parte da análise de dados reais — servem para
qualquer pessoa do laboratório rodar a pipeline sem precisar de um arquivo
.mat, e visualizar o que o bycycle está fazendo antes de aplicar em dados
de verdade. Usam `neurodsp.sim` para criar oscilações intermitentes
("bursty") somadas a ruído 1/f, imitando um LFP real.
"""

from __future__ import annotations

import numpy as np
from neurodsp.sim import sim_combined

from config import DEMO_SAMPLING_RATE_HZ


def simulate_bursty_oscillation(
    n_seconds: float,
    fs: float = DEMO_SAMPLING_RATE_HZ,
    freq: float = 10,
    enter_burst: float = 0.2,
    leave_burst: float = 0.2,
    variances: tuple = (5, 1),
) -> np.ndarray:
    """Simula uma oscilação intermitente (bursty) somada a ruído 1/f.

    `enter_burst`/`leave_burst` controlam a probabilidade de a oscilação
    começar/terminar a cada ciclo — valores maiores geram bursts mais curtos
    e frequentes.
    """
    components = {
        "sim_bursty_oscillation": {"freq": freq, "enter_burst": enter_burst, "leave_burst": leave_burst},
        "sim_powerlaw": {"f_range": (2, None)},
    }
    return sim_combined(n_seconds, fs, components=components, component_variances=variances)


def simulate_running_protocol(
    fs: float = DEMO_SAMPLING_RATE_HZ,
    t_pre: float = 5,
    t_run: float = 20,
    t_post: float = 5,
    freq: float = 8,
) -> np.ndarray:
    """Simula um protocolo repouso -> corrida -> repouso.

    Usado como substituto quando o .mat real não está disponível (ex.: para
    demonstrar a pipeline em outro computador). Repouso = ruído 1/f puro;
    corrida = oscilação bursty + ruído 1/f.
    """
    repouso_pre = sim_combined(t_pre, fs, {"sim_powerlaw": {"f_range": (2, None)}}, (1,))
    corrida = sim_combined(
        t_run, fs,
        {"sim_bursty_oscillation": {"freq": freq}, "sim_powerlaw": {"f_range": (2, None)}},
        (5, 1),
    )
    repouso_pos = sim_combined(t_post, fs, {"sim_powerlaw": {"f_range": (2, None)}}, (1,))
    return np.concatenate([repouso_pre, corrida, repouso_pos])
