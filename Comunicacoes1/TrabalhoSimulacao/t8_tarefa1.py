"""Simulador da Tarefa 1 do Trabalho T8 (Comunicações I).

Implementa a geração de uma sequência binária aleatória com código de linha
polar (NRZ), formatação por pulso Root Raised Cosine (RRC) e amostragem a
fs = 4 * (Rb / 2) = 2 * Rb (2 amostras por símbolo/bit), além da verificação
contra as previsões teóricas (exemplo com sequência de bits configurável,
potência média, DEP via método de Welch e critério de Nyquist pós-filtro
casado).

Simulador / bibliotecas utilizadas:
- Simulador discreto em banda base desenvolvido em Python puro sobre a pilha
  científica NumPy + SciPy + Matplotlib (sem dependências externas pesadas).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


def _avaliar_rrc_sem_escala(t_sobre_ts: np.ndarray, alpha: float) -> np.ndarray:
    """Avalia a forma contínua adimensional sqrt(Ts) * p(t) do pulso RRC."""
    p0 = np.zeros_like(t_sobre_ts, dtype=float)
    for idx, x in enumerate(t_sobre_ts):
        if np.isclose(x, 0.0, atol=1e-12):
            p0[idx] = 1.0 - alpha + 4.0 * alpha / np.pi
        elif alpha > 0.0 and np.isclose(abs(x), 1.0 / (4.0 * alpha), atol=1e-12):
            # Limite removível da singularidade em t = +- Ts / (4 * alpha).
            p0[idx] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            numerador = np.sin(np.pi * x * (1.0 - alpha)) + (
                4.0 * alpha * x * np.cos(np.pi * x * (1.0 + alpha))
            )
            denominador = np.pi * x * (1.0 - (4.0 * alpha * x) ** 2)
            p0[idx] = numerador / denominador
    return p0


def parsear_sequencia_bits(texto: str) -> np.ndarray:
    """Converte uma string de dígitos grudados (ex: '1000') em vetor de bits."""
    limpo = texto.strip()
    if not limpo or any(ch not in ("0", "1") for ch in limpo):
        raise argparse.ArgumentTypeError(
            "A sequência de bits deve ser não vazia e conter apenas '0' e '1' (ex: 1000)."
        )
    return np.array([int(ch) for ch in limpo], dtype=int)


def gerar_pulso_rrc(
    alpha: float,
    sps: int,
    span_simbolos: int,
    normalizar_energia: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Gera a resposta impulsional discreta p[n] de um filtro Root Raised Cosine.

    Args:
        alpha: Fator de decaimento (roll-off) no intervalo [0, 1].
        sps: Amostras por símbolo (N_sps = fs / Rs).
        span_simbolos: Meia-largura do filtro em períodos de símbolo T_s.
            O filtro terá comprimento 2 * span_simbolos * sps + 1.
        normalizar_energia: Se True, normaliza ||p||_2 = 1 após o truncamento.
            Se False, aplica apenas a escala teórica 1/sqrt(sps).

    Returns:
        Tupla (n, p), onde n são os índices relativos ao centro e p são os
        coeficientes do filtro RRC.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha deve estar no intervalo [0, 1].")
    if sps < 2:
        raise ValueError("sps deve ser >= 2 para evitar aliasing em pulso RRC.")
    if span_simbolos < 1:
        raise ValueError("span_simbolos deve ser >= 1.")

    n = np.arange(-span_simbolos * sps, span_simbolos * sps + 1, dtype=int)
    p0 = _avaliar_rrc_sem_escala(n / float(sps), alpha=alpha)

    if normalizar_energia:
        p = p0 / np.linalg.norm(p0)
    else:
        p = p0 / np.sqrt(float(sps))

    return n, p


def codificar_polar(bits: np.ndarray, amplitude: float = 1.0) -> np.ndarray:
    """Mapeia bits {0, 1} para símbolos polares {-amplitude, +amplitude}."""
    bits_arr = np.asarray(bits, dtype=int)
    return (2.0 * bits_arr - 1.0) * amplitude


def transmitir_polar_rrc(
    bits: np.ndarray,
    pulso_rrc: np.ndarray,
    sps: int,
    amplitude: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Codifica bits em polar NRZ, faz upsampling e formata com pulso RRC.

    Returns:
        Tupla (simbolos, trem_impulsos, sinal_tx), onde sinal_tx é obtido por
        convolução completa ('full') com atraso de grupo igual a (len(pulso_rrc)-1)//2.
    """
    simbolos = codificar_polar(bits, amplitude=amplitude)
    trem_impulsos = np.zeros(len(simbolos) * sps, dtype=float)
    trem_impulsos[::sps] = simbolos
    sinal_tx = np.convolve(trem_impulsos, pulso_rrc, mode="full")
    return simbolos, trem_impulsos, sinal_tx


def dep_teorica_rrc(
    freqs: np.ndarray,
    rb: float,
    alpha: float,
    fs: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Calcula a DEP teórica bilateral comparável ao método de Welch (scaling='density').

    Para símbolos i.i.d. de energia média Eb = amplitude^2 e filtro discreto com
    energia unitária (||p||_2 = 1), a potência média por amostra é Eb / N_sps e a
    DEP em V^2/Hz vale (Eb / fs) * H_RC_norm(f), onde H_RC_norm(f) in [0, 1].
    """
    abs_f = np.abs(freqs)
    f1 = (1.0 - alpha) * rb / 2.0
    f2 = (1.0 + alpha) * rb / 2.0

    h_rc_norm = np.zeros_like(abs_f, dtype=float)
    h_rc_norm[abs_f <= f1] = 1.0

    if alpha > 0.0:
        transicao = (abs_f > f1) & (abs_f <= f2)
        h_rc_norm[transicao] = 0.5 * (
            1.0 + np.cos(np.pi * (abs_f[transicao] - f1) / (alpha * rb))
        )

    eb = amplitude ** 2
    return (eb / fs) * h_rc_norm


def largura_banda_percentual(
    freqs_positivas: np.ndarray,
    pxx_unilateral: np.ndarray,
    percentual: float,
) -> float:
    """Estima a largura de banda que contém `percentual` da potência total."""
    energia_acum = np.cumsum(pxx_unilateral)
    alvo = percentual * energia_acum[-1]
    idx = int(np.searchsorted(energia_acum, alvo))
    idx = min(idx, len(freqs_positivas) - 1)
    return float(freqs_positivas[idx])


def _plotar_exemplo_teorico(
    bits_exemplo: np.ndarray,
    simbolos: np.ndarray,
    sinal_tx: np.ndarray,
    rx_casado: np.ndarray,
    r_simbolos: np.ndarray,
    rb: float,
    alpha: float,
    amplitude: float,
    sps: int,
    span: int,
    salvar_figura: Path,
) -> None:
    """Gera o gráfico do exemplo teórico curto (sinal transmitido e pós-casado)."""
    fs = 4.0 * (rb / 2.0)
    ts = 1.0 / rb
    ta = 1.0 / fs
    k_bits = len(bits_exemplo)
    atraso_tx = span * sps
    atraso_total = 2 * atraso_tx

    n_tx = np.arange(-atraso_tx, len(sinal_tx) - atraso_tx)
    t_tx_ms = n_tx * ta * 1e3

    # Envoltória contínua exata do pulso RRC truncado em +-span*Ts.
    t_denso_ts = np.linspace(-span, k_bits - 0.5 + span, 600)
    s_continuo = np.zeros_like(t_denso_ts)
    for k, ak in enumerate(simbolos):
        desloc = t_denso_ts - float(k)
        dentro = np.abs(desloc) <= float(span) + 1e-12
        s_continuo[dentro] += (
            ak * _avaliar_rrc_sem_escala(desloc[dentro], alpha=alpha) / np.sqrt(float(sps))
        )

    bits_str = "".join(str(b) for b in bits_exemplo)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(
        f"T8 Tarefa 1 — Exemplo Teórico (b = {bits_str}, Rb={rb:.0f} bps, α={alpha:.2f}, fs={fs:.0f} Hz)",
        fontsize=12,
        fontweight="bold",
    )

    ax = axs[0]
    ax.plot(t_denso_ts * ts * 1e3, s_continuo, "C0-", alpha=0.65, label="Envoltória RRC contínua")
    ax.plot(t_tx_ms, sinal_tx, "C0o", markersize=5, label="Amostras s[n] (fs = 2 Rb)")
    ax.stem(
        np.arange(k_bits) * ts * 1e3,
        simbolos,
        linefmt="C3:",
        markerfmt="C3s",
        basefmt=" ",
        label="Símbolos polares a_k",
    )
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_title(f"Sinal Transmitido (b = {bits_str})")
    ax.set_xlabel("Tempo (ms)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axs[1]
    n_rx = np.arange(-atraso_total, len(rx_casado) - atraso_total)
    ax.plot(n_rx / float(sps) * ts * 1e3, rx_casado, "C1--", alpha=0.8, label="Saída r[n] (pós-casado)")
    ax.stem(
        np.arange(k_bits) * ts * 1e3,
        r_simbolos,
        linefmt="C2-",
        markerfmt="C2o",
        basefmt=" ",
        label="Amostras r[2k] (decisão)",
    )
    ax.axhline(+amplitude, color="C3", linestyle=":", linewidth=1.0, label="Níveis ideais ±A")
    ax.axhline(-amplitude, color="C3", linestyle=":", linewidth=1.0)
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_xlim(-ts * 1e3, k_bits * ts * 1e3)
    ax.set_title("Saída do Filtro Casado Ideal")
    ax.set_xlabel("Tempo (ms)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(salvar_figura, dpi=150)
    print(f"Figura do exemplo salva em: {salvar_figura.resolve()}")


def executar_exemplo_teorico(
    bits_exemplo: np.ndarray,
    rb: float,
    alpha: float,
    amplitude: float,
    salvar_figura: Path | None = None,
) -> None:
    """Reproduz e valida numericamente o exemplo manual para `bits_exemplo`."""
    sps = 2
    span = 2
    ta = 1.0 / (2.0 * rb)

    # Usa escala teórica 1/sqrt(sps) para comparação exata com as expressões fechadas.
    n_taps, p_teor = gerar_pulso_rrc(
        alpha=alpha, sps=sps, span_simbolos=span, normalizar_energia=False
    )
    simbolos, _, sinal_tx = transmitir_polar_rrc(
        bits=bits_exemplo, pulso_rrc=p_teor, sps=sps, amplitude=amplitude
    )

    atraso_tx = (len(p_teor) - 1) // 2  # = span * sps = 4
    n_amostras_janela = 2 * len(bits_exemplo) - 1
    s_janela = sinal_tx[atraso_tx : atraso_tx + n_amostras_janela]

    # Recepção ideal (filtro casado sem canal dispersivo e sem ruído).
    rx_casado = np.convolve(sinal_tx, p_teor, mode="full")
    atraso_total = 2 * atraso_tx
    indices_simbolos = atraso_total + np.arange(len(bits_exemplo)) * sps
    r_simbolos = rx_casado[indices_simbolos]

    g_rc = np.convolve(p_teor, p_teor, mode="full")
    centro_rc = len(p_teor) - 1

    bits_str = "".join(str(b) for b in bits_exemplo)
    t_fim_ms = (len(s_janela) - 1) * ta * 1e3

    print("=" * 72)
    print(f"PARTE A — EXEMPLO TEÓRICO (b = {bits_str} -> {bits_exemplo.tolist()}, span = ±{span} Ts)")
    print("=" * 72)
    print(f"Rb = {rb:.1f} bits/s | Rb/2 = {rb/2:.1f} Hz | fs = 4*(Rb/2) = {2*rb:.1f} Hz | N_sps = {sps}")
    print("Coeficientes p[m] (m = -4..+4):")
    print("  " + ", ".join(f"{m:+d}: {val:+.4f}" for m, val in zip(n_taps, p_teor)))
    print(f"Energia do filtro truncado sum(p^2) = {np.sum(p_teor**2):.6f} (ideal: 1.000000)")
    print(f"Amostras transmitidas s[0..{len(s_janela) - 1}] (t = 0.0 a {t_fim_ms:.3f} ms):")
    print("  " + ", ".join(f"s[{i}]={val:+.4f}" for i, val in enumerate(s_janela)))
    print("Pulso combinado g_RC = p * p nos instantes de símbolo:")
    print(
        f"  g_RC[0] = {g_rc[centro_rc]:+.4f} | "
        f"g_RC[+-2] = {g_rc[centro_rc + 2]:+.4f} | "
        f"g_RC[+-4] = {g_rc[centro_rc + 4]:+.4f}"
    )
    print("Saída do filtro casado nos instantes de símbolo vs símbolos originais:")
    for k, (ak, rk) in enumerate(zip(simbolos, r_simbolos)):
        print(f"  k={k} (bit={bits_exemplo[k]}): a_k = {ak:+.2f} -> r[{2*k}] = {rk:+.4f}")

    if salvar_figura is not None:
        _plotar_exemplo_teorico(
            bits_exemplo=bits_exemplo,
            simbolos=simbolos,
            sinal_tx=sinal_tx,
            rx_casado=rx_casado,
            r_simbolos=r_simbolos,
            rb=rb,
            alpha=alpha,
            amplitude=amplitude,
            sps=sps,
            span=span,
            salvar_figura=salvar_figura,
        )


def executar_simulacao_aleatoria(
    rb: float,
    alpha: float,
    n_bits: int,
    span_simbolos: int,
    amplitude: float,
    seed: int,
    salvar_figura: Path,
) -> None:
    """Executa a simulação completa da Tarefa 1 para uma sequência longa."""
    sps = 2  # 4x em relação a Rb/2 -> fs = 4 * (Rb / 2) = 2 * Rb
    fs = 4.0 * (rb / 2.0)
    ts = 1.0 / rb
    ta = 1.0 / fs

    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n_bits)
    _, p_rrc = gerar_pulso_rrc(
        alpha=alpha, sps=sps, span_simbolos=span_simbolos, normalizar_energia=True
    )
    simbolos, _, sinal_tx_full = transmitir_polar_rrc(
        bits=bits, pulso_rrc=p_rrc, sps=sps, amplitude=amplitude
    )

    atraso_tx = (len(p_rrc) - 1) // 2
    # Recorta a porção estacionária (descartando transientes de borda).
    sinal_tx = sinal_tx_full[atraso_tx : atraso_tx + n_bits * sps]

    # Filtro casado na recepção ideal para comprovar o critério de Nyquist.
    rx_casado_full = np.convolve(sinal_tx_full, p_rrc, mode="full")
    atraso_total = 2 * atraso_tx
    r_simbolos = rx_casado_full[atraso_total : atraso_total + n_bits * sps : sps]
    bits_decididos = (r_simbolos >= 0.0).astype(int)
    erros_sem_canal = int(np.sum(bits_decididos != bits))

    # Estimativa de DEP por Welch (bilateral para comparar diretamente com teoria).
    # detrend=False evita criar um entalhe artificial em f = 0 Hz (cada segmento
    # finito tem média não nula, e a modulação polar já possui média teórica zero).
    nperseg = min(1024, len(sinal_tx) // 4)
    freqs_w, pxx_w = signal.welch(
        sinal_tx,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )
    freqs_w = np.fft.fftshift(freqs_w)
    pxx_w = np.fft.fftshift(pxx_w)
    pxx_teor = dep_teorica_rrc(freqs_w, rb=rb, alpha=alpha, fs=fs, amplitude=amplitude)

    # Estimativa de largura de banda unilateral (99% e 99.9% da potência).
    mask_pos = freqs_w >= 0.0
    freqs_pos = freqs_w[mask_pos]
    pxx_pos = np.where(freqs_pos == 0.0, pxx_w[mask_pos], 2.0 * pxx_w[mask_pos])
    bw_99 = largura_banda_percentual(freqs_pos, pxx_pos, 0.99)
    bw_999 = largura_banda_percentual(freqs_pos, pxx_pos, 0.999)
    bw_teorica_nulo = 0.5 * rb * (1.0 + alpha)

    # Verificação de potências e estatísticas.
    pot_amostra_sim = float(np.mean(sinal_tx ** 2))
    pot_amostra_teor = (amplitude ** 2) / float(sps)
    pot_welch = float(np.trapezoid(pxx_w, freqs_w))

    g_rc = np.convolve(p_rrc, p_rrc, mode="full")
    centro_rc = len(p_rrc) - 1
    # Pico vs maior ISI residual nos múltiplos inteiros de sps (exceto lag 0).
    indices_simbolo_rc = np.arange(-span_simbolos, span_simbolos + 1) * sps + centro_rc
    isi_valores = np.delete(g_rc[indices_simbolo_rc], span_simbolos)
    max_isi_residual = float(np.max(np.abs(isi_valores)))

    print("\n" + "=" * 72)
    print(f"PARTE B — SIMULAÇÃO ALEATÓRIA (N_bits = {n_bits:,}, span = ±{span_simbolos} Ts)")
    print("=" * 72)
    print(f"Taxa de bits (Rb)               : {rb:.1f} bits/s (Ts = {ts*1e3:.3f} ms)")
    print(f"Frequência de referência (Rb/2) : {rb/2:.1f} Hz")
    print(f"Taxa de amostragem (fs)         : {fs:.1f} Hz (Ta = {ta*1e3:.3f} ms, N_sps = {sps})")
    print(f"Roll-off (alpha)                : {alpha:.2f}")
    print(f"Média dos símbolos polares      : {np.mean(simbolos):+.5f} (teoria: 0.00000)")
    print(f"Média do sinal transmitido      : {np.mean(sinal_tx):+.5f} (teoria: 0.00000)")
    print(f"Potência por amostra (simulada) : {pot_amostra_sim:.5f} (teoria: {pot_amostra_teor:.5f})")
    print(f"Potência integrada na DEP Welch : {pot_welch:.5f} (teoria: {pot_amostra_teor:.5f})")
    print(f"Largura de banda teórica total  : {bw_teorica_nulo:.1f} Hz (fs/2 = {fs/2:.1f} Hz)")
    print(f"Banda medida (99% / 99,9% pot.) : {bw_99:.1f} Hz / {bw_999:.1f} Hz")
    print(f"Máxima ISI residual de trunc.   : {max_isi_residual:.6f} (g_RC[0] = {g_rc[centro_rc]:.6f})")
    print(f"Erros após filtro casado ideal  : {erros_sem_canal} / {n_bits}")

    # Geração dos gráficos de verificação da Parte B.
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"T8 Tarefa 1 — Transmissão Polar + RRC (Rb={rb:.0f} bps, α={alpha:.2f}, fs=2Rb={fs:.0f} Hz)",
        fontsize=12,
        fontweight="bold",
    )

    # 1. Resposta ao impulso RRC e RC combinado
    ax = axs[0, 0]
    n_rrc = np.arange(-span_simbolos * sps, span_simbolos * sps + 1)
    t_rrc_ts = n_rrc / float(sps)
    t_rc_ts = np.arange(-2 * span_simbolos * sps, 2 * span_simbolos * sps + 1) / float(sps)
    ax.stem(t_rrc_ts, p_rrc, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="p[n] (RRC TX)")
    ax.plot(t_rc_ts, g_rc, "C1--", linewidth=1.5, label="g_RC[n] = p * p")
    ax.plot(
        np.arange(-span_simbolos, span_simbolos + 1),
        g_rc[indices_simbolo_rc],
        "C3x",
        markersize=7,
        label="Amostras k·Ts (Nyquist)",
    )
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_xlim(-min(span_simbolos, 5), min(span_simbolos, 5))
    ax.set_title("Pulso RRC e Critério de Nyquist (p * p)")
    ax.set_xlabel("Tempo normalizado (t / Ts)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Forma de onda transmitida (primeiros bits) + interpolação sinc p/ visualização
    ax = axs[0, 1]
    k_vis = min(16, n_bits)
    n_vis = k_vis * sps
    t_amostras_ms = np.arange(n_vis) * ta * 1e3
    s_trecho = sinal_tx[:n_vis]
    # Interpolação densa de banda limitada apenas para visualizar a envoltória contínua.
    fator_interp = 16
    trecho_estendido = sinal_tx[: min(len(sinal_tx), n_vis + 16)]
    s_interp = signal.resample_poly(trecho_estendido, fator_interp, 1)[: n_vis * fator_interp]
    t_interp_ms = np.arange(len(s_interp)) * (ta / fator_interp) * 1e3
    ax.plot(t_interp_ms, s_interp, "C0-", alpha=0.55, label="Envoltória contínua (interp.)")
    ax.plot(t_amostras_ms, s_trecho, "C0o", markersize=4, label="Amostras s[n] (fs = 2 Rb)")
    ax.stem(
        np.arange(k_vis) * ts * 1e3,
        simbolos[:k_vis],
        linefmt="C3:",
        markerfmt="C3s",
        basefmt=" ",
        label="Símbolos polares a_k",
    )
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_title(f"Sinal Transmitido (primeiros {k_vis} bits da seq. aleatória)")
    ax.set_xlabel("Tempo (ms)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Densidade Espectral de Potência: Welch vs Teoria
    ax = axs[1, 0]
    piso_db = 1e-12 * (amplitude ** 2)
    patamar_db = 10.0 * np.log10((amplitude ** 2) / fs)
    ax.plot(freqs_w, 10.0 * np.log10(np.maximum(pxx_w, piso_db)), label="Welch (simulado)", alpha=0.85)
    ax.plot(
        freqs_w,
        10.0 * np.log10(np.maximum(pxx_teor, piso_db)),
        "r--",
        linewidth=1.8,
        label="Teórico: (Eb/fs)·H_RC(f)",
    )
    ax.axvline(rb / 2.0, color="green", linestyle=":", label=f"Rb/2 = {rb/2:.0f} Hz")
    ax.axvline(-rb / 2.0, color="green", linestyle=":")
    ax.axvline(bw_teorica_nulo, color="purple", linestyle="-.", label=f"B_RRC = {bw_teorica_nulo:.0f} Hz")
    ax.axvline(-bw_teorica_nulo, color="purple", linestyle="-.")
    ax.set_title("Densidade Espectral de Potência (DEP)")
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("DEP (dB/Hz)")
    ax.set_ylim(patamar_db - 55.0, patamar_db + 5.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 4. Amostras recuperadas pós-filtro casado (canal ideal)
    ax = axs[1, 1]
    n_plot_sym = min(200, n_bits)
    ax.plot(np.arange(n_plot_sym), r_simbolos[:n_plot_sym], "C2.", markersize=5, label="r[k·N_sps] (pós-casado)")
    ax.axhline(+amplitude, color="C3", linestyle="--", linewidth=1.0, label="Níveis ideais ±A")
    ax.axhline(-amplitude, color="C3", linestyle="--", linewidth=1.0)
    ax.set_title("Recuperação Ideal Pós-Filtro Casado (sem canal)")
    ax.set_xlabel("Índice do símbolo k")
    ax.set_ylabel("Amplitude amostrada")
    ax.set_ylim(-1.4 * amplitude, 1.4 * amplitude)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(salvar_figura, dpi=150)
    print(f"\nFigura (Parte B — seq. aleatória) salva em: {salvar_figura.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulação da Tarefa 1 do Trabalho T8 (Polar + RRC a 4x Rb/2)."
    )
    parser.add_argument(
        "--bits-exemplo",
        type=parsear_sequencia_bits,
        default=None,
        help="Sequência de bits do exemplo teórico com dígitos grudados (ex: 1000). Padrão: 1011.",
    )
    parser.add_argument(
        "--plot-exemplo",
        action="store_true",
        help="Gera e exibe também o gráfico da sequência da Parte A (ativado automaticamente quando --bits-exemplo é passado).",
    )
    parser.add_argument("--rb", type=float, default=1000.0, help="Taxa de bits em bps (padrão: 1000).")
    parser.add_argument("--alpha", type=float, default=0.5, help="Roll-off do RRC em [0, 1] (padrão: 0.5).")
    parser.add_argument("--n-bits", type=int, default=100_000, help="Número de bits aleatórios (padrão: 100000).")
    parser.add_argument("--span", type=int, default=8, help="Meia-largura do RRC em símbolos Ts na Parte B (padrão: 8).")
    parser.add_argument("--amplitude", type=float, default=1.0, help="Amplitude polar (padrão: 1.0).")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória para reprodutibilidade.")
    parser.add_argument(
        "--saida-fig",
        type=Path,
        default=Path(__file__).with_name("t8_tarefa1_resultados.png"),
        help="Caminho da figura PNG da Parte B.",
    )
    parser.add_argument(
        "--saida-fig-exemplo",
        type=Path,
        default=Path(__file__).with_name("t8_tarefa1_exemplo.png"),
        help="Caminho da figura PNG do exemplo da Parte A.",
    )
    parser.add_argument("--no-show", action="store_true", help="Apenas salva o(s) PNG(s) sem abrir janela gráfica.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bits_exemplo = (
        args.bits_exemplo
        if args.bits_exemplo is not None
        else parsear_sequencia_bits("1011")
    )
    plotar_exemplo = args.plot_exemplo or (args.bits_exemplo is not None)

    executar_exemplo_teorico(
        bits_exemplo=bits_exemplo,
        rb=args.rb,
        alpha=args.alpha,
        amplitude=args.amplitude,
        salvar_figura=args.saida_fig_exemplo if plotar_exemplo else None,
    )
    executar_simulacao_aleatoria(
        rb=args.rb,
        alpha=args.alpha,
        n_bits=args.n_bits,
        span_simbolos=args.span,
        amplitude=args.amplitude,
        seed=args.seed,
        salvar_figura=args.saida_fig,
    )

    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
