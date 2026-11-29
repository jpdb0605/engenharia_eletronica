
"""Simulador da Tarefa 4 do Trabalho T8 (Comunicações I).

Compara as técnicas de equalização (sem equalizador, ZF, MMSE e LMS):
1. Traça os diagramas de olho antes e depois da equalização.
2. Simula curvas de BER x Eb/N0 nos canais dispersivo (h1), exponencial (h2)
   e com nulo espectral (h_null).
3. Quantifica o aumento de ruído do equalizador ZF em função do número de
   coeficientes N, contrastando canais sem nulos e com nulos espectrais.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.special import erfc

from t8_tarefa1 import gerar_pulso_rrc, transmitir_polar_rrc
from t8_tarefa2 import criar_canal_dispersivo, criar_canal_exponencial
from t8_tarefa3 import projetar_equalizador_zf


def q_func(x: np.ndarray | float) -> np.ndarray | float:
    """Função Q(x) complementar da distribuição normal padrão."""
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2.0))


def criar_canal_nulo_espectral() -> np.ndarray:
    """Canal com nulo espectral em f = Rb/2 (Proakis B espaçado em Ts)."""
    return np.array([0.407, 0.0, 0.815, 0.0, 0.407], dtype=float)


def energia_bit_recebida(h: np.ndarray, pulso_rrc: np.ndarray, amplitude: float = 1.0) -> float:
    """Calcula a energia média por bit na saída do canal h (para símbolos i.i.d.)."""
    return float((amplitude ** 2) * np.sum(np.convolve(pulso_rrc, h, mode="full") ** 2))


def projetar_equalizador_mmse(
    h: np.ndarray,
    pulso_rrc: np.ndarray,
    n_taps: int,
    sigma_w2: float,
    sps: int = 2,
    amplitude: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Projeta equalizador FSE-MMSE sobre a saída do filtro casado (r_mf).

    Minimiza E[(w^T r_k - a_k)^2] resolvendo R_rr * w = r_da para o atraso D ótimo.
    """
    eb = amplitude ** 2
    g_tot = np.convolve(np.convolve(pulso_rrc, h, mode="full"), pulso_rrc, mode="full")
    r_pp = np.convolve(pulso_rrc, pulso_rrc[::-1], mode="full")
    c_pp = len(pulso_rrc) - 1

    # Matriz de covariância do ruído colorido pós-filtro casado.
    r_nn = np.zeros((n_taps, n_taps), dtype=float)
    for i in range(n_taps):
        for j in range(n_taps):
            lag = j - i
            if abs(lag) < len(pulso_rrc):
                r_nn[i, j] = sigma_w2 * r_pp[c_pp + lag]

    atraso_rrc = len(pulso_rrc) - 1
    l_g = len(g_tot)

    melhor_mse = np.inf
    melhor_w = np.zeros(n_taps, dtype=float)
    melhor_d = atraso_rrc

    for d in range(len(h) + n_taps):
        atraso_total = atraso_rrc + d
        j_min = int(np.floor((0 - atraso_total) / sps)) - 1
        j_max = int(np.ceil((l_g - 1 + n_taps - atraso_total) / sps)) + 1

        r_sig = np.zeros((n_taps, n_taps), dtype=float)
        r_da = np.zeros(n_taps, dtype=float)
        for j in range(j_min, j_max + 1):
            col = np.zeros(n_taps, dtype=float)
            for i in range(n_taps):
                idx = sps * j + atraso_total - i
                if 0 <= idx < l_g:
                    col[i] = g_tot[idx]
            r_sig += eb * np.outer(col, col)
            if j == 0:
                r_da = eb * col

        r_rr = r_sig + r_nn
        w_cand = np.linalg.solve(r_rr, r_da)
        mse = eb - float(r_da @ w_cand)
        if mse < melhor_mse:
            melhor_mse = mse
            melhor_w = w_cand
            melhor_d = atraso_total

    return melhor_w, melhor_d


def treinar_equalizador_lms(
    r_mf: np.ndarray,
    simbolos_treino: np.ndarray,
    h: np.ndarray,
    pulso_rrc: np.ndarray,
    n_taps: int,
    sps: int = 2,
    n_simbolos_treino: int = 8000,
) -> tuple[np.ndarray, int]:
    """Treina equalizador adaptativo LMS na taxa de símbolo sobre r_mf."""
    atraso_rrc = len(pulso_rrc) - 1
    atraso_lms = atraso_rrc + int(np.argmax(np.abs(h))) + (n_taps - 1) // 2

    n_treino = min(n_simbolos_treino, len(simbolos_treino))
    inicio = atraso_lms
    fim = min(len(r_mf), inicio + n_treino * sps)
    pot_entrada = float(np.mean(r_mf[inicio:fim] ** 2))
    passo_rapido = 0.06 / (n_taps * max(pot_entrada, 1e-12))
    passo_fino = 0.015 / (n_taps * max(pot_entrada, 1e-12))
    troca = n_treino // 3

    w_lms = np.zeros(n_taps, dtype=float)
    for m in range(n_treino):
        n_idx = atraso_lms + m * sps
        if n_idx - n_taps + 1 < 0 or n_idx >= len(r_mf):
            continue
        x_vec = r_mf[n_idx : n_idx - n_taps : -1]
        erro = simbolos_treino[m] - float(w_lms @ x_vec)
        mu = passo_rapido if m < troca else passo_fino
        w_lms += mu * erro * x_vec

    return w_lms, atraso_lms


def quantificar_aumento_ruido(
    h: np.ndarray,
    w_eq: np.ndarray,
    pulso_rrc: np.ndarray,
    atraso_total: int,
    amplitude: float = 1.0,
) -> dict[str, float]:
    """Calcula amplificação de ruído e perda efetiva de SNR em dB pós-equalizador."""
    eb = amplitude ** 2
    eb_rx = energia_bit_recebida(h, pulso_rrc, amplitude=amplitude)

    q_ruido = np.convolve(w_eq, pulso_rrc, mode="full")
    fator_var_ruido = float(np.sum(q_ruido ** 2))

    g_eq_tot = np.convolve(np.convolve(np.convolve(pulso_rrc, h, mode="full"), pulso_rrc, mode="full"), w_eq, mode="full")
    c0 = float(g_eq_tot[atraso_total])

    # Razão entre variância de ruído normalizada pelo cursor e referência ideal (Eb_rx / Eb).
    perda_snr_linear = (eb_rx * fator_var_ruido) / max((c0 ** 2) * eb, 1e-15)
    perda_snr_db = 10.0 * np.log10(max(perda_snr_linear, 1e-15))

    return {
        "fator_var_ruido": fator_var_ruido,
        "c0": c0,
        "perda_snr_linear": perda_snr_linear,
        "perda_snr_db": perda_snr_db,
    }


def simular_ber_canal(
    nome: str,
    h: np.ndarray,
    sinal_tx_full: np.ndarray,
    simbolos: np.ndarray,
    bits: np.ndarray,
    pulso_rrc: np.ndarray,
    eb_n0_dbs: np.ndarray,
    n_taps: int,
    sps: int,
    amplitude: float,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Executa Monte Carlo de BER x Eb/N0 para Sem Eq., ZF, MMSE e LMS."""
    n_bits = len(bits)
    atraso_rrc = len(pulso_rrc) - 1
    y0_full = np.convolve(sinal_tx_full, h, mode="full")
    eb_rx = energia_bit_recebida(h, pulso_rrc, amplitude=amplitude)

    w_zf, atraso_zf, _ = projetar_equalizador_zf(h, n_taps=n_taps)
    atraso_total_zf = atraso_rrc + atraso_zf

    ber_sem = np.zeros(len(eb_n0_dbs), dtype=float)
    ber_zf = np.zeros(len(eb_n0_dbs), dtype=float)
    ber_mmse = np.zeros(len(eb_n0_dbs), dtype=float)
    ber_lms = np.zeros(len(eb_n0_dbs), dtype=float)

    for idx, ebn0_db in enumerate(eb_n0_dbs):
        ebn0_lin = 10.0 ** (ebn0_db / 10.0)
        sigma_w2 = eb_rx / (2.0 * ebn0_lin)
        ruido = rng.normal(0.0, np.sqrt(sigma_w2), size=len(y0_full))
        y = y0_full + ruido
        r_mf = np.convolve(y, pulso_rrc, mode="full")

        # 1. Sem equalizador
        r_sem = r_mf[atraso_rrc : atraso_rrc + n_bits * sps : sps]
        ber_sem[idx] = float(np.mean((r_sem >= 0.0).astype(int) != bits))

        # 2. Equalizador ZF
        r_zf = np.convolve(r_mf, w_zf, mode="full")
        dec_zf = r_zf[atraso_total_zf : atraso_total_zf + n_bits * sps : sps]
        ber_zf[idx] = float(np.mean((dec_zf >= 0.0).astype(int) != bits))

        # 3. Equalizador MMSE
        w_mmse, atraso_mmse = projetar_equalizador_mmse(
            h=h,
            pulso_rrc=pulso_rrc,
            n_taps=n_taps,
            sigma_w2=sigma_w2,
            sps=sps,
            amplitude=amplitude,
        )
        r_mmse = np.convolve(r_mf, w_mmse, mode="full")
        dec_mmse = r_mmse[atraso_mmse : atraso_mmse + n_bits * sps : sps]
        ber_mmse[idx] = float(np.mean((dec_mmse >= 0.0).astype(int) != bits))

        # 4. Equalizador adaptativo LMS (avalia fora do prefixo de treino)
        n_treino = min(8000, n_bits // 4)
        w_lms, atraso_lms = treinar_equalizador_lms(
            r_mf=r_mf,
            simbolos_treino=simbolos,
            h=h,
            pulso_rrc=pulso_rrc,
            n_taps=n_taps,
            sps=sps,
            n_simbolos_treino=n_treino,
        )
        r_lms = np.convolve(r_mf, w_lms, mode="full")
        dec_lms = r_lms[atraso_lms : atraso_lms + n_bits * sps : sps]
        ber_lms[idx] = float(
            np.mean((dec_lms[n_treino:] >= 0.0).astype(int) != bits[n_treino:])
        )

    return {
        "nome": nome,
        "h": h,
        "eb_rx": eb_rx,
        "ber_sem": ber_sem,
        "ber_zf": ber_zf,
        "ber_mmse": ber_mmse,
        "ber_lms": ber_lms,
    }


def _extrair_tracos_olho(
    sinal: np.ndarray,
    simbolos: np.ndarray,
    atraso_inicio: int,
    sps: int,
    n_tracos: int = 220,
    up: int = 16,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extrai janelas interpoladas de 2*Ts centradas nos instantes de decisão."""
    pad = 16
    inicio_seg = max(0, atraso_inicio - pad)
    desloc_inicio = atraso_inicio - inicio_seg
    n_amostras_seg = (n_tracos + 4) * sps + 2 * pad
    seg = sinal[inicio_seg : inicio_seg + n_amostras_seg]

    interp = signal.resample_poly(seg, up, 1)
    meia_janela = sps * up  # +- 1 Ts ao redor do instante de decisão

    tracos = []
    amostras_decisao = []
    simbolos_janela = []
    for k in range(2, n_tracos + 2):
        centro = (desloc_inicio + k * sps) * up
        if centro - meia_janela < 0 or centro + meia_janela + 1 > len(interp):
            continue
        tracos.append(interp[centro - meia_janela : centro + meia_janela + 1])
        amostras_decisao.append(sinal[atraso_inicio + k * sps])
        simbolos_janela.append(simbolos[k])

    tracos_arr = np.asarray(tracos)
    dec_arr = np.asarray(amostras_decisao)
    simb_arr = np.asarray(simbolos_janela)
    pos = dec_arr[simb_arr > 0.0]
    neg = dec_arr[simb_arr < 0.0]
    abertura = float(np.min(pos) - np.max(neg)) if len(pos) > 0 and len(neg) > 0 else float("nan")
    t_norm = np.linspace(-1.0, 1.0, tracos_arr.shape[1])
    return t_norm, tracos_arr, abertura


def plotar_diagramas_olho(
    canais: list[tuple[str, np.ndarray]],
    sinal_tx_full: np.ndarray,
    simbolos: np.ndarray,
    pulso_rrc: np.ndarray,
    n_taps: int,
    sps: int,
    amplitude: float,
    ebn0_olho_db: float,
    rng: np.random.Generator,
    salvar_figura: Path,
) -> None:
    """Plota diagramas de olho antes (Sem Eq.) e depois (ZF e MMSE) para os canais."""
    atraso_rrc = len(pulso_rrc) - 1
    ebn0_lin = 10.0 ** (ebn0_olho_db / 10.0)
    nomes_curtos = ["Canal 1 (Dispersivo)", "Canal 2 (Exponencial)", "Canal 3 (Nulo Espectral)"]

    fig, axs = plt.subplots(len(canais), 3, figsize=(14, 3.6 * len(canais)))
    if len(canais) == 1:
        axs = axs[None, :]

    fig.suptitle(
        f"T8 Tarefa 4 — Diagramas de Olho Antes e Depois da Equalização (N={n_taps}, Eb/N0={ebn0_olho_db:.0f} dB)",
        fontsize=12,
        fontweight="bold",
    )

    for row, (_, h) in enumerate(canais):
        nome_curto = nomes_curtos[row] if row < len(nomes_curtos) else f"Canal {row + 1}"
        y0_full = np.convolve(sinal_tx_full, h, mode="full")
        eb_rx = energia_bit_recebida(h, pulso_rrc, amplitude=amplitude)
        sigma_w2 = eb_rx / (2.0 * ebn0_lin)
        y = y0_full + rng.normal(0.0, np.sqrt(sigma_w2), size=len(y0_full))
        r_mf = np.convolve(y, pulso_rrc, mode="full")

        w_zf, d_zf, _ = projetar_equalizador_zf(h, n_taps=n_taps)
        r_zf = np.convolve(r_mf, w_zf, mode="full")

        w_mmse, d_mmse = projetar_equalizador_mmse(
            h=h, pulso_rrc=pulso_rrc, n_taps=n_taps, sigma_w2=sigma_w2, sps=sps, amplitude=amplitude
        )
        r_mmse = np.convolve(r_mf, w_mmse, mode="full")

        paineis = [
            ("Sem Equalizador", r_mf, atraso_rrc, "C7"),
            (f"Depois: ZF (N={n_taps})", r_zf, atraso_rrc + d_zf, "C0"),
            (f"Depois: MMSE (N={n_taps})", r_mmse, d_mmse, "C2"),
        ]

        for col, (titulo_col, sinal_olho, atraso, cor) in enumerate(paineis):
            ax = axs[row, col]
            t_norm, tracos, abertura = _extrair_tracos_olho(
                sinal_olho, simbolos=simbolos, atraso_inicio=atraso, sps=sps
            )
            ax.plot(t_norm, tracos.T, color=cor, alpha=0.18, linewidth=0.75)
            ax.axvline(0.0, color="C3", linestyle="--", linewidth=1.0)
            ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
            ab_str = (
                f"Abertura={abertura:+.2f}"
                if abertura > 0.0
                else f"Olho fechado ({abertura:+.2f})"
            )
            ax.set_title(f"{nome_curto} — {titulo_col}\n({ab_str})", fontsize=9.5)
            ax.set_xlabel("Tempo normalizado (t / Ts)")
            if col == 0:
                ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(salvar_figura, dpi=150)
    print(f"Figura dos diagramas de olho salva em: {salvar_figura.resolve()}")


def plotar_ber_e_ruido(
    resultados_ber: list[dict[str, object]],
    eb_n0_dbs: np.ndarray,
    canais: list[tuple[str, np.ndarray]],
    pulso_rrc: np.ndarray,
    n_taps_ber: int,
    taps_ruido: list[int],
    sps: int,
    amplitude: float,
    salvar_figura: Path,
) -> None:
    """Plota curvas BER x Eb/N0 para os 3 canais e a amplificação de ruído do ZF."""
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(
        f"T8 Tarefa 4 — BER × Eb/N0 (N={n_taps_ber} taps) e Aumento de Ruído do ZF",
        fontsize=12,
        fontweight="bold",
    )

    ebn0_lin = 10.0 ** (eb_n0_dbs / 10.0)
    ber_teorica = q_func(np.sqrt(2.0 * ebn0_lin))

    posicoes = [(0, 0), (0, 1), (1, 0)]
    for (row, col), res in zip(posicoes, resultados_ber):
        ax = axs[row, col]
        ax.semilogy(eb_n0_dbs, ber_teorica, "k--", linewidth=1.5, label="Teórico AWGN (sem ISI)")

        curvas = [
            ("Sem equalizador", np.asarray(res["ber_sem"]), "C7-^"),
            ("ZF", np.asarray(res["ber_zf"]), "C0-o"),
            ("MMSE", np.asarray(res["ber_mmse"]), "C2-s"),
            ("LMS", np.asarray(res["ber_lms"]), "C1-d"),
        ]
        for rotulo, valores, estilo in curvas:
            validos = valores > 0.0
            if np.any(validos):
                ax.semilogy(eb_n0_dbs[validos], valores[validos], estilo, markersize=5, label=rotulo)

        ax.set_title(str(res["nome"]))
        ax.set_xlabel("Eb / N0 (dB)")
        ax.set_ylabel("BER")
        ax.set_ylim(1e-5, 0.6)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    # Painel 4: Aumento de ruído (perda efetiva de SNR em dB) x N_taps
    ax = axs[1, 1]
    cores = ["C0", "C1", "C3"]
    for (nome_canal, h), cor in zip(canais, cores):
        perdas_zf = []
        for n_t in taps_ruido:
            w_zf, d_zf, _ = projetar_equalizador_zf(h, n_taps=n_t)
            metricas = quantificar_aumento_ruido(
                h=h,
                w_eq=w_zf,
                pulso_rrc=pulso_rrc,
                atraso_total=(len(pulso_rrc) - 1) + d_zf,
                amplitude=amplitude,
            )
            perdas_zf.append(metricas["perda_snr_db"])
        ax.plot(taps_ruido, perdas_zf, f"{cor}-o", linewidth=1.6, label=f"ZF — {nome_canal}")

    # Referência MMSE a Eb/N0 = 10 dB no canal com nulo espectral
    _, h_nulo = canais[-1]
    eb_rx_nulo = energia_bit_recebida(h_nulo, pulso_rrc, amplitude=amplitude)
    sigma_w2_ref = eb_rx_nulo / (2.0 * 10.0)
    perdas_mmse_nulo = []
    for n_t in taps_ruido:
        w_m, d_m = projetar_equalizador_mmse(
            h=h_nulo, pulso_rrc=pulso_rrc, n_taps=n_t, sigma_w2=sigma_w2_ref, sps=sps, amplitude=amplitude
        )
        metricas_m = quantificar_aumento_ruido(
            h=h_nulo, w_eq=w_m, pulso_rrc=pulso_rrc, atraso_total=d_m, amplitude=amplitude
        )
        perdas_mmse_nulo.append(metricas_m["perda_snr_db"])
    ax.plot(taps_ruido, perdas_mmse_nulo, "C2--s", linewidth=1.6, label="MMSE (10 dB) — Nulo Espectral")

    ax.set_title("Aumento de Ruído (Perda de SNR) × Número de Coeficientes")
    ax.set_xlabel("Número de coeficientes do equalizador (N)")
    ax.set_ylabel("Amplificação de ruído / perda de SNR (dB)")
    ax.set_xticks(taps_ruido)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(salvar_figura, dpi=150)
    print(f"Figura de BER e aumento de ruído salva em: {salvar_figura.resolve()}")


def imprimir_resumo(
    resultados_ber: list[dict[str, object]],
    eb_n0_dbs: np.ndarray,
    canais: list[tuple[str, np.ndarray]],
    pulso_rrc: np.ndarray,
    taps_ruido: list[int],
    sps: int,
    amplitude: float,
) -> None:
    """Imprime tabelas de BER x Eb/N0 e quantificação do aumento de ruído do ZF."""
    print("=" * 86)
    print("T8 TAREFA 4 — COMPARAÇÃO BER × Eb/N0 (SEM EQ., ZF, MMSE, LMS)")
    print("=" * 86)
    for res in resultados_ber:
        print(f"\n--- {res['nome']} (Eb_rx = {res['eb_rx']:.4f}) ---")
        print("Eb/N0 (dB) | Teórico AWGN | Sem Eq.   | ZF        | MMSE      | LMS")
        for i, snr in enumerate(eb_n0_dbs):
            teor = float(q_func(np.sqrt(2.0 * 10.0 ** (snr / 10.0))))
            print(
                f"{snr:10.1f} | {teor:12.3e} | "
                f"{res['ber_sem'][i]:9.3e} | {res['ber_zf'][i]:9.3e} | "
                f"{res['ber_mmse'][i]:9.3e} | {res['ber_lms'][i]:9.3e}"
            )

    print("\n" + "=" * 86)
    print("QUANTIFICAÇÃO DO AUMENTO DE RUÍDO DO ZF vs. NÚMERO DE COEFICIENTES (N)")
    print("=" * 86)
    for nome_canal, h in canais:
        print(f"\n{nome_canal}:")
        eb_rx = energia_bit_recebida(h, pulso_rrc, amplitude=amplitude)
        sigma_ref = eb_rx / (2.0 * 10.0)
        for n_t in taps_ruido:
            w_zf, d_zf, _ = projetar_equalizador_zf(h, n_taps=n_t)
            m_zf = quantificar_aumento_ruido(
                h=h, w_eq=w_zf, pulso_rrc=pulso_rrc, atraso_total=(len(pulso_rrc) - 1) + d_zf, amplitude=amplitude
            )
            w_mmse, d_mmse = projetar_equalizador_mmse(
                h=h, pulso_rrc=pulso_rrc, n_taps=n_t, sigma_w2=sigma_ref, sps=sps, amplitude=amplitude
            )
            m_mmse = quantificar_aumento_ruido(
                h=h, w_eq=w_mmse, pulso_rrc=pulso_rrc, atraso_total=d_mmse, amplitude=amplitude
            )
            print(
                f"  N={n_t:2d} | ZF: ||w*p||^2={m_zf['fator_var_ruido']:6.3f}, perda SNR={m_zf['perda_snr_db']:+6.2f} dB "
                f"| MMSE(10dB): ||w*p||^2={m_mmse['fator_var_ruido']:6.3f}, perda SNR={m_mmse['perda_snr_db']:+6.2f} dB"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulação da Tarefa 4 do Trabalho T8 (diagrama de olho, BER e ruído)."
    )
    parser.add_argument("--rb", type=float, default=1000.0, help="Taxa de bits em bps (padrão: 1000).")
    parser.add_argument("--alpha", type=float, default=0.5, help="Roll-off do RRC em [0, 1] (padrão: 0.5).")
    parser.add_argument("--n-bits", type=int, default=100_000, help="Bits por ponto de Eb/N0 (padrão: 100000).")
    parser.add_argument("--span", type=int, default=8, help="Meia-largura do RRC em Ts (padrão: 8).")
    parser.add_argument("--n-taps", type=int, default=11, help="Número de coeficientes do equalizador na BER (padrão: 11).")
    parser.add_argument("--amplitude", type=float, default=1.0, help="Amplitude polar (padrão: 1.0).")
    parser.add_argument("--tau-ts", type=float, default=1.0, help="Constante tau do canal exponencial em Ts (padrão: 1.0).")
    parser.add_argument("--ebn0-max", type=float, default=14.0, help="Eb/N0 máximo em dB (padrão: 14.0).")
    parser.add_argument("--ebn0-olho", type=float, default=16.0, help="Eb/N0 em dB para o diagrama de olho (padrão: 16.0).")
    parser.add_argument("--normalizar-canais", action="store_true", help="Normaliza ||h||_2 = 1 nos canais.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória para reprodutibilidade.")
    parser.add_argument(
        "--saida-olho",
        type=Path,
        default=Path(__file__).with_name("t8_tarefa4_olho.png"),
        help="Caminho da figura PNG dos diagramas de olho.",
    )
    parser.add_argument(
        "--saida-ber",
        type=Path,
        default=Path(__file__).with_name("t8_tarefa4_ber_ruido.png"),
        help="Caminho da figura PNG de BER e amplificação de ruído.",
    )
    parser.add_argument("--no-show", action="store_true", help="Apenas salva os PNGs sem abrir janelas gráficas.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sps = 2  # 4x em relação a Rb/2 -> fs = 2 * Rb
    taps_ruido = [3, 7, 11, 15, 21]
    eb_n0_dbs = np.arange(0.0, args.ebn0_max + 0.1, 2.0)

    rng = np.random.default_rng(args.seed)
    bits = rng.integers(0, 2, size=args.n_bits)
    _, pulso_rrc = gerar_pulso_rrc(
        alpha=args.alpha, sps=sps, span_simbolos=args.span, normalizar_energia=True
    )
    simbolos, _, sinal_tx_full = transmitir_polar_rrc(
        bits=bits, pulso_rrc=pulso_rrc, sps=sps, amplitude=args.amplitude
    )

    h1 = criar_canal_dispersivo(normalizar=args.normalizar_canais)
    h2 = criar_canal_exponencial(
        sps=sps, comprimento_ts=3.0, tau_ts=args.tau_ts, normalizar=args.normalizar_canais
    )
    h_nulo = criar_canal_nulo_espectral()
    if args.normalizar_canais:
        h_nulo = h_nulo / np.linalg.norm(h_nulo)

    canais = [
        ("Canal 1: Dispersivo h1", h1),
        (f"Canal 2: Exponencial (tau={args.tau_ts:.1f} Ts)", h2),
        ("Canal 3: Nulo Espectral [0.407, 0, 0.815, 0, 0.407]", h_nulo),
    ]

    resultados_ber = [
        simular_ber_canal(
            nome=nome,
            h=h,
            sinal_tx_full=sinal_tx_full,
            simbolos=simbolos,
            bits=bits,
            pulso_rrc=pulso_rrc,
            eb_n0_dbs=eb_n0_dbs,
            n_taps=args.n_taps,
            sps=sps,
            amplitude=args.amplitude,
            rng=rng,
        )
        for nome, h in canais
    ]

    imprimir_resumo(
        resultados_ber=resultados_ber,
        eb_n0_dbs=eb_n0_dbs,
        canais=canais,
        pulso_rrc=pulso_rrc,
        taps_ruido=taps_ruido,
        sps=sps,
        amplitude=args.amplitude,
    )

    plotar_diagramas_olho(
        canais=canais,
        sinal_tx_full=sinal_tx_full,
        simbolos=simbolos,
        pulso_rrc=pulso_rrc,
        n_taps=args.n_taps,
        sps=sps,
        amplitude=args.amplitude,
        ebn0_olho_db=args.ebn0_olho,
        rng=rng,
        salvar_figura=args.saida_olho,
    )
    plotar_ber_e_ruido(
        resultados_ber=resultados_ber,
        eb_n0_dbs=eb_n0_dbs,
        canais=canais,
        pulso_rrc=pulso_rrc,
        n_taps_ber=args.n_taps,
        taps_ruido=taps_ruido,
        sps=sps,
        amplitude=args.amplitude,
        salvar_figura=args.saida_ber,
    )

    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
