"""Simulador da Tarefa 2 do Trabalho T8 (Comunicações I).

Aplica dois canais à transmissão polar + RRC gerada na Tarefa 1:
1. Canal dispersivo h1 = [1.0, -0.5, 0.3, -0.2, 0.095] (atrasos em amostras Ta).
2. Canal com decaimento exponencial de comprimento igual a 3 Ts.

Reutiliza as funções de transmissão de `t8_tarefa1.py` e mede as respostas em
frequência, a resposta combinada TX + canal + RX (p * h * p), a ISI resultante
nos instantes de símbolo e o espalhamento das amostras após o filtro casado.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from t8_tarefa1 import gerar_pulso_rrc, transmitir_polar_rrc


def criar_canal_dispersivo(normalizar: bool = False) -> np.ndarray:
    """Retorna a resposta impulsional h1 especificada no enunciado."""
    h1 = np.array([1.0, -0.5, 0.3, -0.2, 0.095], dtype=float)
    if normalizar:
        h1 = h1 / np.linalg.norm(h1)
    return h1


def criar_canal_exponencial(
    sps: int,
    comprimento_ts: float = 3.0,
    tau_ts: float = 1.0,
    normalizar: bool = False,
) -> np.ndarray:
    """Gera resposta impulsional com decaimento exponencial de duração `comprimento_ts`."""
    if tau_ts <= 0.0:
        raise ValueError("tau_ts deve ser > 0.")
    n_amostras = int(round(comprimento_ts * sps))
    if n_amostras < 1:
        raise ValueError("O canal deve possuir ao menos 1 amostra.")

    n = np.arange(n_amostras, dtype=float)
    t_sobre_ts = n / float(sps)
    h2 = np.exp(-t_sobre_ts / tau_ts)
    if normalizar:
        h2 = h2 / np.linalg.norm(h2)
    return h2


def avaliar_canal(
    nome: str,
    h: np.ndarray,
    sinal_tx_full: np.ndarray,
    pulso_rrc: np.ndarray,
    bits: np.ndarray,
    sps: int,
    rb: float,
    alpha: float,
    span_simbolos: int,
) -> dict[str, object]:
    """Passa o sinal pelo canal e pelo filtro casado, medindo distorção e ISI."""
    fs = 4.0 * (rb / 2.0)
    n_bits = len(bits)

    # Saída do canal e saída do filtro casado RRC na recepção.
    sinal_rx_canal = np.convolve(sinal_tx_full, h, mode="full")
    rx_casado_full = np.convolve(sinal_rx_canal, pulso_rrc, mode="full")

    # Resposta combinada total (TX + Canal + RX) e amostragem na taxa de símbolo.
    g_total = np.convolve(np.convolve(pulso_rrc, h, mode="full"), pulso_rrc, mode="full")
    atraso_rrc_total = 2 * span_simbolos * sps
    r_simbolos = rx_casado_full[atraso_rrc_total : atraso_rrc_total + n_bits * sps : sps]

    # Coeficientes equivalentes em taxa de símbolo ao redor do cursor principal.
    meia_janela_sym = min(8, atraso_rrc_total // sps)
    indices_sym = atraso_rrc_total + np.arange(-meia_janela_sym, meia_janela_sym + 1) * sps
    indices_validos = indices_sym[(indices_sym >= 0) & (indices_sym < len(g_total))]
    taps_sym = g_total[indices_validos]
    pos_cursor = int(np.where(indices_validos == atraso_rrc_total)[0][0])

    c0 = float(taps_sym[pos_cursor])
    isi_taps = np.delete(taps_sym, pos_cursor)
    soma_abs_isi = float(np.sum(np.abs(isi_taps)))
    energia_isi = float(np.sum(isi_taps ** 2))
    sir_isi_db = 10.0 * np.log10((c0 ** 2) / max(energia_isi, 1e-15))
    abertura_pior_caso = float(abs(c0) - soma_abs_isi)

    # Decisão simples por limiar zero (sem equalizador e sem ruído).
    erros_sem_eq = int(np.sum((r_simbolos >= 0.0).astype(int) != bits))

    # Resposta em frequência H(f) dentro de [-fs/2, fs/2] e dentro da banda do sinal.
    freqs = np.linspace(-fs / 2.0, fs / 2.0, 2048)
    omega = 2.0 * np.pi * freqs / fs
    n_idx = np.arange(len(h))[:, None]
    H_f = np.sum(h[:, None] * np.exp(-1j * n_idx * omega[None, :]), axis=0)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H_f), 1e-12))

    bw_sinal = 0.5 * rb * (1.0 + alpha)
    em_banda = np.abs(freqs) <= bw_sinal
    variacao_banda_db = float(np.max(mag_db[em_banda]) - np.min(mag_db[em_banda]))

    return {
        "nome": nome,
        "h": h,
        "sinal_rx_canal": sinal_rx_canal,
        "r_simbolos": r_simbolos,
        "g_total": g_total,
        "atraso_rrc_total": atraso_rrc_total,
        "indices_sym": indices_validos,
        "taps_sym": taps_sym,
        "c0": c0,
        "soma_abs_isi": soma_abs_isi,
        "sir_isi_db": sir_isi_db,
        "abertura_pior_caso": abertura_pior_caso,
        "erros_sem_eq": erros_sem_eq,
        "freqs": freqs,
        "mag_db": mag_db,
        "variacao_banda_db": variacao_banda_db,
    }


def imprimir_resumo(res: dict[str, object], n_bits: int) -> None:
    """Imprime métricas numéricas do canal avaliado."""
    h = np.asarray(res["h"])
    taps_sym = np.asarray(res["taps_sym"])
    print(f"\n--- {res['nome']} ---")
    print(f"Comprimento (amostras Ta)   : {len(h)} taps ({len(h) / 2.0:.1f} Ts)")
    print("Coeficientes h[n]           : " + ", ".join(f"{v:+.4f}" for v in h))
    print(f"Energia do canal sum(h^2)   : {np.sum(h ** 2):.4f}")
    print(f"Variação |H(f)| na banda    : {res['variacao_banda_db']:.2f} dB")
    print(f"Cursor principal c0         : {res['c0']:+.4f}")
    print(f"Soma |ISI| (sum |c_k|, k!=0): {res['soma_abs_isi']:.4f}")
    print(f"Abertura pior caso |c0|-ISI : {res['abertura_pior_caso']:+.4f}")
    print(f"SIR devido à ISI            : {res['sir_isi_db']:.2f} dB")
    print(f"Taps equivalentes (taxa Ts) : " + ", ".join(f"{v:+.3f}" for v in taps_sym))
    print(f"Erros sem ruído/equalizador : {res['erros_sem_eq']} / {n_bits}")


def plotar_resultados(
    res1: dict[str, object],
    res2: dict[str, object],
    sinal_tx_full: np.ndarray,
    sps: int,
    rb: float,
    alpha: float,
    amplitude: float,
    span_simbolos: int,
    n_bits: int,
    salvar_figura: Path,
    mostrar_grafico: bool,
) -> None:
    """Gera figura comparativa dos dois canais (tempo, frequência, Nyquist e símbolos)."""
    fs = 4.0 * (rb / 2.0)
    ta = 1.0 / fs
    bw_sinal = 0.5 * rb * (1.0 + alpha)
    atraso_tx = span_simbolos * sps

    fig, axs = plt.subplots(3, 2, figsize=(13, 10))
    fig.suptitle(
        f"T8 Tarefa 2 — Efeito dos Canais Dispersivo e Exponencial (Rb={rb:.0f} bps, α={alpha:.2f}, fs={fs:.0f} Hz)",
        fontsize=12,
        fontweight="bold",
    )

    # 1. Resposta impulsional dos canais h1[n] e h2[n]
    ax = axs[0, 0]
    h1 = np.asarray(res1["h"])
    h2 = np.asarray(res2["h"])
    ax.stem(
        np.arange(len(h1)) / float(sps),
        h1,
        linefmt="C0-",
        markerfmt="C0o",
        basefmt=" ",
        label="h1 (dispersivo)",
    )
    ax.stem(
        np.arange(len(h2)) / float(sps) + 0.04,
        h2,
        linefmt="C1--",
        markerfmt="C1s",
        basefmt=" ",
        label="h2 (exponencial 3 Ts)",
    )
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_title("Resposta Impulsional dos Canais h[n]")
    ax.set_xlabel("Atraso (t / Ts)")
    ax.set_ylabel("Ganho por amostra")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Resposta em frequência |H(f)| em dB
    ax = axs[0, 1]
    freqs = np.asarray(res1["freqs"])
    ax.plot(freqs, np.asarray(res1["mag_db"]), "C0-", label="|H1(f)| (dispersivo)")
    ax.plot(freqs, np.asarray(res2["mag_db"]), "C1-", label="|H2(f)| (exponencial)")
    ax.axvline(bw_sinal, color="purple", linestyle="-.", label=f"±B_RRC = ±{bw_sinal:.0f} Hz")
    ax.axvline(-bw_sinal, color="purple", linestyle="-.")
    ax.set_title("Resposta em Amplitude dos Canais |H(f)|")
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Resposta combinada (p * h * p) nos instantes de símbolo
    ax = axs[1, 0]
    for res, cor, rotulo in [(res1, "C0", "h1"), (res2, "C1", "h2")]:
        g_tot = np.asarray(res["g_total"])
        atraso_base = int(res["atraso_rrc_total"])
        t_g = (np.arange(len(g_tot)) - atraso_base) / float(sps)
        t_sym = (np.asarray(res["indices_sym"]) - atraso_base) / float(sps)
        taps_sym = np.asarray(res["taps_sym"])
        ax.plot(t_g, g_tot, f"{cor}-", alpha=0.7, label=f"p * {rotulo} * p")
        ax.plot(t_sym, taps_sym, f"{cor}o", markersize=5, label=f"Amostras k·Ts ({rotulo})")
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_xlim(-4.5, 6.5)
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, y_max * 1.2)
    ax.set_title("Resposta Combinada TX + Canal + RX (Violação de Nyquist)")
    ax.set_xlabel("Tempo relativo (t / Ts)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    # 4. Sinal no tempo antes e depois dos canais (primeiros 12 bits)
    ax = axs[1, 1]
    k_vis = min(12, n_bits)
    n_vis = k_vis * sps
    t_ms = np.arange(n_vis) * ta * 1e3
    s_ref = sinal_tx_full[atraso_tx : atraso_tx + n_vis]
    y1 = np.asarray(res1["sinal_rx_canal"])[atraso_tx : atraso_tx + n_vis]
    y2 = np.asarray(res2["sinal_rx_canal"])[atraso_tx : atraso_tx + n_vis]
    ax.plot(t_ms, s_ref, "k--", linewidth=1.2, label="TX original s[n]")
    ax.plot(t_ms, y1, "C0-o", markersize=3, alpha=0.85, label="Após h1")
    ax.plot(t_ms, y2, "C1-s", markersize=3, alpha=0.85, label="Após h2")
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_title(f"Sinal na Saída dos Canais (primeiros {k_vis} bits)")
    ax.set_xlabel("Tempo (ms)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 5 e 6. Amostras pós-filtro casado sem equalizador (dispersão dos símbolos)
    n_plot_sym = min(400, n_bits)
    titulos_sub = ["Canal 1 (Dispersivo)", "Canal 2 (Exponencial)"]
    for col, res, cor, titulo_sub in zip([0, 1], [res1, res2], ["C0", "C1"], titulos_sub):
        ax = axs[2, col]
        r_sym = np.asarray(res["r_simbolos"])[:n_plot_sym]
        ax.plot(np.arange(n_plot_sym), r_sym, f"{cor}.", markersize=4, label="r[k·N_sps] (sem eq.)")
        ax.axhline(+amplitude, color="C3", linestyle="--", linewidth=1.0, label="Referência ideal ±A")
        ax.axhline(-amplitude, color="C3", linestyle="--", linewidth=1.0)
        ax.axhline(0.0, color="gray", linewidth=0.8)
        ax.set_title(f"Pós-Casado sem Eq. — {titulo_sub}")
        ax.set_xlabel("Índice do símbolo k")
        ax.set_ylabel("Amplitude amostrada")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(salvar_figura, dpi=150)
    print(f"\nFigura salva em: {salvar_figura.resolve()}")

    if mostrar_grafico:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulação da Tarefa 2 do Trabalho T8 (canais dispersivo e exponencial)."
    )
    parser.add_argument("--rb", type=float, default=1000.0, help="Taxa de bits em bps (padrão: 1000).")
    parser.add_argument("--alpha", type=float, default=0.5, help="Roll-off do RRC em [0, 1] (padrão: 0.5).")
    parser.add_argument("--n-bits", type=int, default=100_000, help="Número de bits aleatórios (padrão: 100000).")
    parser.add_argument("--span", type=int, default=8, help="Meia-largura do RRC em Ts (padrão: 8).")
    parser.add_argument("--amplitude", type=float, default=1.0, help="Amplitude polar (padrão: 1.0).")
    parser.add_argument(
        "--tau-ts",
        type=float,
        default=1.0,
        help="Constante de decaimento tau do canal exponencial em múltiplos de Ts (padrão: 1.0).",
    )
    parser.add_argument(
        "--normalizar-canais",
        action="store_true",
        help="Se definido, normaliza ||h||_2 = 1 para ambos os canais.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória para reprodutibilidade.")
    parser.add_argument(
        "--saida-fig",
        type=Path,
        default=Path(__file__).with_name("t8_tarefa2_resultados.png"),
        help="Caminho da figura PNG de saída.",
    )
    parser.add_argument("--no-show", action="store_true", help="Apenas salva o PNG sem abrir janela gráfica.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sps = 2  # 4x em relação a Rb/2 -> fs = 2 * Rb

    rng = np.random.default_rng(args.seed)
    bits = rng.integers(0, 2, size=args.n_bits)
    _, pulso_rrc = gerar_pulso_rrc(
        alpha=args.alpha, sps=sps, span_simbolos=args.span, normalizar_energia=True
    )
    _, _, sinal_tx_full = transmitir_polar_rrc(
        bits=bits, pulso_rrc=pulso_rrc, sps=sps, amplitude=args.amplitude
    )

    h1 = criar_canal_dispersivo(normalizar=args.normalizar_canais)
    h2 = criar_canal_exponencial(
        sps=sps,
        comprimento_ts=3.0,
        tau_ts=args.tau_ts,
        normalizar=args.normalizar_canais,
    )

    res1 = avaliar_canal(
        nome="Canal 1: Dispersivo [1.0, -0.5, 0.3, -0.2, 0.095]",
        h=h1,
        sinal_tx_full=sinal_tx_full,
        pulso_rrc=pulso_rrc,
        bits=bits,
        sps=sps,
        rb=args.rb,
        alpha=args.alpha,
        span_simbolos=args.span,
    )
    res2 = avaliar_canal(
        nome=f"Canal 2: Exponencial (3 Ts, tau={args.tau_ts:.2f} Ts)",
        h=h2,
        sinal_tx_full=sinal_tx_full,
        pulso_rrc=pulso_rrc,
        bits=bits,
        sps=sps,
        rb=args.rb,
        alpha=args.alpha,
        span_simbolos=args.span,
    )

    print("=" * 72)
    print(f"T8 TAREFA 2 — ANÁLISE DOS CANAIS (Rb={args.rb:.1f} bps, alpha={args.alpha:.2f}, N_sps={sps})")
    print("=" * 72)
    imprimir_resumo(res1, args.n_bits)
    imprimir_resumo(res2, args.n_bits)

    plotar_resultados(
        res1=res1,
        res2=res2,
        sinal_tx_full=sinal_tx_full,
        sps=sps,
        rb=args.rb,
        alpha=args.alpha,
        amplitude=args.amplitude,
        span_simbolos=args.span,
        n_bits=args.n_bits,
        salvar_figura=args.saida_fig,
        mostrar_grafico=not args.no_show,
    )


if __name__ == "__main__":
    main()
