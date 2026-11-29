"""Simulador da Tarefa 3 do Trabalho T8 (Comunicações I).

Projeta equalizadores FIR Zero-Forcing (ZF) com número variável de coeficientes
(por padrão: 3, 7 e 11) para os canais da Tarefa 2 (dispersivo h1 e exponencial
h2 de comprimento 3 Ts), exibindo a resposta combinada canal + equalizador no
tempo e na frequência, a redução da ISI e as amostras recuperadas.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from t8_tarefa1 import gerar_pulso_rrc, transmitir_polar_rrc
from t8_tarefa2 import avaliar_canal, criar_canal_dispersivo, criar_canal_exponencial


def montar_matriz_convolucao(h: np.ndarray, n_taps: int) -> np.ndarray:
    """Constrói a matriz de convolução Toeplitz H de dimensão (L + N - 1) x N."""
    if n_taps < 1:
        raise ValueError("n_taps deve ser >= 1.")
    l_canal = len(h)
    m_linhas = l_canal + n_taps - 1
    matriz_h = np.zeros((m_linhas, n_taps), dtype=float)
    for col in range(n_taps):
        matriz_h[col : col + l_canal, col] = h
    return matriz_h


def projetar_equalizador_zf(
    h: np.ndarray,
    n_taps: int,
    atraso: int | None = None,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Calcula coeficientes FIR ZF via mínimos quadrados: min ||H w - e_d||_2.

    Args:
        h: Resposta impulsional do canal.
        n_taps: Número de coeficientes do equalizador FIR.
        atraso: Índice d do impulso desejado na saída combinada. Se None, busca
            o atraso que minimiza o erro residual ||h * w - delta[n - d]||_2.

    Returns:
        Tupla (w_zf, atraso_escolhido, resposta_combinada).
    """
    matriz_h = montar_matriz_convolucao(h, n_taps)
    m_linhas = matriz_h.shape[0]

    if atraso is not None:
        if not 0 <= atraso < m_linhas:
            raise ValueError(f"atraso deve estar entre 0 e {m_linhas - 1}.")
        alvo = np.zeros(m_linhas, dtype=float)
        alvo[atraso] = 1.0
        w_zf, *_ = np.linalg.lstsq(matriz_h, alvo, rcond=None)
        return w_zf, atraso, np.convolve(h, w_zf, mode="full")

    melhor_erro = np.inf
    melhor_w = np.zeros(n_taps, dtype=float)
    melhor_d = 0
    for d in range(m_linhas):
        alvo = np.zeros(m_linhas, dtype=float)
        alvo[d] = 1.0
        w_cand, *_ = np.linalg.lstsq(matriz_h, alvo, rcond=None)
        erro = float(np.linalg.norm(matriz_h @ w_cand - alvo))
        if erro < melhor_erro - 1e-12:
            melhor_erro = erro
            melhor_w = w_cand
            melhor_d = d

    return melhor_w, melhor_d, np.convolve(h, melhor_w, mode="full")


def resposta_frequencia(h: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Avalia a resposta em frequência discreta H(e^{j 2 pi f / fs})."""
    omega = 2.0 * np.pi * freqs / fs
    n_idx = np.arange(len(h))[:, None]
    return np.sum(h[:, None] * np.exp(-1j * n_idx * omega[None, :]), axis=0)


def avaliar_zf_no_enlace(
    h: np.ndarray,
    n_taps: int,
    sinal_tx_full: np.ndarray,
    pulso_rrc: np.ndarray,
    bits: np.ndarray,
    sps: int,
    rb: float,
    alpha: float,
    span_simbolos: int,
) -> dict[str, object]:
    """Projeta o equalizador ZF com `n_taps` e mede a resposta combinada e ISI."""
    fs = 4.0 * (rb / 2.0)
    n_bits = len(bits)

    w_zf, atraso_eq, h_comb = projetar_equalizador_zf(h, n_taps=n_taps)

    # Erro em relação ao impulso unitário ideal delta[n - atraso_eq].
    alvo = np.zeros_like(h_comb)
    alvo[atraso_eq] = 1.0
    erro_impulso_l2 = float(np.linalg.norm(h_comb - alvo))
    max_isi_comb = float(np.max(np.abs(np.delete(h_comb, atraso_eq))))
    ganho_ruido_eq = float(np.sum(w_zf ** 2))
    ganho_ruido_db = 10.0 * np.log10(max(ganho_ruido_eq, 1e-15))

    # Cadeia completa: TX (RRC) -> Canal -> Equalizador ZF -> Filtro Casado (RRC).
    sinal_rx_canal = np.convolve(sinal_tx_full, h, mode="full")
    sinal_eq = np.convolve(sinal_rx_canal, w_zf, mode="full")
    rx_casado_full = np.convolve(sinal_eq, pulso_rrc, mode="full")

    atraso_total = 2 * span_simbolos * sps + atraso_eq
    r_simbolos = rx_casado_full[atraso_total : atraso_total + n_bits * sps : sps]
    erros_com_eq = int(np.sum((r_simbolos >= 0.0).astype(int) != bits))

    # Resposta combinada total na taxa de símbolo após filtro casado.
    g_total = np.convolve(np.convolve(pulso_rrc, h_comb, mode="full"), pulso_rrc, mode="full")
    meia_janela = min(8, atraso_total // sps)
    indices_sym = atraso_total + np.arange(-meia_janela, meia_janela + 1) * sps
    indices_validos = indices_sym[(indices_sym >= 0) & (indices_sym < len(g_total))]
    taps_sym = g_total[indices_validos]
    pos_cursor = int(np.where(indices_validos == atraso_total)[0][0])

    c0 = float(taps_sym[pos_cursor])
    isi_sym = np.delete(taps_sym, pos_cursor)
    soma_abs_isi = float(np.sum(np.abs(isi_sym)))
    energia_isi = float(np.sum(isi_sym ** 2))
    sir_isi_db = 10.0 * np.log10((c0 ** 2) / max(energia_isi, 1e-15))
    abertura_pior_caso = float(abs(c0) - soma_abs_isi)

    freqs = np.linspace(-fs / 2.0, fs / 2.0, 2048)
    h_comb_f = resposta_frequencia(h_comb, freqs=freqs, fs=fs)
    mag_comb_db = 20.0 * np.log10(np.maximum(np.abs(h_comb_f), 1e-12))

    bw_sinal = 0.5 * rb * (1.0 + alpha)
    em_banda = np.abs(freqs) <= bw_sinal
    variacao_banda_db = float(np.max(mag_comb_db[em_banda]) - np.min(mag_comb_db[em_banda]))

    return {
        "n_taps": n_taps,
        "w_zf": w_zf,
        "atraso_eq": atraso_eq,
        "h_comb": h_comb,
        "erro_impulso_l2": erro_impulso_l2,
        "max_isi_comb": max_isi_comb,
        "ganho_ruido_eq": ganho_ruido_eq,
        "ganho_ruido_db": ganho_ruido_db,
        "r_simbolos": r_simbolos,
        "erros_com_eq": erros_com_eq,
        "c0": c0,
        "soma_abs_isi": soma_abs_isi,
        "abertura_pior_caso": abertura_pior_caso,
        "sir_isi_db": sir_isi_db,
        "freqs": freqs,
        "mag_comb_db": mag_comb_db,
        "variacao_banda_db": variacao_banda_db,
    }


def imprimir_resultados_canal(
    titulo: str,
    res_sem_eq: dict[str, object],
    resultados_zf: list[dict[str, object]],
    n_bits: int,
) -> None:
    """Imprime tabela comparativa do canal sem equalização e com ZF para cada N."""
    print("\n" + "=" * 86)
    print(titulo)
    print("=" * 86)
    print(
        f"Sem equalizador : variacao |H(f)| = {res_sem_eq['variacao_banda_db']:5.2f} dB | "
        f"c0 = {res_sem_eq['c0']:+.4f} | sum|ISI| = {res_sem_eq['soma_abs_isi']:.4f} | "
        f"abertura = {res_sem_eq['abertura_pior_caso']:+.4f} | SIR = {res_sem_eq['sir_isi_db']:5.2f} dB"
    )
    for res in resultados_zf:
        w_zf = np.asarray(res["w_zf"])
        h_comb = np.asarray(res["h_comb"])
        print(
            f"\n[ZF N={res['n_taps']:2d}, d={res['atraso_eq']}] "
            f"||h*w - delta||_2 = {res['erro_impulso_l2']:.5f} | "
            f"max|ISI(h*w)| = {res['max_isi_comb']:.5f} | "
            f"||w||^2 = {res['ganho_ruido_eq']:.4f} ({res['ganho_ruido_db']:+.2f} dB)"
        )
        print(
            f"  Pós-casado : variacao |H·W| = {res['variacao_banda_db']:5.2f} dB | "
            f"c0 = {res['c0']:+.4f} | sum|ISI| = {res['soma_abs_isi']:.5f} | "
            f"abertura = {res['abertura_pior_caso']:+.4f} | SIR = {res['sir_isi_db']:5.2f} dB | "
            f"erros = {res['erros_com_eq']}/{n_bits}"
        )
        print("  w_ZF       : " + ", ".join(f"{v:+.4f}" for v in w_zf))
        print("  h * w_ZF   : " + ", ".join(f"{v:+.4f}" for v in h_comb[: min(12, len(h_comb))]))


def plotar_resultados(
    res1_sem: dict[str, object],
    res2_sem: dict[str, object],
    lista_zf1: list[dict[str, object]],
    lista_zf2: list[dict[str, object]],
    rb: float,
    alpha: float,
    amplitude: float,
    n_bits: int,
    salvar_figura: Path,
    mostrar_grafico: bool,
) -> None:
    """Plota resposta combinada (tempo e frequência) e amostras recuperadas."""
    fs = 4.0 * (rb / 2.0)
    bw_sinal = 0.5 * rb * (1.0 + alpha)
    cores = ["C0", "C2", "C3", "C4", "C5"]

    fig, axs = plt.subplots(3, 2, figsize=(13, 10.5))
    fig.suptitle(
        f"T8 Tarefa 3 — Equalizadores FIR Zero-Forcing (Rb={rb:.0f} bps, α={alpha:.2f}, fs={fs:.0f} Hz)",
        fontsize=12,
        fontweight="bold",
    )

    pares = [
        (0, "Canal 1 (Dispersivo h1)", res1_sem, lista_zf1),
        (1, "Canal 2 (Exponencial h2)", res2_sem, lista_zf2),
    ]

    for col, titulo_canal, res_sem, lista_zf in pares:
        # 1. Resposta combinada canal + equalizador no tempo: (h * w_ZF)[n]
        ax = axs[0, col]
        h_orig = np.asarray(res_sem["h"])
        ax.plot(np.arange(len(h_orig)), h_orig, "k--o", markersize=4, alpha=0.6, label="Canal puro h[n]")
        for idx, res in enumerate(lista_zf):
            h_comb = np.asarray(res["h_comb"])
            cor = cores[idx % len(cores)]
            ax.plot(
                np.arange(len(h_comb)),
                h_comb,
                f"{cor}-s",
                markersize=3.5,
                alpha=0.85,
                label=f"h * w_ZF (N={res['n_taps']})",
            )
        ax.axhline(0.0, color="gray", linewidth=0.8)
        ax.set_xlim(-0.5, min(14.5, max(len(np.asarray(r["h_comb"])) for r in lista_zf) - 0.5))
        ax.set_title(f"Resposta Combinada (h * w_ZF) — {titulo_canal}")
        ax.set_xlabel("Atraso da amostra n (Ta)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        # 2. Resposta combinada em frequência: |H(f) * W_ZF(f)| em dB
        ax = axs[1, col]
        freqs = np.asarray(res_sem["freqs"])
        ax.plot(freqs, np.asarray(res_sem["mag_db"]), "k--", linewidth=1.3, label="|H(f)| (sem eq.)")
        for idx, res in enumerate(lista_zf):
            cor = cores[idx % len(cores)]
            ax.plot(
                freqs,
                np.asarray(res["mag_comb_db"]),
                color=cor,
                linewidth=1.4,
                label=f"|H·W_ZF| (N={res['n_taps']})",
            )
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax.axvline(bw_sinal, color="purple", linestyle="-.", label=f"±B_RRC = ±{bw_sinal:.0f} Hz")
        ax.axvline(-bw_sinal, color="purple", linestyle="-.")
        ax.set_title(f"Resposta em Frequência Combinada — {titulo_canal}")
        ax.set_xlabel("Frequência (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        # 3. Amostras pós-casado antes e depois do maior equalizador ZF
        ax = axs[2, col]
        n_plot = min(300, n_bits)
        res_melhor = lista_zf[-1]
        r_antes = np.asarray(res_sem["r_simbolos"])[:n_plot]
        r_depois = np.asarray(res_melhor["r_simbolos"])[:n_plot]
        ax.plot(np.arange(n_plot), r_antes, "o", color="gray", markersize=3, alpha=0.45, label="Sem equalizador")
        ax.plot(
            np.arange(n_plot),
            r_depois,
            ".",
            color="C2",
            markersize=4.5,
            label=f"Com ZF (N={res_melhor['n_taps']})",
        )
        ax.axhline(+amplitude, color="C3", linestyle="--", linewidth=1.0, label="Níveis ideais ±A")
        ax.axhline(-amplitude, color="C3", linestyle="--", linewidth=1.0)
        ax.set_title(f"Pós-Casado: Antes vs. Depois — {titulo_canal}")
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
        description="Simulação da Tarefa 3 do Trabalho T8 (equalizadores FIR ZF)."
    )
    parser.add_argument(
        "--taps",
        type=int,
        nargs="+",
        default=[3, 7, 11],
        help="Lista de tamanhos (número de coeficientes) dos equalizadores FIR ZF (padrão: 3 7 11).",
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
        default=Path(__file__).with_name("t8_tarefa3_resultados.png"),
        help="Caminho da figura PNG de saída.",
    )
    parser.add_argument("--no-show", action="store_true", help="Apenas salva o PNG sem abrir janela gráfica.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sps = 2  # 4x em relação a Rb/2 -> fs = 2 * Rb
    taps_ordenados = sorted(set(args.taps))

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

    res1_sem = avaliar_canal(
        nome="Canal 1: Dispersivo",
        h=h1,
        sinal_tx_full=sinal_tx_full,
        pulso_rrc=pulso_rrc,
        bits=bits,
        sps=sps,
        rb=args.rb,
        alpha=args.alpha,
        span_simbolos=args.span,
    )
    res2_sem = avaliar_canal(
        nome="Canal 2: Exponencial",
        h=h2,
        sinal_tx_full=sinal_tx_full,
        pulso_rrc=pulso_rrc,
        bits=bits,
        sps=sps,
        rb=args.rb,
        alpha=args.alpha,
        span_simbolos=args.span,
    )

    lista_zf1 = [
        avaliar_zf_no_enlace(
            h=h1,
            n_taps=n_taps,
            sinal_tx_full=sinal_tx_full,
            pulso_rrc=pulso_rrc,
            bits=bits,
            sps=sps,
            rb=args.rb,
            alpha=args.alpha,
            span_simbolos=args.span,
        )
        for n_taps in taps_ordenados
    ]
    lista_zf2 = [
        avaliar_zf_no_enlace(
            h=h2,
            n_taps=n_taps,
            sinal_tx_full=sinal_tx_full,
            pulso_rrc=pulso_rrc,
            bits=bits,
            sps=sps,
            rb=args.rb,
            alpha=args.alpha,
            span_simbolos=args.span,
        )
        for n_taps in taps_ordenados
    ]

    imprimir_resultados_canal(
        titulo="CANAL 1 — DISPERSIVO h1 = [1.0, -0.5, 0.3, -0.2, 0.095]",
        res_sem_eq=res1_sem,
        resultados_zf=lista_zf1,
        n_bits=args.n_bits,
    )
    imprimir_resultados_canal(
        titulo=f"CANAL 2 — EXPONENCIAL (3 Ts, tau={args.tau_ts:.2f} Ts)",
        res_sem_eq=res2_sem,
        resultados_zf=lista_zf2,
        n_bits=args.n_bits,
    )

    plotar_resultados(
        res1_sem=res1_sem,
        res2_sem=res2_sem,
        lista_zf1=lista_zf1,
        lista_zf2=lista_zf2,
        rb=args.rb,
        alpha=args.alpha,
        amplitude=args.amplitude,
        n_bits=args.n_bits,
        salvar_figura=args.saida_fig,
        mostrar_grafico=not args.no_show,
    )


if __name__ == "__main__":
    main()
