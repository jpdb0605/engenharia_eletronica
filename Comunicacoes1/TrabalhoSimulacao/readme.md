# Trabalho de Simulação — T8. Equalização: ZF (Comunicações I)

Simulador discreto em banda base desenvolvido em Python para análise de desempenho de equalizadores lineares e adaptativos (**ZF**, **MMSE** e **LMS**) na mitigação de interferência intersimbólica (ISI) e avaliação do compromisso com a amplificação de ruído (*Noise Enhancement*).

**Autores:**
* Allan Baruque
* João Pedro Duarte
* Otávio Braga

---

## Estrutura do Repositório

O projeto está modularizado em quatro scripts correspondentes às etapas do enunciado (cada módulo importa e reutiliza as funções dos anteriores):

* `t8_tarefa1.py`: Geração de sequência binária polar NRZ, formatação por pulso Root Raised Cosine (RRC) amostrado a $f_s = 4 \cdot (R_b/2) = 2R_b$, validação do critério de Nyquist pós-filtro casado e comparação da Densidade Espectral de Potência (DEP via Welch) com o modelo teórico.
* `t8_tarefa2.py`: Aplicação de dois canais dispersivos de referência — $h_1 = [1{,}0,\; -0{,}5,\; 0{,}3,\; -0{,}2,\; 0{,}095]$ e um canal exponencial de duração $3\,T_s$ — avaliando resposta em frequência $|H(f)|$, violação de Nyquist e espalhamento de símbolos sem equalização.
* `t8_tarefa3.py`: Projeto de equalizadores FIR *Zero-Forcing* (ZF) via mínimos quadrados com número variável de coeficientes ($N \in \{3, 7, 11\}$), exibindo a resposta combinada no tempo ($h * w_{\text{ZF}}$), a planificação espectral ($|H(f)W_{\text{ZF}}(f)|$) e a recuperação dos símbolos.
* `t8_tarefa4.py`: Comparação completa entre **Sem Equalizador**, **ZF**, **FSE-MMSE** e **LMS** por meio de diagramas de olho antes/depois da equalização, curvas de $\text{BER} \times E_b/N_0$ (Monte Carlo com $10^5$ bits) e quantificação da perda de SNR do ZF em função de $N$ (incluindo o Canal B de Proakis com nulo espectral).

---

## Requisitos e Instalação

O código utiliza Python 3.10+ e a pilha científica padrão (`numpy`, `scipy` e `matplotlib`). Para instalar as dependências:

```bash
pip install numpy scipy matplotlib

git clone [https://github.com/jpdb0605/engenharia_eletronica.git](https://github.com/jpdb0605/engenharia_eletronica.git)
cd engenharia_eletronica/Comunicacoes1/TrabalhoSimulacao
```
## Rodando os códigos
```bash
# Tarefa 1: Transmissão Polar + RRC, Critério de Nyquist e DEP (Welch vs. Teoria)
python t8_tarefa1.py

# Tarefa 2: Resposta em Frequência e Distorção dos Canais Dispersivos
python t8_tarefa2.py

# Tarefa 3: Equalizadores FIR Zero-Forcing (N = 3, 7, 11)
python t8_tarefa3.py

# Tarefa 4: Diagramas de Olho, Curvas BER x Eb/N0 e Amplificação de Ruído
python t8_tarefa4.py

# Executar Todas as Tarefas em Sequência (sem abrir janelas gráficas)
python t8_tarefa1.py --no-show && \
python t8_tarefa2.py --no-show && \
python t8_tarefa3.py --no-show && \
python t8_tarefa4.py --no-show
```

## Parâmetros Configuráveis (CLI via `argparse`)

Todos os scripts aceitam argumentos via linha de comando para facilitar testes e alterações ao vivo (consulte todas as opções de cada módulo com `python t8_tarefaX.py --help`):

### 1. Parâmetros Gerais (comuns aos 4 scripts)
* `--rb` (padrão: `1000.0`): Taxa de bits $R_b$ em bps (define $f_s = 4 \cdot (R_b/2) = 2R_b$).
* `--alpha` (padrão: `0.5`): Fator de decaimento (*roll-off*) $\alpha \in [0, 1]$ do pulso Root Raised Cosine (RRC).
* `--n-bits` (padrão: `100000`): Quantidade de bits aleatórios gerados na simulação de Monte Carlo.
* `--span` (padrão: `8`): Meia-largura do filtro RRC em períodos de símbolo $T_s$ (comprimento total de $2 \cdot \text{span} \cdot N_{\text{sps}} + 1$ amostras).
* `--amplitude` (padrão: `1.0`): Amplitude $A$ dos símbolos polares $\{-A, +A\}$.
* `--seed` (padrão: `42`): Semente do gerador pseudoaleatório para reprodutibilidade exata.
* `--no-show` (flag): Salva apenas os arquivos de imagem `.png`/`.jpg` em disco sem abrir janelas gráficas.

### 2. Parâmetros Específicos por Tarefa
* **`t8_tarefa1.py`:**
  * `--bits-exemplo` (padrão: `1011`): Sequência curta de bits (ex.: `100110`) para validar o exemplo teórico passo a passo.
  * `--plot-exemplo` (flag): Gera a figura da envoltória contínua e das amostras da sequência curta (ativado automaticamente se `--bits-exemplo` for informado).
  * `--saida-fig` / `--saida-fig-exemplo`: Caminhos de saída para os arquivos de imagem gerados.
* **`t8_tarefa2.py`, `t8_tarefa3.py` e `t8_tarefa4.py`:**
  * `--tau-ts` (padrão: `1.0`): Constante de tempo $\tau$ (em múltiplos de $T_s$) do canal de decaimento exponencial.
  * `--normalizar-canais` (flag): Normaliza a energia dos canais para $\|\mathbf{h}\|_2 = 1$.
* **`t8_tarefa3.py`:**
  * `--taps` (padrão: `3 7 11`): Lista de ordens $N$ (número de coeficientes) dos equalizadores FIR *Zero-Forcing* projetados.
* **`t8_tarefa4.py`:**
  * `--n-taps` (padrão: `11`): Número de coeficientes $N$ dos equalizadores nas curvas de BER e diagramas de olho.
  * `--ebn0-max` (padrão: `14.0`): Valor máximo de $E_b/N_0$ (em dB) varrido nas curvas de BER.
  * `--ebn0-olho` (padrão: `16.0`): Relação $E_b/N_0$ (em dB) fixada para traçar os diagramas de olho.
  * `--saida-olho` / `--saida-ber`: Caminhos de saída para as figuras dos diagramas de olho e das curvas de BER/ruído[cite: 4, 6, 8, 10].

# Exemplos práticos de passagem de parâmetros
```bash
python t8_tarefa1.py --bits-exemplo 100110 --alpha 0.35

python t8_tarefa2.py --tau-ts 1.8

python t8_tarefa3.py --alpha 0.25 --taps 3 9 15

python t8_tarefa4.py --n-taps 5 --ebn0-max 14 --ebn0-olho 16
```
