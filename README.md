# NAS Multiobjetivo — Busca de Arquitetura Neural com NSGA-II

Este notebook implementa e compara diferentes estratégias de **Neural Architecture Search (NAS)** aplicadas a CNNs, com foco na otimização multiobjetivo via **NSGA-II**.

## Objetivo

Em vez de buscar "a melhor CNN" com base em uma única métrica, o notebook trata o problema como uma otimização com **3 objetivos simultâneos**:

- **Acurácia** (maximizar)
- **Número de parâmetros** (minimizar)
- **Tempo de inferência** (minimizar)

O resultado não é uma única arquitetura, mas um conjunto de soluções não-dominadas — a **fronteira de Pareto** — representando diferentes trade-offs entre precisão, tamanho e velocidade.

## Métodos comparados

| Método | Tipo | Descrição |
|---|---|---|
| **Baseline** (Tiny/Small/Medium/Large/XLarge) | Fixo | Arquiteturas pré-definidas manualmente, de referência |
| **AG** (Algoritmo Genético) | Single-Objective | Busca guiada por fitness escalar |
| **PBIL** | Single-Objective | Otimização baseada em distribuição de probabilidade |
| **Optuna** | Single-Objective | Otimização bayesiana de hiperparâmetros |
| **NSGA-II** | Multi-Objective | Otimização por dominância de Pareto + crowding distance |

## Estrutura do notebook

1. **Núcleo do NSGA-II** — funções fundamentais: `objectives()`, `dominates()`, `fast_nondominated_sort()`, `crowding_distance()`, `nsga2_select()`, `nsga2_tournament()`.
2. **Loop principal do NSGA-II** — `nsga2_search()`, que evolui uma população de CNNs por N gerações, retornando a fronteira de Pareto final.
3. **Algoritmos de comparação** — implementações de AG, PBIL e busca via Optuna, usando um fitness escalar único.
4. **Avaliação e comparação** — tabela e gráficos comparando todos os métodos nos 3 eixos (acurácia, parâmetros, inferência).

## Como o NSGA-II funciona (resumo)

A cada geração, o algoritmo:
1. Calcula o **rank de dominância** (quem pertence ao Front 0, 1, 2...) e a **crowding distance** (diversidade) da população atual.
2. Seleciona pais via **torneio binário** (menor rank vence; empate é resolvido por maior crowding distance).
3. Gera filhos via **crossover + mutação**.
4. Junta pais e filhos (população 2×) e aplica `nsga2_select()` para escolher quem sobrevive à próxima geração.

Ao final, retorna o **Front 0** da última geração — um conjunto de arquiteturas ótimas, cada uma representando um compromisso diferente entre os 3 objetivos.

## Parâmetros de configuração

```python
POP_SIZE    = 16     # tamanho da população (AG, PBIL, NSGA-II)
GENERATIONS = 12     # número de gerações
N_TRIALS    = 32      # trials do Optuna
MAX_PARAMS  = 500_000 # teto de parâmetros permitido no espaço de busca
MIN_ACC     = 90.0    # piso mínimo de acurácia aceitável
```

> `POP_SIZE` e `GENERATIONS` são compartilhados entre AG, PBIL e NSGA-II para garantir uma comparação de orçamento computacional justa entre os métodos.

## Principais resultados

- O NSGA-II encontrou arquiteturas que **dominam completamente** (superam em todos os objetivos simultaneamente) os baselines equivalentes — por exemplo, uma rede com metade dos parâmetros do baseline "Small" e ainda assim mais precisa.
- Comparado aos métodos single-objective (Optuna, AG), o NSGA-II é competitivo em cada objetivo isoladamente, mas com a vantagem de entregar **múltiplas soluções de trade-off numa única execução**, em vez de uma resposta fixa.

## Requisitos

```
python >= 3.9
numpy
pandas
matplotlib
torch (ou o framework usado para treinar as CNNs)
optuna
```

## Estrutura de saída

O `nsga2_search()` retorna:
- `pareto_final_cfgs`, `pareto_final_objs` — arquiteturas e objetivos do Front 0 final
- `pareto_init_cfgs`, `pareto_init_objs` — Front 0 da população inicial aleatória (baseline de comparação)
- `history` — dicionário com a evolução por geração (`best_acc`, `min_par`, `min_inf`, `n_pareto`, `hv`)
