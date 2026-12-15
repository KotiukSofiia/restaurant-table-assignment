#!/usr/bin/env bash
# Повне відтворення результатів статті. Запуск із кореня репозиторію.
set -euo pipefail
cd "$(dirname "$0")/.."
PROCS="${PROCS:-2}"
COMMON="--seeds 30 --seed0 1000 --w 2,1,0.2 --opt-limit 60 --procs $PROCS"
rm -f results/res_A.jsonl results/res_B.jsonl results/res_short.jsonl

# Основний експеримент: зали S, M, L; навантаження 0,6 / 0,9 / 1,2
python3 src/table_sim.py --out results/res_A.jsonl --dist A $COMMON
# Чутливість до розподілу розмірів груп
python3 src/table_sim.py --out results/res_B.jsonl --dist B --halls M,L --profiles 0.9 $COMMON
# Чутливість до тривалості візиту
python3 src/table_sim.py --out results/res_short.jsonl --dist A --dur short --halls M,L --profiles 0.9 $COMMON
# Статистика і рисунки
python3 src/analyze.py --dir results
