#!/usr/bin/env bash
# Usage: DATASET=/data/insplad-seg bash scripts/run_experiments.sh [phase ...]
# Phases, in order: materialize adn2 anomalib rdpp yolo evaluate postprocess select select_config
# qualitative. The split manifests are versioned in experiments/splits (phase split regenerates them).
set -euo pipefail

DATASET=${DATASET:?set DATASET to the dataset root, e.g. /data/insplad-seg}
CLASSES=${CLASSES:-"glass-insulator lightning-rod-suspension polymer-insulator-upper-shackle vari-grip yoke-suspension"}
REPO_PY=${REPO_PY:-.venv/bin/python}
EXPERIMENTS_PY=${EXPERIMENTS_PY:-.venv-experiments/bin/python}
NUM_WORKERS=${NUM_WORKERS:-0}
RESULTS=${RESULTS:-results}
ADN2_OPTIONS="plain fn012 fn0 c19 fn012_c19"
BASELINES="patchcore dinomaly cflow efficient_ad rdpp"
EXPORT_VARIANTS="plain flips reflect"
ADN2_VARIANTS="hflip flips reflect replicate reflect+hflip reflect+flips replicate+hflip replicate+flips"
PHASES=${*:-"materialize adn2 anomalib rdpp yolo evaluate postprocess select select_config qualitative"}

DATASET_NAME=$(basename "$DATASET")
SPLITS=experiments/splits
COMMON="--dataset_name $DATASET_NAME --splits_root data_splits --results $RESULTS"

cd "$(dirname "$0")/.."
mkdir -p logs

run() {
    local name=$1
    shift
    echo "== $name ($(date '+%F %T'))"
    "$@" 2>&1 | tee "logs/$name.log"
}

for phase in $PHASES; do
    case $phase in
        split)
            run split "$REPO_PY" -m experiments.make_split --dataset "$DATASET" --classes $CLASSES \
                --splits "$SPLITS" --overwrite ;;
        materialize)
            run materialize "$REPO_PY" -m experiments.materialize --dataset "$DATASET" \
                --classes $CLASSES --splits "$SPLITS" ;;
        adn2)
            run adn2-plain "$REPO_PY" -m experiments.run_adn2 $COMMON --classes $CLASSES \
                --option plain --variants plain $ADN2_VARIANTS
            for option in $ADN2_OPTIONS; do
                [ "$option" = plain ] && continue
                run "adn2-$option" "$REPO_PY" -m experiments.run_adn2 $COMMON --classes $CLASSES \
                    --option "$option" --image_head_from "$RESULTS/adn2-plain/runs"
            done ;;
        anomalib)
            # PatchCore keeps at most as many training images as glass-insulator (1104), the
            # largest class after yoke-suspension, so that its memory bank fits in GPU memory.
            run patchcore "$EXPERIMENTS_PY" -m experiments.run_anomalib $COMMON --classes $CLASSES \
                --methods patchcore --variants $EXPORT_VARIANTS --max_train_images 1104 \
                --work_dir "$RESULTS/anomalib_work" --num_workers "$NUM_WORKERS"
            run anomalib "$EXPERIMENTS_PY" -m experiments.run_anomalib $COMMON --classes $CLASSES \
                --methods dinomaly cflow efficient_ad --variants $EXPORT_VARIANTS --mvtec_budget \
                --work_dir "$RESULTS/anomalib_work" --num_workers "$NUM_WORKERS" ;;
        rdpp)
            run rdpp "$EXPERIMENTS_PY" -m experiments.run_rdpp $COMMON --classes $CLASSES \
                --variants $EXPORT_VARIANTS --mvtec_budget --work_dir "$RESULTS/rdpp_work" \
                --num_workers "$NUM_WORKERS" ;;
        yolo)
            run yolo "$EXPERIMENTS_PY" -m experiments.run_yolo --dataset "$DATASET" $COMMON \
                --classes $CLASSES --splits "$SPLITS" --work_dir "$RESULTS/yolo_work" \
                --workers "$NUM_WORKERS" ;;
        evaluate)
            run evaluate "$REPO_PY" -m experiments.evaluate_maps $COMMON ;;
        postprocess)
            run postprocess "$REPO_PY" -m experiments.postprocess_maps $COMMON --methods adn2-plain \
                $(for variant in $ADN2_VARIANTS; do echo "adn2-plain+$variant"; done) ;;
        select)
            run select "$REPO_PY" -m experiments.select_variant --results "$RESULTS" \
                --methods adn2-plain ;;
        select_config)
            run select_config "$REPO_PY" -m experiments.select_config $COMMON --methods $BASELINES \
                adn2-plain --variants plain
            run select_config-adn2 "$REPO_PY" -m experiments.select_config $COMMON --methods \
                $(for option in $ADN2_OPTIONS; do echo "adn2-$option"; done) --name adn2 \
                --variants plain ;;
        qualitative)
            run qualitative "$REPO_PY" -m experiments.qualitative $COMMON ;;
        *)
            echo "unknown phase: $phase" >&2
            exit 1 ;;
    esac
done
