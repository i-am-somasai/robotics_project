#!/bin/bash

# Enhanced TextRefiner Training Script for base-to-new generalization
# This script uses the enhanced trainer with all modular improvements

# custom config
DATA=/content/datasets
TRAINER=EnhancedTextRefiner  # Use the enhanced trainer

DATASET=$1
SEED=$2

CFG=vit_b16_ep10_ctxv1_enhanced  # config file (use enhanced config)
CTP=end  # class token position (end or middle)
NCTX=4  # number of context tokens
CSC=False  # class-specific context (False or True)
SHOTS=16  # number of shots (1, 2, 4, 8, 16)

DIR=output/base2new/train_base/${DATASET}/${TRAINER}/${CFG}_${SHOTS}shots/nctx${NCTX}_csc${CSC}_ctp${CTP}/seed${SEED}/

if [ -d "$DIR" ]; then
    echo "Oops! The results exist at ${DIR} (so skip this job)"
else
    CUDA_VISIBLE_DEVICES=0 python train.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${DIR} \
    TRAINER.COOP.N_CTX ${NCTX} \
    TRAINER.COOP.CSC ${CSC} \
    TRAINER.COOP.CLASS_TOKEN_POSITION ${CTP} \
    DATASET.NUM_SHOTS ${SHOTS} \
    DATASET.SUBSAMPLE_CLASSES base \
    # Enhanced features (all toggleable)
    TRAINER.PROMPTKD.ADAPTIVE_CACHE True \
    TRAINER.PROMPTKD.CACHE_TOP_K 25 \
    TRAINER.PROMPTKD.USE_ATTENTION_AGG True \
    TRAINER.PROMPTKD.USE_CONTRASTIVE_ALIGN True \
    TRAINER.PROMPTKD.USE_ADAPTER True \
    TRAINER.PROMPTKD.TOKEN_PRUNING True \
    TRAINER.PROMPTKD.MULTI_LAYER_FUSION True \
    TRAINER.PROMPTKD.DEBUG_MODE False \
    TRAINER.PROMPTKD.LIGHTWEIGHT_MODE False \
    # Loss weights
    TRAINER.PROMPTKD.CLS_LOSS_WEIGHT 1.0 \
    TRAINER.PROMPTKD.ALIGN_LOSS_WEIGHT 1.0 \
    TRAINER.PROMPTKD.REG_LOSS_WEIGHT 0.02 \
    TRAINER.PROMPTKD.AUX_LOSS_WEIGHT 0.1
fi
