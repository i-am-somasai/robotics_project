"""
# GOOGLE COLAB NOTEBOOK FOR ENHANCED TEXTREFINER
# =================================================
# Copy each cell into a separate Colab cell and run sequentially

# =============================================================================
# CELL 1: Mount Drive & Setup
# =============================================================================
"""

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Navigate to your TextRefiner directory
# Update this path to match your Drive structure
%cd /content/drive/MyDrive/TextRefiner/promptkd_textrefiner

# Verify location
!pwd
!ls -la

# =============================================================================
# CELL 2: Install Dependencies
# =============================================================================

!pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install transformers tqdm pillow

# Install DASSL if not already installed
!pip install git+https://github.com/KaiyangZhou/Dassl.pytorch.git

# Verify PyTorch installation
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")

# =============================================================================
# CELL 3: Validate All Enhanced Modules (Quick Test)
# =============================================================================

# Copy-paste the entire colab_validate.py content here
# Or run it directly:
exec(open('colab_validate.py').read())

# If validation passes, all modules are working correctly

# =============================================================================
# CELL 4: Training - Enhanced TextRefiner
# =============================================================================

# Example 1: Base-to-Novel training on Caltech101
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer EnhancedTextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
    --output-dir output/enhanced/caltech101 \
    DATASET.NUM_SHOTS 16 \
    DATASET.SUBSAMPLE_CLASSES base

# =============================================================================
# CELL 5: Test the Trained Model
# =============================================================================

# Test on base classes
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer EnhancedTextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
    --output-dir output/enhanced/caltech101 \
    --model-dir output/enhanced/caltech101 \
    --load-epoch 10 \
    --eval-only \
    DATASET.NUM_SHOTS 16 \
    DATASET.SUBSAMPLE_CLASSES base

# Test on new classes
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer EnhancedTextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
    --output-dir output/enhanced/caltech101 \
    --model-dir output/enhanced/caltech101 \
    --load-epoch 10 \
    --eval-only \
    DATASET.NUM_SHOTS 16 \
    DATASET.SUBSAMPLE_CLASSES new

# =============================================================================
# CELL 6: Ablation Study - Test Individual Features
# =============================================================================

# Test without cross-modal alignment
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer EnhancedTextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
    --output-dir output/ablation/no_alignment \
    TRAINER.PROMPTKD.USE_CONTRASTIVE_ALIGN False

# Test without token pruning
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer EnhancedTextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
    --output-dir output/ablation/no_pruning \
    TRAINER.PROMPTKD.TOKEN_PRUNING False

# Test lightweight mode
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer EnhancedTextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
    --output-dir output/ablation/lightweight \
    TRAINER.PROMPTKD.LIGHTWEIGHT_MODE True

# =============================================================================
# CELL 7: Custom Training Loop (Advanced)
# =============================================================================

import torch
import torch.nn as nn
from trainers.enhanced_modules import (
    AdaptiveLocalCache, FeatureAggregator, CrossModalAlignment,
    DomainAdapter, TokenPruning, MultiLayerFusion, ModularClassifier,
    EnhancedTextRefinerConfig
)

# Create config
config = EnhancedTextRefinerConfig()

# Initialize modules
cache = AdaptiveLocalCache(feature_dim=768, cache_top_k=25)
aggregator = FeatureAggregator(feature_dim=768, num_heads=8)
aligner = CrossModalAlignment(feature_dim=768, projection_dim=256)
adapter = DomainAdapter(feature_dim=768)
pruner = TokenPruning(pruning_ratio=0.5)
fusion = MultiLayerFusion(feature_dim=768, num_layers=4)
classifier = ModularClassifier(feature_dim=768, num_classes=100)

# Move to GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cache = cache.to(device)
aggregator = aggregator.to(device)
aligner = aligner.to(device)
adapter = adapter.to(device)
pruner = pruner.to(device)
fusion = fusion.to(device)
classifier = classifier.to(device)

print("All modules initialized on", device)

# =============================================================================
# CELL 8: Debug Mode - Visualize Attention Weights
# =============================================================================

from trainers.enhanced_modules import InterpretabilityLogger

# Enable debug mode
config.debug_mode = True
logger = InterpretabilityLogger(enabled=True)

# Run a forward pass with logging
# (Assumes you have a model and data loaded)
# logger.log("attention_weights", attention_output)
# logger.log("token_importance", importance_scores)

# Access logs
# logs = logger.get_logs()
# for name, tensor in logs.items():
#     print(f"{name}: {tensor.shape}")
#     # Visualize or analyze

# =============================================================================
# CELL 9: Compare with Original TextRefiner
# =============================================================================

# Train original TextRefiner
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer TextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/promptkd/vit_b16_c2_ep20_batch8_4+4ctx.yaml \
    --output-dir output/original/caltech101 \
    DATASET.NUM_SHOTS 16 \
    DATASET.SUBSAMPLE_CLASSES base

# Train enhanced TextRefiner
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer EnhancedTextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
    --output-dir output/enhanced/caltech101 \
    DATASET.NUM_SHOTS 16 \
    DATASET.SUBSAMPLE_CLASSES base

# Compare results
# Check output directories for accuracy metrics

# =============================================================================
# CELL 10: Batch Processing Multiple Datasets
# =============================================================================

# Run on multiple datasets
DATASETS = ["caltech101", "oxford_pets", "food101", "oxford_flowers"]

for dataset in DATASETS:
    print(f"\n{'='*60}")
    print(f"Processing {dataset}...")
    print('='*60)
    
    !python train.py \
        --root /content/datasets \
        --seed 1 \
        --trainer EnhancedTextRefiner \
        --dataset-config-file configs/datasets/{dataset}.yaml \
        --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
        --output-dir output/enhanced/{dataset} \
        DATASET.NUM_SHOTS 16 \
        DATASET.SUBSAMPLE_CLASSES base

# =============================================================================
# TROUBLESHOOTING
# =============================================================================

# If you encounter CUDA out of memory:
# 1. Reduce batch size in config
# 2. Enable lightweight mode: TRAINER.PROMPTKD.LIGHTWEIGHT_MODE True
# 3. Reduce cache size: TRAINER.PROMPTKD.CACHE_MAX_SIZE 50

# If training is unstable:
# 1. Disable adaptive lambda: TRAINER.PROMPTKD.ADAPTIVE_LAMBDA False
# 2. Reduce alignment loss weight: TRAINER.PROMPTKD.ALIGN_LOSS_WEIGHT 0.5
# 3. Increase warmup epochs: OPTIM.WARMUP_EPOCH 2

# If results are poor:
# 1. Check teacher model path in textrefiner_enhanced.py
# 2. Verify dataset paths
# 3. Try different random seeds
# 4. Adjust loss weights based on loss curve

# =============================================================================
# HELP & DOCUMENTATION
# =============================================================================

# Read the implementation summary
# !cat IMPLEMENTATION_SUMMARY.md

# Read the enhanced modules documentation
# from trainers.enhanced_modules import AdaptiveLocalCache
# help(AdaptiveLocalCache)

# Check all available config options
# from trainers.enhanced_modules import EnhancedTextRefinerConfig
# config = EnhancedTextRefinerConfig()
# print(config.__dict__)
