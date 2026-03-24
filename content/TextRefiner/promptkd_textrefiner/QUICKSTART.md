# Enhanced TextRefiner - Quick Start Guide

## 🚀 Quick Start (Google Colab)

### Option 1: Run Validation Only (5 minutes)

```python
# Upload these files to Colab and run:

# 1. Upload: colab_validate.py
# 2. Run in a cell:
exec(open('colab_validate.py').read())

# If you see "ALL MODULES VALIDATED SUCCESSFULLY ✓", 
# all modules are working correctly.
```

### Option 2: Full Training (1-2 hours depending on dataset)

```python
# 1. Mount Drive
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/TextRefiner/promptkd_textrefiner

# 2. Install dependencies
!pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install git+https://github.com/KaiyangZhou/Dassl.pytorch.git

# 3. Run training
!python train.py \
    --root /content/datasets \
    --seed 1 \
    --trainer EnhancedTextRefiner \
    --dataset-config-file configs/datasets/caltech101.yaml \
    --config-file configs/trainers/EnhancedTextRefiner/vit_b16_ep10_enhanced.yaml \
    --output-dir output/enhanced/caltech101 \
    DATASET.NUM_SHOTS 16
```

---

## 📁 File Structure

```
promptkd_textrefiner/
├── trainers/
│   ├── textrefiner.py                 # Original (preserved)
│   ├── textrefiner_enhanced.py        # NEW: Enhanced trainer
│   ├── enhanced_modules.py            # NEW: All 10 modules
│   └── __init__.py                    # NEW: Module registration
├── configs/
│   └── trainers/
│       └── EnhancedTextRefiner/       # NEW: Enhanced configs
│           └── vit_b16_ep10_enhanced.yaml
├── scripts/
│   └── textrefiner/
│       ├── base2new_train.sh          # Original
│       └── base2new_train_enhanced.sh # NEW: Enhanced script
├── colab_validate.py                # NEW: Colab validation
├── COLAB_NOTEBOOK.py                # NEW: Complete Colab notebook
├── IMPLEMENTATION_SUMMARY.md        # NEW: Full documentation
└── QUICKSTART.md                    # This file
```

---

## 🔧 Module Quick Reference

| Step | Module | Config Toggle | Purpose |
|------|--------|---------------|---------|
| 1 | `AdaptiveLocalCache` | `adaptive_cache` | Smart token caching |
| 2 | `FeatureAggregator` | `use_attention_agg` | Attention-based aggregation |
| 3 | `CrossModalAlignment` | `use_contrastive_align` | Image-text alignment |
| 4 | `DomainAdapter` | `use_adapter` | Domain adaptation |
| 5 | `AdaptiveRegularization` | `adaptive_lambda` | Learnable regularization |
| 6 | `TokenPruning` | `token_pruning` | Remove unimportant tokens |
| 7 | `MultiLayerFusion` | `multi_layer_fusion` | Fuse multiple layers |
| 8 | `InterpretabilityLogger` | `debug_mode` | Debug utilities |
| 9 | `ModularClassifier` | Always on | Output head |
| 10 | `LightweightProjector` | `lightweight_mode` | Low-rank efficiency |

---

## ⚙️ Configuration Options

### Essential Configs (edit the YAML file)

```yaml
# All features are toggleable
TRAINER:
  PROMPTKD:
    # Enable/disable features
    ADAPTIVE_CACHE: True
    USE_ATTENTION_AGG: True
    USE_CONTRASTIVE_ALIGN: True
    USE_ADAPTER: True
    TOKEN_PRUNING: True
    MULTI_LAYER_FUSION: True
    LIGHTWEIGHT_MODE: False
    
    # Loss weights
    CLS_LOSS_WEIGHT: 1.0
    ALIGN_LOSS_WEIGHT: 1.0
    REG_LOSS_WEIGHT: 0.02
    AUX_LOSS_WEIGHT: 0.1
```

### Command Line Override

```bash
# Override any config parameter
python train.py ... \
    TRAINER.PROMPTKD.ADAPTIVE_CACHE False \
    TRAINER.PROMPTKD.CACHE_TOP_K 50 \
    TRAINER.PROMPTKD.ALIGN_LOSS_WEIGHT 0.5
```

---

## 🧪 Testing Individual Modules

```python
from trainers.enhanced_modules import (
    AdaptiveLocalCache, FeatureAggregator, 
    CrossModalAlignment, validate_modules
)

# Quick test
validate_modules()

# Or test individually
import torch
cache = AdaptiveLocalCache(feature_dim=768)
text = torch.randn(4, 768)
image = torch.randn(50, 768)
refined, loss = cache(text, image)
print(f"Output: {refined.shape}, Loss: {loss.item():.4f}")
```

---

## 📊 Expected Results

### Validation Output
```
VALIDATING ALL ENHANCED MODULES
[1] Testing AdaptiveLocalCache... ✓
[2] Testing FeatureAggregator... ✓
[3] Testing CrossModalAlignment... ✓
[4] Testing DomainAdapter... ✓
[5] Testing AdaptiveRegularization... ✓
[6] Testing TokenPruning... ✓
[7] Testing MultiLayerFusion... ✓
[8] Testing ModularClassifier... ✓
[9] Testing LightweightProjector... ✓
[10] Testing InterpretabilityLogger... ✓
ALL MODULES VALIDATED SUCCESSFULLY ✓
```

### Training Output
```
Building Enhanced Custom CLIP
Building enhanced adaptive memory
Parameters to be updated: {...}
Parameters count: X
Epoch 1/20: loss=X.XXXX, cls_loss=X.XXXX, align_loss=X.XXXX, reg_loss=X.XXXX
...
```

---

## 🐛 Troubleshooting

### CUDA Out of Memory
```bash
# Solution 1: Enable lightweight mode
TRAINER.PROMPTKD.LIGHTWEIGHT_MODE True

# Solution 2: Reduce batch size
DATALOADER.TRAIN_X.BATCH_SIZE 4

# Solution 3: Reduce cache size
TRAINER.PROMPTKD.CACHE_MAX_SIZE 50
```

### Training Unstable (NaN losses)
```bash
# Solution 1: Disable adaptive regularization
TRAINER.PROMPTKD.ADAPTIVE_LAMBDA False

# Solution 2: Reduce alignment loss weight
TRAINER.PROMPTKD.ALIGN_LOSS_WEIGHT 0.5

# Solution 3: Use higher precision
TRAINER.PROMPTKD.PREC fp32
```

### Poor Results
```bash
# Solution 1: Check teacher model path
# Edit textrefiner_enhanced.py and verify:
# model_path = './teacher_model/...'

# Solution 2: Try different seed
--seed 42

# Solution 3: Adjust loss weights based on loss curve
```

---

## 📈 Performance Tips

### For Better Accuracy
- Enable all features: `adaptive_cache`, `use_attention_agg`, `use_contrastive_align`
- Increase training epochs
- Use larger cache: `CACHE_TOP_K 50`

### For Faster Training
- Enable `LIGHTWEIGHT_MODE True`
- Enable `TOKEN_PRUNING True` with `PRUNING_RATIO 0.7`
- Reduce `CACHE_TOP_K 10`
- Use `FP16` precision

### For Lower Memory
- Use `LIGHTWEIGHT_MODE True` (reduces parameters by ~50%)
- Reduce batch size
- Disable `MULTI_LAYER_FUSION`

---

## 🔄 Ablation Studies

Test individual features by disabling others:

```bash
# Test only adaptive cache
python train.py ... \
    TRAINER.PROMPTKD.USE_CONTRASTIVE_ALIGN False \
    TRAINER.PROMPTKD.USE_ADAPTER False \
    TRAINER.PROMPTKD.TOKEN_PRUNING False \
    TRAINER.PROMPTKD.MULTI_LAYER_FUSION False

# Test only cross-modal alignment
python train.py ... \
    TRAINER.PROMPTKD.ADAPTIVE_CACHE False \
    TRAINER.PROMPTKD.USE_ADAPTER False \
    TRAINER.PROMPTKD.TOKEN_PRUNING False
```

---

## 📚 Additional Resources

- **Full Documentation**: See `IMPLEMENTATION_SUMMARY.md`
- **Colab Examples**: See `COLAB_NOTEBOOK.py`
- **Original Code**: `textrefiner.py` (unchanged)

---

## ✅ Pre-Flight Checklist

Before running training:

- [ ] Uploaded all files to Colab/Drive
- [ ] Installed dependencies (`pip install ...`)
- [ ] Validated modules (`colab_validate.py`)
- [ ] Updated teacher model path if needed
- [ ] Created dataset directory
- [ ] Set correct output directory
- [ ] Selected appropriate config file

---

## 🆘 Getting Help

If something doesn't work:

1. Run `colab_validate.py` to check modules
2. Check `IMPLEMENTATION_SUMMARY.md` for details
3. Review the troubleshooting section above
4. Check tensor shapes in the validation output

---

**Ready to start?** Run the validation script first, then proceed to training!
