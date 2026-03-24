"""
Colab-ready setup and validation script for Enhanced TextRefiner.
Copy this entire file and run in Google Colab to validate the implementation.
"""

# =============================================================================
# CELL 1: Setup and Imports (Run this first)
# =============================================================================

print("=" * 70)
print("SETTING UP ENHANCED TEXTREFINER - GOOGLE COLAB")
print("=" * 70)

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple
import math

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n✓ Device: {device}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA Version: {torch.version.cuda}")

# =============================================================================
# CELL 2: Enhanced Modules Implementation
# =============================================================================

print("\n" + "=" * 70)
print("STEP 1-10: ENHANCED MODULES DEFINITION")
print("=" * 70)


class AdaptiveLocalCache(nn.Module):
    """
    STEP 1: Adaptive Local Cache with top-k token selection.
    Replaces fixed cache by keeping only most informative tokens.
    """
    def __init__(self, 
                 feature_dim: int = 768, 
                 max_cache_size: int = 100,
                 cache_top_k: int = 25,
                 selection_method: str = 'norm',
                 alpha: float = 0.2,
                 momentum: float = 0.8):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_cache_size = max_cache_size
        self.cache_top_k = cache_top_k
        self.selection_method = selection_method
        self.alpha = alpha
        self.momentum = momentum
        
        self.register_buffer('cache', F.normalize(torch.randn(max_cache_size, feature_dim), dim=-1))
        self.register_buffer('cache_importance', torch.zeros(max_cache_size))
        self.register_buffer('cache_size', torch.tensor(0))
        
        self.extractor = nn.Linear(2 * feature_dim, feature_dim, bias=False)
        
    def compute_token_importance(self, tokens: torch.Tensor, 
                                 attention_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.selection_method == 'norm' or attention_weights is None:
            importance = torch.norm(tokens, dim=-1)
        else:
            importance = attention_weights
        return F.softmax(importance, dim=0)
    
    def select_top_k_tokens(self, tokens: torch.Tensor, 
                           attention_weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        N = tokens.shape[0]
        k = min(self.cache_top_k, N)
        importance = self.compute_token_importance(tokens, attention_weights)
        top_k_values, top_k_indices = torch.topk(importance, k, dim=0)
        selected_tokens = tokens[top_k_indices]
        return selected_tokens, top_k_indices
    
    def read(self, query: torch.Tensor) -> torch.Tensor:
        B, D = query.shape
        effective_cache_size = min(self.cache_size.item(), self.max_cache_size)
        if effective_cache_size == 0:
            return torch.zeros_like(query)
        
        effective_cache = self.cache[:effective_cache_size]
        cache_importance = self.compute_token_importance(effective_cache)
        k = min(self.cache_top_k, effective_cache_size)
        top_k_values, top_k_indices = torch.topk(cache_importance, k, dim=0)
        selected_cache = effective_cache[top_k_indices]
        
        query_norm = F.normalize(query, dim=-1)
        cache_norm = F.normalize(selected_cache, dim=-1)
        attention_scores = torch.matmul(query_norm, cache_norm.t())
        attention_weights = F.softmax(attention_scores, dim=-1)
        retrieved = torch.matmul(attention_weights, selected_cache)
        return retrieved
    
    def write(self, new_tokens: torch.Tensor, attention_weights: Optional[torch.Tensor] = None):
        if not self.training:
            return
        N, D = new_tokens.shape
        selected_tokens, _ = self.select_top_k_tokens(new_tokens, attention_weights)
        k_selected = selected_tokens.shape[0]
        current_size = self.cache_size.item()
        
        if current_size + k_selected <= self.max_cache_size:
            self.cache[current_size:current_size + k_selected] = F.normalize(selected_tokens, dim=-1)
            self.cache_size += k_selected
        else:
            normalized_new = F.normalize(selected_tokens, dim=-1)
            cache_norm = F.normalize(self.cache, dim=-1)
            similarity = torch.matmul(normalized_new, cache_norm.t())
            for i in range(k_selected):
                max_sim_idx = torch.argmax(similarity[i])
                self.cache[max_sim_idx] = (self.momentum * self.cache[max_sim_idx] + 
                                           (1 - self.momentum) * normalized_new[i])
                self.cache[max_sim_idx] = F.normalize(self.cache[max_sim_idx], dim=-1)
    
    def forward(self, text_token: torch.Tensor, 
                image_token: Optional[torch.Tensor] = None,
                image_attention: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        retrieved = self.read(text_token)
        combined = torch.cat([text_token, retrieved], dim=-1)
        refined_text = self.alpha * self.extractor(combined) + text_token
        
        if self.training:
            normalized_refined = F.normalize(refined_text, dim=-1)
            reg_loss = F.l1_loss(normalized_refined, text_token, reduction='mean')
            if image_token is not None:
                self.write(image_token, image_attention)
        else:
            reg_loss = torch.tensor(0.0, device=text_token.device)
        
        return refined_text, reg_loss


class FeatureAggregator(nn.Module):
    """STEP 2: Transformer-based Feature Aggregation with MultiheadAttention."""
    def __init__(self, 
                 feature_dim: int = 768,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 use_residual: bool = True):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.use_residual = use_residual
        
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(feature_dim)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.Dropout(dropout)
        )
        self.output_norm = nn.LayerNorm(feature_dim)
        
    def forward(self, 
                query_text: torch.Tensor,
                visual_tokens: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, D = query_text.shape
        query = query_text.unsqueeze(1)
        
        attn_output, attn_weights = self.attention(
            query, visual_tokens, visual_tokens,
            key_padding_mask=key_padding_mask,
            average_attn_weights=False
        )
        
        attn_output = attn_output.squeeze(1)
        if self.use_residual:
            attn_output = attn_output + query_text
        attn_output = self.norm(attn_output)
        ffn_output = self.ffn(attn_output)
        
        if self.use_residual:
            output = attn_output + ffn_output
        else:
            output = ffn_output
        output = self.output_norm(output)
        
        if attn_weights.dim() == 3:
            attention_weights = attn_weights.squeeze(1)
        else:
            attention_weights = attn_weights.mean(dim=1).squeeze(1)
        
        return output, attention_weights


class CrossModalAlignment(nn.Module):
    """STEP 3: Cross-Modal Alignment with projection heads and contrastive loss."""
    def __init__(self,
                 feature_dim: int = 768,
                 projection_dim: int = 256,
                 temperature: float = 0.07,
                 loss_type: str = 'infonce'):
        super().__init__()
        self.temperature = temperature
        self.loss_type = loss_type
        self.feature_dim = feature_dim
        self.projection_dim = projection_dim
        
        self.image_projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim)
        )
        self.text_projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim)
        )
        
    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        image_proj = self.image_projection(image_features)
        text_proj = self.text_projection(text_features)
        image_proj = F.normalize(image_proj, dim=-1)
        text_proj = F.normalize(text_proj, dim=-1)
        return image_proj, text_proj
    
    def compute_loss(self, image_proj: torch.Tensor, text_proj: torch.Tensor, 
                    labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.loss_type == 'cosine':
            similarity = (image_proj * text_proj).sum(dim=-1)
            loss = 1.0 - similarity.mean()
        elif self.loss_type == 'infonce':
            B = image_proj.shape[0]
            logits = torch.matmul(image_proj, text_proj.t()) / self.temperature
            labels_infonce = torch.arange(B, device=logits.device)
            loss_i2t = F.cross_entropy(logits, labels_infonce)
            loss_t2i = F.cross_entropy(logits.t(), labels_infonce)
            loss = (loss_i2t + loss_t2i) / 2
        return loss


class DomainAdapter(nn.Module):
    """STEP 4: Bottleneck Domain Adapter."""
    def __init__(self, feature_dim: int = 768, bottleneck_dim: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        if bottleneck_dim is None:
            bottleneck_dim = feature_dim // 4
        self.adapter = nn.Sequential(
            nn.Linear(feature_dim, bottleneck_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, feature_dim)
        )
        self.norm = nn.LayerNorm(feature_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        adapted = self.adapter(x)
        return self.norm(residual + adapted)


class AdaptiveRegularization(nn.Module):
    """STEP 5: Adaptive Regularization with learnable weighting."""
    def __init__(self, initial_lambda: float = 1.0, adaptive: bool = True, method: str = 'learnable'):
        super().__init__()
        self.adaptive = adaptive
        self.method = method
        if adaptive:
            if method == 'learnable':
                self.log_lambda = nn.Parameter(torch.tensor(math.log(initial_lambda)))
            elif method == 'uncertainty':
                self.uncertainty_net = nn.Sequential(
                    nn.Linear(1, 16), nn.ReLU(inplace=True), nn.Linear(16, 1), nn.Softplus()
                )
                self.register_buffer('base_lambda', torch.tensor(initial_lambda))
    
    def get_lambda(self, loss_value: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.adaptive:
            return torch.tensor(1.0)
        if self.method == 'learnable':
            return torch.exp(self.log_lambda)
        elif self.method == 'uncertainty':
            if loss_value is None:
                return self.base_lambda
            uncertainty = self.uncertainty_net(loss_value.view(-1, 1))
            return self.base_lambda * (1 + uncertainty.squeeze())
        return torch.tensor(1.0)


class TokenPruning(nn.Module):
    """STEP 6: Token pruning module."""
    def __init__(self, pruning_ratio: float = 0.5, pruning_method: str = 'topk'):
        super().__init__()
        self.pruning_ratio = pruning_ratio
        self.pruning_method = pruning_method
        
    def compute_importance(self, tokens: torch.Tensor) -> torch.Tensor:
        return torch.norm(tokens, dim=-1)
    
    def forward(self, tokens: torch.Tensor, return_mask: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = tokens.shape
        importance = self.compute_importance(tokens)
        k = max(1, int(N * (1 - self.pruning_ratio)))
        
        if self.pruning_method == 'topk':
            _, top_indices = torch.topk(importance, k, dim=-1)
            pruned_tokens = torch.stack([tokens[i, top_indices[i]] for i in range(B)])
        
        if return_mask:
            mask = torch.zeros(B, N, device=tokens.device, dtype=torch.bool)
            for i in range(B):
                mask[i, top_indices[i]] = True
            return pruned_tokens, mask
        return pruned_tokens, torch.tensor([])


class MultiLayerFusion(nn.Module):
    """STEP 7: Multi-layer feature fusion."""
    def __init__(self, feature_dim: int = 768, num_layers: int = 4, fusion_method: str = 'concat'):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.fusion_method = fusion_method
        
        if fusion_method == 'concat':
            self.projection = nn.Linear(feature_dim * num_layers, feature_dim)
        elif fusion_method == 'weighted':
            self.layer_weights = nn.Parameter(torch.ones(num_layers))
        elif fusion_method == 'attention':
            self.layer_attention = nn.MultiheadAttention(feature_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(feature_dim)
        
    def forward(self, layer_features: List[torch.Tensor]) -> torch.Tensor:
        if len(layer_features) != self.num_layers:
            if len(layer_features) < self.num_layers:
                pad = [torch.zeros_like(layer_features[0]) for _ in range(self.num_layers - len(layer_features))]
                layer_features = layer_features + pad
            else:
                layer_features = layer_features[-self.num_layers:]
        
        if self.fusion_method == 'concat':
            concat = torch.cat(layer_features, dim=-1)
            fused = self.projection(concat)
        elif self.fusion_method == 'weighted':
            weights = F.softmax(self.layer_weights, dim=0)
            stacked = torch.stack(layer_features, dim=0)
            weighted = stacked * weights.view(-1, 1, 1)
            fused = weighted.sum(dim=0)
        elif self.fusion_method == 'attention':
            stacked = torch.stack(layer_features, dim=1)
            attn_out, _ = self.layer_attention(stacked, stacked, stacked)
            fused = attn_out.mean(dim=1)
        
        return self.norm(fused)


class ModularClassifier(nn.Module):
    """STEP 9: Modular output classifier head."""
    def __init__(self, feature_dim: int = 768, num_classes: int = 100,
                 hidden_dim: Optional[int] = None, dropout: float = 0.1, use_bottleneck: bool = False):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = feature_dim
        if use_bottleneck:
            self.classifier = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim), nn.ReLU(inplace=True),
                nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes)
            )
        else:
            self.classifier = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class LightweightProjector(nn.Module):
    """STEP 10: Low-rank projection for lightweight mode."""
    def __init__(self, input_dim: int = 768, output_dim: int = 768, rank: int = 64):
        super().__init__()
        self.rank = rank
        self.U = nn.Linear(input_dim, rank, bias=False)
        self.V = nn.Linear(rank, output_dim, bias=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.V(self.U(x))


class InterpretabilityLogger:
    """STEP 8: Logger for interpretability metrics."""
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.logs = {}
        
    def log(self, name: str, value: torch.Tensor):
        if self.enabled:
            self.logs[name] = value.detach().cpu()
    
    def get_logs(self) -> Dict[str, torch.Tensor]:
        return self.logs
    
    def clear(self):
        self.logs = {}


class EnhancedTextRefinerConfig:
    """Configuration for all enhancement modules."""
    def __init__(self):
        # STEP 1: Adaptive Local Cache
        self.adaptive_cache = True
        self.cache_top_k = 25
        self.cache_max_size = 100
        self.cache_selection_method = 'norm'
        
        # STEP 2: Feature Aggregation
        self.use_attention_agg = True
        self.agg_num_heads = 8
        self.agg_dropout = 0.1
        
        # STEP 3: Cross-Modal Alignment
        self.use_contrastive_align = True
        self.align_projection_dim = 256
        self.align_temperature = 0.07
        self.align_loss_type = 'infonce'
        self.align_loss_weight = 1.0
        
        # STEP 4: Domain Adapter
        self.use_adapter = True
        self.adapter_bottleneck_dim = 192
        self.adapter_dropout = 0.1
        
        # STEP 5: Adaptive Regularization
        self.adaptive_lambda = True
        self.lambda_method = 'learnable'
        self.initial_lambda = 1.0
        
        # STEP 6: Token Pruning
        self.token_pruning = True
        self.pruning_ratio = 0.5
        self.pruning_method = 'topk'
        
        # STEP 7: Multi-Layer Fusion
        self.multi_layer_fusion = True
        self.fusion_num_layers = 4
        self.fusion_method = 'concat'
        
        # STEP 8: Interpretability
        self.debug_mode = False
        
        # STEP 9: Modular Classifier
        self.classifier_hidden_dim = 768
        self.classifier_dropout = 0.1
        self.classifier_use_bottleneck = False
        
        # STEP 10: Lightweight Mode
        self.lightweight_mode = False
        self.lightweight_rank = 64
        
        # Loss weights
        self.cls_loss_weight = 1.0
        self.kd_loss_weight = 1.0
        self.reg_loss_weight = 0.02
        self.aux_loss_weight = 0.1


# =============================================================================
# CELL 3: Validation Function
# =============================================================================

def validate_all_modules():
    """Validate all modules work correctly."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}")
    print("VALIDATING ALL ENHANCED MODULES")
    print('='*70)
    
    config = EnhancedTextRefinerConfig()
    batch_size = 4
    num_tokens = 50
    feature_dim = 768
    num_classes = 100
    
    results = {}
    
    # Test 1: Adaptive Local Cache
    print("\n[1] Testing AdaptiveLocalCache...")
    cache = AdaptiveLocalCache(feature_dim=feature_dim, cache_top_k=config.cache_top_k).to(device)
    text_token = torch.randn(batch_size, feature_dim).to(device)
    image_token = torch.randn(num_tokens, feature_dim).to(device)
    refined_text, reg_loss = cache(text_token, image_token)
    
    assert refined_text.shape == (batch_size, feature_dim), "Shape mismatch"
    assert not torch.isnan(reg_loss), "NaN loss"
    print(f"   ✓ Input: {text_token.shape} → Refined: {refined_text.shape}, Loss: {reg_loss.item():.4f}")
    results['cache'] = 'PASS'
    
    # Test 2: Feature Aggregator
    print("\n[2] Testing FeatureAggregator...")
    aggregator = FeatureAggregator(feature_dim=feature_dim, num_heads=config.agg_num_heads).to(device)
    query_text = torch.randn(batch_size, feature_dim).to(device)
    visual_tokens = torch.randn(batch_size, num_tokens, feature_dim).to(device)
    aggregated, attn_weights = aggregator(query_text, visual_tokens)
    
    assert aggregated.shape == (batch_size, feature_dim)
    assert attn_weights.shape == (batch_size, num_tokens)
    print(f"   ✓ Aggregated: {aggregated.shape}, Attention: {attn_weights.shape}")
    results['aggregator'] = 'PASS'
    
    # Test 3: Cross-Modal Alignment
    print("\n[3] Testing CrossModalAlignment...")
    aligner = CrossModalAlignment(feature_dim=feature_dim, projection_dim=config.align_projection_dim).to(device)
    image_features = torch.randn(batch_size, feature_dim).to(device)
    text_features = torch.randn(batch_size, feature_dim).to(device)
    img_proj, txt_proj = aligner(image_features, text_features)
    align_loss = aligner.compute_loss(img_proj, txt_proj)
    
    assert img_proj.shape == (batch_size, config.align_projection_dim)
    assert not torch.isnan(align_loss)
    print(f"   ✓ Projected: {img_proj.shape}, Loss: {align_loss.item():.4f}")
    results['alignment'] = 'PASS'
    
    # Test 4: Domain Adapter
    print("\n[4] Testing DomainAdapter...")
    adapter = DomainAdapter(feature_dim=feature_dim).to(device)
    features = torch.randn(batch_size, feature_dim).to(device)
    adapted = adapter(features)
    assert adapted.shape == (batch_size, feature_dim)
    print(f"   ✓ Adapted: {adapted.shape}")
    results['adapter'] = 'PASS'
    
    # Test 5: Adaptive Regularization
    print("\n[5] Testing AdaptiveRegularization...")
    reg = AdaptiveRegularization(initial_lambda=config.initial_lambda, adaptive=True).to(device)
    lambda_val = reg.get_lambda()
    assert not torch.isnan(lambda_val)
    print(f"   ✓ Lambda: {lambda_val.item():.4f}")
    results['regularization'] = 'PASS'
    
    # Test 6: Token Pruning
    print("\n[6] Testing TokenPruning...")
    pruner = TokenPruning(pruning_ratio=config.pruning_ratio).to(device)
    tokens = torch.randn(batch_size, num_tokens, feature_dim).to(device)
    pruned, mask = pruner(tokens, return_mask=True)
    expected_k = max(1, int(num_tokens * (1 - config.pruning_ratio)))
    assert pruned.shape == (batch_size, expected_k, feature_dim)
    print(f"   ✓ Pruned: {pruned.shape} (from {tokens.shape})")
    results['pruning'] = 'PASS'
    
    # Test 7: Multi-Layer Fusion
    print("\n[7] Testing MultiLayerFusion...")
    fusion = MultiLayerFusion(feature_dim=feature_dim, num_layers=config.fusion_num_layers).to(device)
    layer_features = [torch.randn(batch_size, feature_dim).to(device) for _ in range(config.fusion_num_layers)]
    fused = fusion(layer_features)
    assert fused.shape == (batch_size, feature_dim)
    print(f"   ✓ Fused: {fused.shape}")
    results['fusion'] = 'PASS'
    
    # Test 8: Modular Classifier
    print("\n[8] Testing ModularClassifier...")
    classifier = ModularClassifier(feature_dim=feature_dim, num_classes=num_classes).to(device)
    features = torch.randn(batch_size, feature_dim).to(device)
    logits = classifier(features)
    assert logits.shape == (batch_size, num_classes)
    print(f"   ✓ Logits: {logits.shape}")
    results['classifier'] = 'PASS'
    
    # Test 9: Lightweight Projector
    print("\n[9] Testing LightweightProjector...")
    projector = LightweightProjector(input_dim=feature_dim, rank=config.lightweight_rank).to(device)
    projected = projector(features)
    assert projected.shape == (batch_size, feature_dim)
    print(f"   ✓ Projected: {projected.shape}")
    results['lightweight'] = 'PASS'
    
    # Test 10: Interpretability Logger
    print("\n[10] Testing InterpretabilityLogger...")
    logger = InterpretabilityLogger(enabled=True)
    logger.log("test", torch.randn(batch_size, num_tokens))
    logs = logger.get_logs()
    assert len(logs) == 1
    print(f"   ✓ Logs: {list(logs.keys())}")
    results['logger'] = 'PASS'
    
    print("\n" + "="*70)
    print("ALL MODULES VALIDATED SUCCESSFULLY ✓")
    print("="*70)
    
    return results


# =============================================================================
# CELL 4: Run Validation
# =============================================================================

if __name__ == "__main__":
    validation_results = validate_all_modules()
    print("\nValidation Summary:")
    for module, status in validation_results.items():
        print(f"  {module:20s}: {status}")
