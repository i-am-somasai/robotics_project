"""
Enhanced TextRefiner with modular components for:
1. Adaptive Local Cache (top-k token selection)
2. Transformer-based Feature Aggregation
3. Cross-Modal Alignment
4. Domain Adapter
5. Adaptive Regularization
6. Token Pruning
7. Multi-Layer Feature Fusion
8. Interpretability utilities
9. Modular Output Head
10. Lightweight Mode
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple
import math


class AdaptiveLocalCache(nn.Module):
    """
    Adaptive Local Cache with top-k token selection.
    Replaces fixed cache by keeping only most informative tokens.
    """
    def __init__(self, 
                 feature_dim: int = 768, 
                 max_cache_size: int = 100,
                 cache_top_k: int = 25,
                 selection_method: str = 'norm',  # 'norm' or 'attention'
                 alpha: float = 0.2,
                 momentum: float = 0.8):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_cache_size = max_cache_size
        self.cache_top_k = cache_top_k
        self.selection_method = selection_method
        self.alpha = alpha
        self.momentum = momentum
        
        # Initialize cache with random values
        self.register_buffer('cache', F.normalize(torch.randn(max_cache_size, feature_dim), dim=-1))
        self.register_buffer('cache_importance', torch.zeros(max_cache_size))
        self.register_buffer('cache_size', torch.tensor(0))
        
        # Feature extractor for refinement
        self.extractor = nn.Linear(2 * feature_dim, feature_dim, bias=False)
        
    def compute_token_importance(self, tokens: torch.Tensor, 
                                 attention_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute importance scores for tokens.
        
        Args:
            tokens: (N, D) tensor
            attention_weights: Optional (N,) attention scores
        
        Returns:
            importance: (N,) importance scores
        """
        if self.selection_method == 'norm' or attention_weights is None:
            # Use L2 norm as importance
            importance = torch.norm(tokens, dim=-1)
        else:
            # Use provided attention weights
            importance = attention_weights
            
        return F.softmax(importance, dim=0)
    
    def select_top_k_tokens(self, tokens: torch.Tensor, 
                           attention_weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select top-k most important tokens.
        
        Args:
            tokens: (N, D) tensor
            attention_weights: Optional (N,) attention scores
            
        Returns:
            selected_tokens: (k, D) tensor
            indices: (k,) indices of selected tokens
        """
        N = tokens.shape[0]
        k = min(self.cache_top_k, N)
        
        importance = self.compute_token_importance(tokens, attention_weights)
        
        # Select top-k
        top_k_values, top_k_indices = torch.topk(importance, k, dim=0)
        selected_tokens = tokens[top_k_indices]
        
        return selected_tokens, top_k_indices
    
    def read(self, query: torch.Tensor) -> torch.Tensor:
        """
        Read from cache using adaptive token selection.
        
        Args:
            query: (B, D) query features
            
        Returns:
            retrieved: (B, D) retrieved features
        """
        B, D = query.shape
        
        # Get effective cache (only filled portion)
        effective_cache_size = min(self.cache_size.item(), self.max_cache_size)
        if effective_cache_size == 0:
            return torch.zeros_like(query)
        
        effective_cache = self.cache[:effective_cache_size]
        
        # Compute importance for cache tokens
        cache_importance = self.compute_token_importance(effective_cache)
        
        # Select top-k cache tokens dynamically
        k = min(self.cache_top_k, effective_cache_size)
        top_k_values, top_k_indices = torch.topk(cache_importance, k, dim=0)
        selected_cache = effective_cache[top_k_indices]
        
        # Compute similarity with selected cache tokens
        query_norm = F.normalize(query, dim=-1)
        cache_norm = F.normalize(selected_cache, dim=-1)
        
        # Attention over selected cache
        attention_scores = torch.matmul(query_norm, cache_norm.t())  # (B, k)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Retrieve features
        retrieved = torch.matmul(attention_weights, selected_cache)  # (B, D)
        
        return retrieved
    
    def write(self, new_tokens: torch.Tensor, 
              attention_weights: Optional[torch.Tensor] = None):
        """
        Write new tokens to cache with importance-based selection.
        
        Args:
            new_tokens: (N, D) new tokens to cache
            attention_weights: Optional (N,) attention scores for importance
        """
        if not self.training:
            return
            
        N, D = new_tokens.shape
        
        # Select top-k tokens to cache
        selected_tokens, _ = self.select_top_k_tokens(new_tokens, attention_weights)
        
        k_selected = selected_tokens.shape[0]
        current_size = self.cache_size.item()
        
        if current_size + k_selected <= self.max_cache_size:
            # Add to cache
            self.cache[current_size:current_size + k_selected] = F.normalize(selected_tokens, dim=-1)
            self.cache_size += k_selected
        else:
            # Update existing cache with momentum
            normalized_new = F.normalize(selected_tokens, dim=-1)
            
            # Compute similarity with existing cache
            cache_norm = F.normalize(self.cache, dim=-1)
            similarity = torch.matmul(normalized_new, cache_norm.t())  # (k, max_cache)
            
            # For each new token, update most similar cache entry
            for i in range(k_selected):
                max_sim_idx = torch.argmax(similarity[i])
                self.cache[max_sim_idx] = (self.momentum * self.cache[max_sim_idx] + 
                                           (1 - self.momentum) * normalized_new[i])
                self.cache[max_sim_idx] = F.normalize(self.cache[max_sim_idx], dim=-1)
    
    def forward(self, text_token: torch.Tensor, 
                image_token: Optional[torch.Tensor] = None,
                image_attention: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with adaptive cache.
        
        Args:
            text_token: (B, D) text features
            image_token: Optional (N, D) visual tokens for cache update
            image_attention: Optional (N,) attention weights for image tokens
            
        Returns:
            refined_text: (B, D) refined text features
            reg_loss: scalar regularization loss
        """
        # Read from cache
        retrieved = self.read(text_token)
        
        # Refine text features
        combined = torch.cat([text_token, retrieved], dim=-1)
        refined_text = self.alpha * self.extractor(combined) + text_token
        
        # Compute regularization loss
        if self.training:
            normalized_refined = F.normalize(refined_text, dim=-1)
            reg_loss = F.l1_loss(normalized_refined, text_token, reduction='mean')
            
            # Write to cache if image tokens provided
            if image_token is not None:
                self.write(image_token, image_attention)
        else:
            reg_loss = torch.tensor(0.0, device=text_token.device)
        
        return refined_text, reg_loss


class FeatureAggregator(nn.Module):
    """
    Transformer-based Feature Aggregation.
    Replaces similarity weighting with MultiheadAttention.
    Text as query, visual tokens as key/value.
    """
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
        
        # Layer normalization
        self.norm = nn.LayerNorm(feature_dim)
        
        # FFN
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
        """
        Aggregate visual features using text-guided attention.
        
        Args:
            query_text: (B, D) text features as queries
            visual_tokens: (B, N, D) visual tokens as keys/values
            key_padding_mask: Optional (B, N) mask for visual tokens
            
        Returns:
            aggregated: (B, D) aggregated features
            attention_weights: (B, N) attention weights for interpretability
        """
        B, D = query_text.shape
        
        # Expand query to sequence format: (B, 1, D)
        query = query_text.unsqueeze(1)
        
        # Multi-head attention: text queries attend to visual tokens
        attn_output, attn_weights = self.attention(
            query,  # (B, 1, D)
            visual_tokens,  # (B, N, D)
            visual_tokens,  # (B, N, D)
            key_padding_mask=key_padding_mask,
            average_attn_weights=False  # Get per-head attention
        )
        
        # Squeeze sequence dimension: (B, 1, D) -> (B, D)
        attn_output = attn_output.squeeze(1)
        
        # Residual connection
        if self.use_residual:
            attn_output = attn_output + query_text
        
        # Layer norm
        attn_output = self.norm(attn_output)
        
        # FFN
        ffn_output = self.ffn(attn_output)
        
        # Second residual
        if self.use_residual:
            output = attn_output + ffn_output
        else:
            output = ffn_output
            
        output = self.output_norm(output)
        
        # Average attention across heads for interpretability
        if attn_weights.dim() == 3:  # (B, 1, N)
            attention_weights = attn_weights.squeeze(1)
        else:  # (B, H, 1, N) - multi-head
            attention_weights = attn_weights.mean(dim=1).squeeze(1)  # (B, N)
        
        return output, attention_weights


class CrossModalAlignment(nn.Module):
    """
    Cross-Modal Alignment with projection heads and contrastive loss.
    """
    def __init__(self,
                 feature_dim: int = 768,
                 projection_dim: int = 256,
                 temperature: float = 0.07,
                 loss_type: str = 'infonce'):  # 'infonce' or 'cosine'
        super().__init__()
        self.temperature = temperature
        self.loss_type = loss_type
        self.feature_dim = feature_dim
        self.projection_dim = projection_dim
        
        # Projection heads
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
        
    def forward(self, 
                image_features: torch.Tensor,
                text_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Project and normalize features for alignment.
        
        Args:
            image_features: (B, D) image features
            text_features: (B, D) text features
            
        Returns:
            image_proj: (B, P) projected normalized image features
            text_proj: (B, P) projected normalized text features
        """
        image_proj = self.image_projection(image_features)
        text_proj = self.text_projection(text_features)
        
        # L2 normalize
        image_proj = F.normalize(image_proj, dim=-1)
        text_proj = F.normalize(text_proj, dim=-1)
        
        return image_proj, text_proj
    
    def compute_loss(self,
                   image_proj: torch.Tensor,
                   text_proj: torch.Tensor,
                   labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute contrastive alignment loss.
        
        Args:
            image_proj: (B, P) projected image features
            text_proj: (B, P) projected text features
            labels: Optional (B,) labels for supervised contrastive
            
        Returns:
            loss: scalar alignment loss
        """
        if self.loss_type == 'cosine':
            # Cosine similarity loss (push matched pairs together)
            similarity = (image_proj * text_proj).sum(dim=-1)
            loss = 1.0 - similarity.mean()
            
        elif self.loss_type == 'infonce':
            # InfoNCE loss
            B = image_proj.shape[0]
            
            # Compute similarity matrix
            logits = torch.matmul(image_proj, text_proj.t()) / self.temperature  # (B, B)
            
            if labels is not None:
                # Supervised contrastive - same class as positive
                labels = labels.unsqueeze(0)  # (1, B)
                mask = (labels.t() == labels).float()  # (B, B)
                mask.fill_diagonal_(0)  # Remove self-similarity
                
                # Multiple positives per anchor
                logits_mask = torch.ones_like(mask)
                logits_mask.fill_diagonal_(0)
                
                # Compute log_prob
                exp_logits = torch.exp(logits) * logits_mask
                log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
                
                # Mean of log-likelihood over positives
                mask_sum = mask.sum(dim=1)
                mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)
                loss = -(mask * log_prob).sum(dim=1) / mask_sum
                loss = loss.mean()
            else:
                # Standard InfoNCE (diagonal as positive pairs)
                labels_infonce = torch.arange(B, device=logits.device)
                loss_i2t = F.cross_entropy(logits, labels_infonce)
                loss_t2i = F.cross_entropy(logits.t(), labels_infonce)
                loss = (loss_i2t + loss_t2i) / 2
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss


class DomainAdapter(nn.Module):
    """
    Bottleneck Domain Adapter.
    Linear -> ReLU -> Linear with residual connection.
    """
    def __init__(self,
                 feature_dim: int = 768,
                 bottleneck_dim: Optional[int] = None,
                 dropout: float = 0.1):
        super().__init__()
        
        if bottleneck_dim is None:
            bottleneck_dim = feature_dim // 4
        
        self.adapter = nn.Sequential(
            nn.Linear(feature_dim, bottleneck_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, feature_dim)
        )
        
        # Layer norm for stability
        self.norm = nn.LayerNorm(feature_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply domain adapter with residual.
        
        Args:
            x: (B, D) input features
            
        Returns:
            adapted: (B, D) adapted features
        """
        residual = x
        adapted = self.adapter(x)
        output = self.norm(residual + adapted)
        return output


class TokenPruning(nn.Module):
    """
    Token pruning module to remove low-importance tokens.
    """
    def __init__(self,
                 pruning_ratio: float = 0.5,
                 pruning_method: str = 'topk'):  # 'topk' or 'threshold'
        super().__init__()
        self.pruning_ratio = pruning_ratio
        self.pruning_method = pruning_method
        
    def compute_importance(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compute L2 norm importance scores."""
        return torch.norm(tokens, dim=-1)
    
    def forward(self, 
                tokens: torch.Tensor,
                return_mask: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prune low-importance tokens.
        
        Args:
            tokens: (B, N, D) input tokens
            return_mask: whether to return pruning mask
            
        Returns:
            pruned_tokens: (B, N', D) pruned tokens
            mask: (B, N) pruning mask (if return_mask=True)
        """
        B, N, D = tokens.shape
        
        # Compute importance
        importance = self.compute_importance(tokens)  # (B, N)
        
        # Determine keep indices
        k = max(1, int(N * (1 - self.pruning_ratio)))
        
        if self.pruning_method == 'topk':
            # Top-k selection
            _, top_indices = torch.topk(importance, k, dim=-1)  # (B, k)
            
            # Gather pruned tokens
            pruned_tokens = torch.stack([
                tokens[i, top_indices[i]] for i in range(B)
            ])  # (B, k, D)
            
        else:  # threshold
            threshold = importance.mean(dim=-1, keepdim=True) * (1 - self.pruning_ratio)
            mask = importance > threshold  # (B, N)
            
            # Variable length - pad to max
            pruned_tokens = []
            for i in range(B):
                kept = tokens[i, mask[i]]
                if kept.shape[0] < k:
                    # Pad with zeros
                    padding = torch.zeros(k - kept.shape[0], D, device=tokens.device, dtype=tokens.dtype)
                    kept = torch.cat([kept, padding], dim=0)
                pruned_tokens.append(kept[:k])
            pruned_tokens = torch.stack(pruned_tokens)
        
        if return_mask:
            # Create mask for kept positions
            mask = torch.zeros(B, N, device=tokens.device, dtype=torch.bool)
            if self.pruning_method == 'topk':
                for i in range(B):
                    mask[i, top_indices[i]] = True
            return pruned_tokens, mask
        
        return pruned_tokens, torch.tensor([])


class MultiLayerFusion(nn.Module):
    """
    Multi-layer feature fusion via concatenation and projection.
    """
    def __init__(self,
                 feature_dim: int = 768,
                 num_layers: int = 4,
                 fusion_method: str = 'concat'):  # 'concat', 'weighted', 'attention'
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
        """
        Fuse multi-layer features.
        
        Args:
            layer_features: List of (B, D) tensors from different layers
            
        Returns:
            fused: (B, D) fused features
        """
        if len(layer_features) != self.num_layers:
            # Adjust if actual number differs
            if len(layer_features) < self.num_layers:
                # Pad with zeros
                pad = [torch.zeros_like(layer_features[0]) 
                       for _ in range(self.num_layers - len(layer_features))]
                layer_features = layer_features + pad
            else:
                # Take last num_layers
                layer_features = layer_features[-self.num_layers:]
        
        if self.fusion_method == 'concat':
            # Concatenate and project
            concat = torch.cat(layer_features, dim=-1)  # (B, D * num_layers)
            fused = self.projection(concat)  # (B, D)
            
        elif self.fusion_method == 'weighted':
            # Weighted sum
            weights = F.softmax(self.layer_weights, dim=0)
            stacked = torch.stack(layer_features, dim=0)  # (num_layers, B, D)
            weighted = stacked * weights.view(-1, 1, 1)
            fused = weighted.sum(dim=0)  # (B, D)
            
        elif self.fusion_method == 'attention':
            # Self-attention across layers
            stacked = torch.stack(layer_features, dim=1)  # (B, num_layers, D)
            attn_out, _ = self.layer_attention(stacked, stacked, stacked)
            fused = attn_out.mean(dim=1)  # (B, D)
        
        return self.norm(fused)


class ModularClassifier(nn.Module):
    """
    Modular output classifier head.
    """
    def __init__(self,
                 feature_dim: int = 768,
                 num_classes: int = 100,
                 hidden_dim: Optional[int] = None,
                 dropout: float = 0.1,
                 use_bottleneck: bool = False):
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = feature_dim
        
        if use_bottleneck:
            self.classifier = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes)
            )
        else:
            self.classifier = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute logits.
        
        Args:
            x: (B, D) features
            
        Returns:
            logits: (B, num_classes)
        """
        return self.classifier(x)


class LightweightProjector(nn.Module):
    """
    Low-rank projection for lightweight mode.
    """
    def __init__(self,
                 input_dim: int = 768,
                 output_dim: int = 768,
                 rank: int = 64):
        super().__init__()
        self.rank = rank
        
        # Low-rank decomposition: W = U * V
        self.U = nn.Linear(input_dim, rank, bias=False)
        self.V = nn.Linear(rank, output_dim, bias=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply low-rank projection.
        
        Args:
            x: (B, input_dim) input
            
        Returns:
            output: (B, output_dim) projected output
        """
        return self.V(self.U(x))


class InterpretabilityLogger:
    """
    Logger for interpretability metrics.
    Stores attention weights, token scores, and other debug info.
    """
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.logs = {}
        
    def log(self, name: str, value: torch.Tensor):
        """Log a tensor for interpretability."""
        if self.enabled:
            self.logs[name] = value.detach().cpu()
    
    def get_logs(self) -> Dict[str, torch.Tensor]:
        """Get all logged tensors."""
        return self.logs
    
    def clear(self):
        """Clear logs."""
        self.logs = {}


class AdaptiveRegularization(nn.Module):
    """
    Adaptive regularization with learnable or uncertainty-based weighting.
    """
    def __init__(self,
                 initial_lambda: float = 1.0,
                 adaptive: bool = True,
                 method: str = 'learnable'):  # 'learnable' or 'uncertainty'
        super().__init__()
        self.adaptive = adaptive
        self.method = method
        
        if adaptive:
            if method == 'learnable':
                # Learnable log-lambda for stability
                self.log_lambda = nn.Parameter(torch.tensor(math.log(initial_lambda)))
            elif method == 'uncertainty':
                # Uncertainty prediction network
                self.uncertainty_net = nn.Sequential(
                    nn.Linear(1, 16),
                    nn.ReLU(inplace=True),
                    nn.Linear(16, 1),
                    nn.Softplus()  # Ensure positive uncertainty
                )
                self.register_buffer('base_lambda', torch.tensor(initial_lambda))
    
    def get_lambda(self, loss_value: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get current lambda value.
        
        Args:
            loss_value: Optional loss for uncertainty-based weighting
            
        Returns:
            lambda: scalar adaptive weight
        """
        if not self.adaptive:
            return torch.tensor(1.0)
        
        if self.method == 'learnable':
            return torch.exp(self.log_lambda)
        elif self.method == 'uncertainty':
            if loss_value is None:
                return self.base_lambda
            # Higher loss -> higher weight
            uncertainty = self.uncertainty_net(loss_value.view(-1, 1))
            return self.base_lambda * (1 + uncertainty.squeeze())
        
        return torch.tensor(1.0)


class EnhancedTextRefinerConfig:
    """
    Configuration class for all enhancement modules.
    All features are independently toggleable.
    """
    def __init__(self):
        # Step 1: Adaptive Local Cache
        self.adaptive_cache = True
        self.cache_top_k = 25
        self.cache_max_size = 100
        self.cache_selection_method = 'norm'
        
        # Step 2: Feature Aggregation
        self.use_attention_agg = True
        self.agg_num_heads = 8
        self.agg_dropout = 0.1
        
        # Step 3: Cross-Modal Alignment
        self.use_contrastive_align = True
        self.align_projection_dim = 256
        self.align_temperature = 0.07
        self.align_loss_type = 'infonce'
        self.align_loss_weight = 1.0
        
        # Step 4: Domain Adapter
        self.use_adapter = True
        self.adapter_bottleneck_dim = 192  # 768 / 4
        self.adapter_dropout = 0.1
        
        # Step 5: Adaptive Regularization
        self.adaptive_lambda = True
        self.lambda_method = 'learnable'
        self.initial_lambda = 1.0
        
        # Step 6: Token Pruning
        self.token_pruning = True
        self.pruning_ratio = 0.5
        self.pruning_method = 'topk'
        
        # Step 7: Multi-Layer Fusion
        self.multi_layer_fusion = True
        self.fusion_num_layers = 4
        self.fusion_method = 'concat'
        
        # Step 8: Interpretability
        self.debug_mode = False
        
        # Step 9: Modular Classifier (always used)
        self.classifier_hidden_dim = 768
        self.classifier_dropout = 0.1
        self.classifier_use_bottleneck = False
        
        # Step 10: Lightweight Mode
        self.lightweight_mode = False
        self.lightweight_rank = 64
        
        # Training weights
        self.cls_loss_weight = 1.0
        self.kd_loss_weight = 1.0
        self.reg_loss_weight = 0.02
        self.aux_loss_weight = 0.1


# Validation function for Colab

def validate_modules():
    """
    Validate all modules work correctly.
    Run this in Colab to verify implementation.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    config = EnhancedTextRefinerConfig()
    batch_size = 4
    num_tokens = 50
    feature_dim = 768
    num_classes = 100
    
    print("\n" + "="*60)
    print("VALIDATING ENHANCED TEXTREFINER MODULES")
    print("="*60)
    
    # Test 1: Adaptive Local Cache
    print("\n[1] Testing AdaptiveLocalCache...")
    cache = AdaptiveLocalCache(
        feature_dim=feature_dim,
        cache_top_k=config.cache_top_k
    ).to(device)
    
    text_token = torch.randn(batch_size, feature_dim).to(device)
    image_token = torch.randn(num_tokens, feature_dim).to(device)
    
    refined_text, reg_loss = cache(text_token, image_token)
    
    assert refined_text.shape == (batch_size, feature_dim), f"Expected {(batch_size, feature_dim)}, got {refined_text.shape}"
    assert not torch.isnan(reg_loss), "Reg loss is NaN"
    print(f"   Input text: {text_token.shape}")
    print(f"   Refined text: {refined_text.shape}")
    print(f"   Reg loss: {reg_loss.item():.4f}")
    print("   ✓ AdaptiveLocalCache: PASS")
    
    # Test 2: Feature Aggregator
    print("\n[2] Testing FeatureAggregator...")
    aggregator = FeatureAggregator(
        feature_dim=feature_dim,
        num_heads=config.agg_num_heads,
        dropout=config.agg_dropout
    ).to(device)
    
    query_text = torch.randn(batch_size, feature_dim).to(device)
    visual_tokens = torch.randn(batch_size, num_tokens, feature_dim).to(device)
    
    aggregated, attn_weights = aggregator(query_text, visual_tokens)
    
    assert aggregated.shape == (batch_size, feature_dim), f"Expected {(batch_size, feature_dim)}, got {aggregated.shape}"
    assert attn_weights.shape == (batch_size, num_tokens), f"Expected {(batch_size, num_tokens)}, got {attn_weights.shape}"
    print(f"   Query text: {query_text.shape}")
    print(f"   Visual tokens: {visual_tokens.shape}")
    print(f"   Aggregated: {aggregated.shape}")
    print(f"   Attention weights: {attn_weights.shape}")
    print("   ✓ FeatureAggregator: PASS")
    
    # Test 3: Cross-Modal Alignment
    print("\n[3] Testing CrossModalAlignment...")
    aligner = CrossModalAlignment(
        feature_dim=feature_dim,
        projection_dim=config.align_projection_dim,
        temperature=config.align_temperature,
        loss_type=config.align_loss_type
    ).to(device)
    
    image_features = torch.randn(batch_size, feature_dim).to(device)
    text_features = torch.randn(batch_size, feature_dim).to(device)
    labels = torch.arange(batch_size).to(device)
    
    img_proj, txt_proj = aligner(image_features, text_features)
    align_loss = aligner.compute_loss(img_proj, txt_proj, labels)
    
    assert img_proj.shape == (batch_size, config.align_projection_dim)
    assert txt_proj.shape == (batch_size, config.align_projection_dim)
    assert not torch.isnan(align_loss), "Align loss is NaN"
    print(f"   Image features: {image_features.shape}")
    print(f"   Text features: {text_features.shape}")
    print(f"   Projected image: {img_proj.shape}")
    print(f"   Projected text: {txt_proj.shape}")
    print(f"   Alignment loss: {align_loss.item():.4f}")
    print("   ✓ CrossModalAlignment: PASS")
    
    # Test 4: Domain Adapter
    print("\n[4] Testing DomainAdapter...")
    adapter = DomainAdapter(
        feature_dim=feature_dim,
        bottleneck_dim=config.adapter_bottleneck_dim,
        dropout=config.adapter_dropout
    ).to(device)
    
    features = torch.randn(batch_size, feature_dim).to(device)
    adapted = adapter(features)
    
    assert adapted.shape == (batch_size, feature_dim)
    print(f"   Input: {features.shape}")
    print(f"   Output: {adapted.shape}")
    print("   ✓ DomainAdapter: PASS")
    
    # Test 5: Adaptive Regularization
    print("\n[5] Testing AdaptiveRegularization...")
    reg = AdaptiveRegularization(
        initial_lambda=config.initial_lambda,
        adaptive=config.adaptive_lambda,
        method=config.lambda_method
    ).to(device)
    
    dummy_loss = torch.tensor(0.5).to(device)
    lambda_val = reg.get_lambda(dummy_loss)
    
    assert lambda_val.shape == () or lambda_val.shape == torch.Size([])
    assert not torch.isnan(lambda_val), "Lambda is NaN"
    print(f"   Lambda value: {lambda_val.item():.4f}")
    print("   ✓ AdaptiveRegularization: PASS")
    
    # Test 6: Token Pruning
    print("\n[6] Testing TokenPruning...")
    pruner = TokenPruning(
        pruning_ratio=config.pruning_ratio,
        pruning_method=config.pruning_method
    ).to(device)
    
    tokens = torch.randn(batch_size, num_tokens, feature_dim).to(device)
    pruned, mask = pruner(tokens, return_mask=True)
    
    expected_k = max(1, int(num_tokens * (1 - config.pruning_ratio)))
    assert pruned.shape == (batch_size, expected_k, feature_dim), f"Expected {(batch_size, expected_k, feature_dim)}, got {pruned.shape}"
    print(f"   Input tokens: {tokens.shape}")
    print(f"   Pruned tokens: {pruned.shape}")
    print(f"   Mask shape: {mask.shape}")
    print("   ✓ TokenPruning: PASS")
    
    # Test 7: Multi-Layer Fusion
    print("\n[7] Testing MultiLayerFusion...")
    fusion = MultiLayerFusion(
        feature_dim=feature_dim,
        num_layers=config.fusion_num_layers,
        fusion_method=config.fusion_method
    ).to(device)
    
    layer_features = [torch.randn(batch_size, feature_dim).to(device) 
                     for _ in range(config.fusion_num_layers)]
    fused = fusion(layer_features)
    
    assert fused.shape == (batch_size, feature_dim)
    print(f"   Number of layers: {len(layer_features)}")
    print(f"   Fused output: {fused.shape}")
    print("   ✓ MultiLayerFusion: PASS")
    
    # Test 8: Modular Classifier
    print("\n[8] Testing ModularClassifier...")
    classifier = ModularClassifier(
        feature_dim=feature_dim,
        num_classes=num_classes,
        hidden_dim=config.classifier_hidden_dim,
        dropout=config.classifier_dropout,
        use_bottleneck=config.classifier_use_bottleneck
    ).to(device)
    
    features = torch.randn(batch_size, feature_dim).to(device)
    logits = classifier(features)
    
    assert logits.shape == (batch_size, num_classes)
    print(f"   Input: {features.shape}")
    print(f"   Logits: {logits.shape}")
    print("   ✓ ModularClassifier: PASS")
    
    # Test 9: Lightweight Projector
    print("\n[9] Testing LightweightProjector...")
    projector = LightweightProjector(
        input_dim=feature_dim,
        output_dim=feature_dim,
        rank=config.lightweight_rank
    ).to(device)
    
    features = torch.randn(batch_size, feature_dim).to(device)
    projected = projector(features)
    
    assert projected.shape == (batch_size, feature_dim)
    print(f"   Input: {features.shape}")
    print(f"   Output: {projected.shape}")
    print("   ✓ LightweightProjector: PASS")
    
    # Test 10: Interpretability Logger
    print("\n[10] Testing InterpretabilityLogger...")
    logger = InterpretabilityLogger(enabled=True)
    logger.log("test_attention", torch.randn(batch_size, num_tokens))
    logger.log("test_tokens", torch.randn(batch_size, feature_dim))
    logs = logger.get_logs()
    
    assert len(logs) == 2
    assert "test_attention" in logs
    assert "test_tokens" in logs
    print(f"   Logged tensors: {list(logs.keys())}")
    print("   ✓ InterpretabilityLogger: PASS")
    
    print("\n" + "="*60)
    print("ALL MODULES VALIDATED SUCCESSFULLY")
    print("="*60)
    
    return True


if __name__ == "__main__":
    validate_modules()
