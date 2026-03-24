"""
Enhanced TextRefiner Trainer - integrates all modular enhancements.
This file replaces the original textrefiner.py
"""

import copy
import os.path as osp
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
import math

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from .imagenet_templates import IMAGENET_TEMPLATES
from tqdm import tqdm
from dassl.utils import save_checkpoint
from clip.model import VisionTransformer, convert_weights

# Import enhanced modules
from .enhanced_modules import (
    AdaptiveLocalCache, FeatureAggregator, CrossModalAlignment,
    DomainAdapter, TokenPruning, MultiLayerFusion, ModularClassifier,
    LightweightProjector, InterpretabilityLogger, AdaptiveRegularization,
    EnhancedTextRefinerConfig
)

_tokenizer = _Tokenizer()


class Feature_Trans_Module_two_layer(nn.Module):
    def __init__(self, input_dim=100, out_dim=256):
        super(Feature_Trans_Module_two_layer, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_dim, out_dim, 1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, 1)
        )
    
    def forward(self, input_feat):
        final_feat = self.conv1(input_feat.unsqueeze(-1).unsqueeze(-1))
        return final_feat.squeeze(-1).squeeze(-1)


def load_clip_to_cpu_teacher(cfg, zero_shot_model=False):
    backbone_name = cfg.TRAINER.PROMPTKD.TEACHER_NAME
    
    if backbone_name == "ViT-B/16":
        model_path = './clip/ViT-B-16.pt'
    elif backbone_name == "ViT-L/14":
        model_path = './clip/ViT-L-14.pt'
    elif backbone_name == "ViT-B/32":
        model_path = './clip/ViT-B-32.pt'
    else:
        print('enter the wrong teacher name.')
    
    print(f"CLIP Teacher name is {backbone_name}")
    
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    
    design_details = {"trainer": 'IVLP',
                      "vision_depth": 9,
                      "language_depth": 9,
                      "vision_ctx": 4,
                      "language_ctx": 4}
    
    model = clip.build_model(state_dict or model.state_dict(), design_details)
    return model


def load_clip_to_cpu(cfg, zero_shot_model=False):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    model_path = './clip/ViT-B-16.pt'
    
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    
    design_details = {"trainer": 'IVLP',
                      "vision_depth": cfg.TRAINER.PROMPTKD.PROMPT_DEPTH_VISION,
                      "language_depth": cfg.TRAINER.PROMPTKD.PROMPT_DEPTH_TEXT,
                      "vision_ctx": cfg.TRAINER.PROMPTKD.N_CTX_VISION,
                      "language_ctx": cfg.TRAINER.PROMPTKD.N_CTX_TEXT}
    model = clip.build_model(state_dict or model.state_dict(), design_details)
    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class VLPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model, is_teacher):
        super().__init__()
        n_cls = len(classnames)
        assert cfg.TRAINER.PROMPTKD.PROMPT_DEPTH_TEXT >= 1
        n_ctx = cfg.TRAINER.PROMPTKD.N_CTX_TEXT
        ctx_init = cfg.TRAINER.PROMPTKD.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize
        
        self.trainer_name = cfg.TRAINER.NAME
        self.train_modal = cfg.TRAINER.MODAL
        
        if ctx_init and n_ctx <= 4:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = n_ctx
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        
        print(f"Independent V-L design")
        print(f'Initial text context: "{prompt_prefix}"')
        print(f"Number of context words (tokens) for Language prompting: {n_ctx}")
        print(f"Number of context words (tokens) for Vision prompting: {cfg.TRAINER.PROMPTKD.N_CTX_VISION}")
        self.ctx = nn.Parameter(ctx_vectors)

        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        
        print(f'classnames size is {len(classnames)}')

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
        
        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts

        if self.train_modal == "base2novel":
            self.register_buffer("token_prefix", embedding[:math.ceil(self.n_cls / 2), :1, :])
            self.register_buffer("token_suffix", embedding[:math.ceil(self.n_cls / 2), 1 + n_ctx:, :])
            self.register_buffer("token_prefix2", embedding[math.ceil(self.n_cls / 2):, :1, :])
            self.register_buffer("token_suffix2", embedding[math.ceil(self.n_cls / 2):, 1 + n_ctx:, :])
        elif self.train_modal == "cross":
            self.register_buffer("token_prefix", embedding[:, :1, :])
            self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])
            self.register_buffer("token_prefix2", embedding[:, :1, :])
            self.register_buffer("token_suffix2", embedding[:, 1 + n_ctx:, :])

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        prompts = torch.cat([prefix, ctx, suffix], dim=1)
        return prompts

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.trainer_name == "PromptKD" and self.train_modal == "base2novel":
            prefix = torch.cat([prefix, self.token_prefix2], dim=0)
            suffix = torch.cat([suffix, self.token_suffix2], dim=0)

        prompts = self.construct_prompts(ctx, prefix, suffix)
        return prompts


class EnhancedCustomCLIP(nn.Module):
    """
    Enhanced Custom CLIP with all modular features.
    """
    def __init__(self, cfg, classnames, clip_model, enhanced_config=None):
        super().__init__()
        self.image_encoder = clip_model.visual
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.n_cls = len(classnames)
        self.cfg = cfg
        
        # Enhanced config
        self.enhanced_config = enhanced_config or EnhancedTextRefinerConfig()
        config = self.enhanced_config
        
        # Device handling for Colab
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        feature_dim = 768
        
        # Standard transformations
        self.VPT_image_trans = Feature_Trans_Module_two_layer(512, 768)
        self.VPT_image_trans = self.VPT_image_trans.to(self.device)
        convert_weights(self.VPT_image_trans)

        self.mid_image_trans = Feature_Trans_Module_two_layer(512, 768)
        self.mid_image_trans = self.mid_image_trans.to(self.device)
        convert_weights(self.mid_image_trans)
        
        # Step 6: Token Pruning (applied to visual features)
        if config.token_pruning:
            self.token_pruner = TokenPruning(
                pruning_ratio=config.pruning_ratio,
                pruning_method=config.pruning_method
            ).to(self.device)
        else:
            self.token_pruner = None
        
        # Step 2: Feature Aggregator (for visual-text aggregation)
        if config.use_attention_agg:
            self.feature_aggregator = FeatureAggregator(
                feature_dim=feature_dim,
                num_heads=config.agg_num_heads,
                dropout=config.agg_dropout
            ).to(self.device)
        else:
            self.feature_aggregator = None
        
        # Step 3: Cross-Modal Alignment
        if config.use_contrastive_align:
            self.cross_modal_align = CrossModalAlignment(
                feature_dim=feature_dim,
                projection_dim=config.align_projection_dim,
                temperature=config.align_temperature,
                loss_type=config.align_loss_type
            ).to(self.device)
        else:
            self.cross_modal_align = None
        
        # Step 4: Domain Adapter (for feature adaptation)
        if config.use_adapter:
            self.domain_adapter = DomainAdapter(
                feature_dim=feature_dim,
                bottleneck_dim=config.adapter_bottleneck_dim,
                dropout=config.adapter_dropout
            ).to(self.device)
        else:
            self.domain_adapter = None
        
        # Step 7: Multi-Layer Fusion
        if config.multi_layer_fusion:
            self.multi_layer_fusion = MultiLayerFusion(
                feature_dim=feature_dim,
                num_layers=config.fusion_num_layers,
                fusion_method=config.fusion_method
            ).to(self.device)
        else:
            self.multi_layer_fusion = None
        
        # Step 9: Modular Classifier
        self.classifier = ModularClassifier(
            feature_dim=feature_dim,
            num_classes=self.n_cls,
            hidden_dim=config.classifier_hidden_dim,
            dropout=config.classifier_dropout,
            use_bottleneck=config.classifier_use_bottleneck
        ).to(self.device)
        
        # Step 10: Lightweight Mode (low-rank projections)
        if config.lightweight_mode:
            self.lightweight_projector = LightweightProjector(
                input_dim=feature_dim,
                output_dim=feature_dim,
                rank=config.lightweight_rank
            ).to(self.device)
        else:
            self.lightweight_projector = None
        
        # Step 8: Interpretability Logger
        self.logger = InterpretabilityLogger(enabled=config.debug_mode)
        
    def forward(self, image, text_features=None, label=None):
        """
        Enhanced forward pass with all modules.
        
        Args:
            image: Input images (B, C, H, W)
            text_features: Optional (n_cls, D) text features for cross-modal
            label: Optional labels
            
        Returns:
            Dictionary with all outputs
        """
        logit_scale = self.logit_scale.exp()
        
        # Get image features with intermediate layers
        image_features, image_fine = self.image_encoder(image.type(self.dtype), all_layer_outputs=True)
        image_features = self.VPT_image_trans(image_features)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Process visual tokens from intermediate layers
        B, d = image_features.shape
        image_fine_list = []
        image_fine_features = [x[0] for x in image_fine]  # B,N,d
        image_fine_attns = [x[1] for x in image_fine]  # B,1,N
        top_image_fine_list = []
        layers = [-1]
        
        _, _, before_d = image_fine_features[0].shape
        for layer in layers:
            x = image_fine_features[layer]
            x = x.reshape(-1, before_d)
            x = self.mid_image_trans(x)
            x = x.reshape(B, -1, d)
            image_fine_feature = x
            image_fine_list.append(image_fine_feature)
            
            k = 5
            _, indices = torch.topk(image_fine_attns[layer], k=k, dim=-1)
            indices += 1
            indices = torch.cat((torch.zeros(B, 1, dtype=torch.int64, device=self.device), indices), dim=1)
            top_image_fine_feature = torch.gather(x, dim=1, 
                                                    index=indices.unsqueeze(-1).expand(B, k + 1, d))
            
            avg_image_feature = torch.mean(image_fine_feature, dim=1, keepdim=True)
            top_image_fine_feature = torch.cat((top_image_fine_feature, avg_image_feature), dim=1)
            top_image_fine_list.append(top_image_fine_feature.reshape(-1, d))
        
        top_image_fine_list = torch.cat(top_image_fine_list)
        image_fine_list_tensor = torch.cat(image_fine_list)
        
        # Apply token pruning if enabled
        if self.token_pruner is not None and self.training:
            image_fine_pooled = image_fine_list_tensor.reshape(B, -1, d)
            pruned_tokens, prune_mask = self.token_pruner(image_fine_pooled, return_mask=True)
            self.logger.log('pruned_tokens', pruned_tokens)
            self.logger.log('prune_mask', prune_mask)
            # Reshape back for compatibility
            image_fine_pruned = pruned_tokens.reshape(-1, d)
        else:
            image_fine_pruned = image_fine_list_tensor
        
        # Apply lightweight projection if enabled
        if self.lightweight_projector is not None:
            image_features = self.lightweight_projector(image_features)
            image_fine_pruned = self.lightweight_projector(image_fine_pruned)
        
        # Apply domain adapter if enabled
        if self.domain_adapter is not None:
            image_features = self.domain_adapter(image_features)
        
        outputs = {
            'image_features': image_features,
            'logit_scale': logit_scale,
            'image_fine': image_fine_pruned,
            'top_image_fine': top_image_fine_list,
        }
        
        # Feature aggregation if text_features provided
        if text_features is not None and self.feature_aggregator is not None:
            # Aggregate visual features guided by text
            visual_tokens = image_fine_list_tensor.reshape(B, -1, d)
            # Sample visual tokens for efficiency
            visual_tokens_sampled = visual_tokens[:, ::4, :]  # Downsample
            
            aggregated_features, attn_weights = self.feature_aggregator(
                image_features, visual_tokens_sampled
            )
            outputs['aggregated_features'] = aggregated_features
            outputs['visual_attention'] = attn_weights
            self.logger.log('visual_attention', attn_weights)
            
            # Use aggregated features for classification
            features_for_cls = aggregated_features
        else:
            features_for_cls = image_features
        
        # Multi-layer fusion if enabled
        if self.multi_layer_fusion is not None and len(image_fine_list) > 1:
            # Create layer features list
            layer_feats = [image_features] + [f.mean(dim=1) for f in image_fine_list[:3]]
            fused_features = self.multi_layer_fusion(layer_feats)
            outputs['fused_features'] = fused_features
            # Optionally use fused features for classification
            if self.training:
                features_for_cls = fused_features
        
        # Modular classifier
        logits = self.classifier(features_for_cls)
        outputs['logits'] = logits
        
        # Cross-modal alignment if enabled and text_features provided
        if self.cross_modal_align is not None and text_features is not None:
            img_proj, txt_proj = self.cross_modal_align(image_features, text_features)
            outputs['image_proj'] = img_proj
            outputs['text_proj'] = txt_proj
        
        return outputs


class EnhancedCustomCLIP_teacher(nn.Module):
    """
    Enhanced Teacher model (minimal changes from original).
    """
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = VLPromptLearner(cfg, classnames, clip_model, True)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model).cuda()
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
  
    def forward(self, image=None, label=None):
        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts.cuda(), tokenized_prompts.cuda())
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        logit_scale = self.logit_scale.exp()
        
        image_features = self.image_encoder(image.type(self.dtype)) 
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        logits = logit_scale * image_features @ text_features.t()
        
        return image_features, text_features, logits


@TRAINER_REGISTRY.register()
class EnhancedTextRefiner(TrainerX):
    """
    Enhanced TextRefiner with all modular improvements.
    """
    
    def __init__(self, cfg):
        super().__init__(cfg)
        # Initialize enhanced config from cfg
        self.enhanced_config = self._build_enhanced_config(cfg)
        
    def _build_enhanced_config(self, cfg):
        """Build enhanced config from DASSL config."""
        config = EnhancedTextRefinerConfig()
        
        # Try to read from cfg if available
        if hasattr(cfg.TRAINER, 'PROMPTKD'):
            promptkd_cfg = cfg.TRAINER.PROMPTKD
            
            # Map config values if they exist
            if hasattr(promptkd_cfg, 'ADAPTIVE_CACHE'):
                config.adaptive_cache = promptkd_cfg.ADAPTIVE_CACHE
            if hasattr(promptkd_cfg, 'CACHE_TOP_K'):
                config.cache_top_k = promptkd_cfg.CACHE_TOP_K
            if hasattr(promptkd_cfg, 'USE_ATTENTION_AGG'):
                config.use_attention_agg = promptkd_cfg.USE_ATTENTION_AGG
            if hasattr(promptkd_cfg, 'USE_CONTRASTIVE_ALIGN'):
                config.use_contrastive_align = promptkd_cfg.USE_CONTRASTIVE_ALIGN
            if hasattr(promptkd_cfg, 'USE_ADAPTER'):
                config.use_adapter = promptkd_cfg.USE_ADAPTER
            if hasattr(promptkd_cfg, 'ADAPTIVE_LAMBDA'):
                config.adaptive_lambda = promptkd_cfg.ADAPTIVE_LAMBDA
            if hasattr(promptkd_cfg, 'TOKEN_PRUNING'):
                config.token_pruning = promptkd_cfg.TOKEN_PRUNING
            if hasattr(promptkd_cfg, 'MULTI_LAYER_FUSION'):
                config.multi_layer_fusion = promptkd_cfg.MULTI_LAYER_FUSION
            if hasattr(promptkd_cfg, 'DEBUG_MODE'):
                config.debug_mode = promptkd_cfg.DEBUG_MODE
            if hasattr(promptkd_cfg, 'LIGHTWEIGHT_MODE'):
                config.lightweight_mode = promptkd_cfg.LIGHTWEIGHT_MODE
                
            # Loss weights
            if hasattr(promptkd_cfg, 'CLS_LOSS_WEIGHT'):
                config.cls_loss_weight = promptkd_cfg.CLS_LOSS_WEIGHT
            if hasattr(promptkd_cfg, 'ALIGN_LOSS_WEIGHT'):
                config.align_loss_weight = promptkd_cfg.ALIGN_LOSS_WEIGHT
            if hasattr(promptkd_cfg, 'REG_LOSS_WEIGHT'):
                config.reg_loss_weight = promptkd_cfg.REG_LOSS_WEIGHT
            if hasattr(promptkd_cfg, 'AUX_LOSS_WEIGHT'):
                config.aux_loss_weight = promptkd_cfg.AUX_LOSS_WEIGHT
        
        return config
    
    def check_cfg(self, cfg):
        assert cfg.TRAINER.PROMPTKD.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        self.n_cls = len(classnames)
        
        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        clip_model_teacher = load_clip_to_cpu_teacher(cfg)

        if cfg.TRAINER.PROMPTKD.PREC == "fp32" or cfg.TRAINER.PROMPTKD.PREC == "amp":
            clip_model.float()

        print("Building Enhanced Custom CLIP")
        self.model = EnhancedCustomCLIP(cfg, classnames, clip_model, self.enhanced_config)
        self.model_teacher = EnhancedCustomCLIP_teacher(cfg, classnames, clip_model_teacher)
        
        print("Building enhanced adaptive memory")
        # Step 1: Adaptive Local Cache (replaces original Memory)
        config = self.enhanced_config
        if config.adaptive_cache:
            self.memory = AdaptiveLocalCache(
                feature_dim=768,
                max_cache_size=config.cache_max_size,
                cache_top_k=config.cache_top_k,
                selection_method=config.cache_selection_method,
                alpha=0.2,
                momentum=0.8
            ).to(self.device)
        else:
            # Fallback to simple cache
            from .enhanced_modules import AdaptiveLocalCache
            self.memory = AdaptiveLocalCache(feature_dim=768).to(self.device)
        
        # Step 5: Adaptive Regularization
        if config.adaptive_lambda:
            self.adaptive_reg = AdaptiveRegularization(
                initial_lambda=config.initial_lambda,
                adaptive=True,
                method=config.lambda_method
            ).to(self.device)
        else:
            self.adaptive_reg = None
        
        self.train_modal = cfg.TRAINER.MODAL
        
        # Load teacher model
        if cfg.TRAINER.MODAL == "base2novel":
            model_path = './teacher_model/'+str(cfg.DATASET.NAME)+'/VLPromptLearner/model-best.pth.tar'
        elif cfg.TRAINER.MODAL == "cross":
            model_path = './teacher_model/ImageNet-xd/VLPromptLearner_large/model.pth.tar-20'
        
        checkpoint = load_checkpoint(model_path)
        state_dict = checkpoint["state_dict"]
        
        # Remove incompatible keys
        for key in ["prompt_learner.token_prefix", "prompt_learner.token_prefix2",
                   "prompt_learner.token_suffix", "prompt_learner.token_suffix2"]:
            if key in state_dict:
                del state_dict[key]
        
        self.model_teacher.load_state_dict(state_dict, strict=False)
        self.model_teacher.to(self.device)
        self.model_teacher.eval()
        
        print("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"

        for name, param in self.model.named_parameters():
            if name_to_update not in name:
                if "image_trans" in name or "extractor" in name or "VPT" in name or \
                   "aggregator" in name or "align" in name or "adapter" in name or \
                   "fusion" in name or "classifier" in name or "pruner" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)
            else:
                if "ZS_image_encoder" in name:
                    param.requires_grad_(False)

        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {len(enabled)}")
        print(f"Sample parameters: {list(enabled)[:5]}...")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        
        # Build trainable list
        self.trainable_list = nn.ModuleList([])
        self.trainable_list.append(self.model)
        self.trainable_list.append(self.memory)
        
        if self.adaptive_reg is not None:
            self.trainable_list.append(self.adaptive_reg)

        self.optim = build_optimizer(self.trainable_list, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        
        self.register_model("EnhancedVLPromptLearner", self.model, self.optim, self.sched)
        self.register_model("AdaptiveMemory", self.memory, self.optim, self.sched)

        self.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.step_counter = 1
        
        self.scaler = GradScaler() if cfg.TRAINER.PROMPTKD.PREC == "amp" else None
        
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

        self.temperature = cfg.TRAINER.PROMPTKD.TEMPERATURE
        
        # Store loss weights
        config = self.enhanced_config
        self.cls_loss_weight = config.cls_loss_weight
        self.align_loss_weight = config.align_loss_weight
        self.reg_loss_weight = config.reg_loss_weight
        self.aux_loss_weight = config.aux_loss_weight
    
    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        with torch.no_grad():
            tea_image_features, tea_text_features, tea_logits = self.model_teacher(image)

        model = self.model
        optim = self.optim
        scaler = self.scaler
        config = self.enhanced_config
        
        prec = self.cfg.TRAINER.PROMPTKD.PREC
        
        if prec == "amp":
            with autocast():
                outputs = model(image, tea_text_features, label)
                # Compute loss
                loss = self._compute_loss(outputs, tea_logits, tea_text_features, label)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            # Forward pass
            outputs = model(image, tea_text_features, label)
            
            # Compute comprehensive loss
            loss, loss_dict = self._compute_loss(outputs, tea_logits, tea_text_features, label)
            
            optim.zero_grad()
            loss.backward()
            optim.step()

        loss_summary = {
            "loss": loss.item(),
            **{k: v.item() if torch.is_tensor(v) else v for k, v in loss_dict.items()}
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.sched.step()

        return loss_summary
    
    def _compute_loss(self, outputs, tea_logits, tea_text_features, labels):
        """
        Compute comprehensive training loss:
        loss = cls_loss + alpha * align_loss + beta * reg_loss + gamma * aux_loss
        """
        config = self.enhanced_config
        loss_dict = {}
        
        image_features = outputs['image_features']
        logit_scale = outputs['logit_scale']
        
        # Step 1: Adaptive memory refinement
        if 'image_fine' in outputs:
            image_fine = outputs['image_fine']
        else:
            # Fallback
            image_fine = image_features
        
        # Get refined text features from adaptive cache
        refined_text, mem_reg_loss = self.memory(tea_text_features.detach(), image_fine)
        
        # Student logits with refined text
        stu_logits = logit_scale * image_features @ refined_text.t()
        
        # Classification loss (knowledge distillation)
        cls_loss = F.kl_div(
            F.log_softmax(stu_logits / self.temperature, dim=1),
            F.softmax(tea_logits / self.temperature, dim=1),
            reduction='sum',
        ) * (self.temperature * self.temperature) / stu_logits.numel()
        
        loss_dict['cls_loss'] = cls_loss
        
        # Step 2: Alignment loss (cross-modal)
        align_loss = torch.tensor(0.0, device=stu_logits.device)
        if config.use_contrastive_align and 'image_proj' in outputs and 'text_proj' in outputs:
            align_loss = self.model.cross_modal_align.compute_loss(
                outputs['image_proj'], outputs['text_proj'], labels
            )
            loss_dict['align_loss'] = align_loss
            align_loss = align_loss * self.align_loss_weight
        
        # Step 3: Regularization loss (memory + adaptive)
        reg_loss = mem_reg_loss
        if self.adaptive_reg is not None:
            adaptive_lambda = self.adaptive_reg.get_lambda(mem_reg_loss)
            reg_loss = mem_reg_loss * adaptive_lambda
        
        loss_dict['reg_loss'] = reg_loss
        reg_loss = reg_loss * self.reg_loss_weight
        
        # Step 4: Auxiliary losses
        aux_loss = torch.tensor(0.0, device=stu_logits.device)
        
        # Feature aggregation consistency loss
        if 'aggregated_features' in outputs:
            # Encourage aggregated features to be similar to original
            agg_consistency = F.mse_loss(outputs['aggregated_features'], image_features)
            aux_loss = aux_loss + 0.1 * agg_consistency
        
        # Multi-layer fusion consistency
        if 'fused_features' in outputs:
            fusion_consistency = F.mse_loss(outputs['fused_features'], image_features)
            aux_loss = aux_loss + 0.05 * fusion_consistency
        
        loss_dict['aux_loss'] = aux_loss
        aux_loss = aux_loss * self.aux_loss_weight
        
        # Combined loss
        total_loss = self.cls_loss_weight * cls_loss + align_loss + reg_loss + aux_loss
        
        return total_loss, loss_dict

    def parse_batch_train(self, batch):
        input_img = batch["img"]
        label = batch["label"]
        input_img = input_img.to(self.device)
        label = label.to(self.device)
        return input_img, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()
        model_file = "model-best.pth.tar" if epoch is None else f"model.pth.tar-{epoch}"

        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch_loaded = checkpoint["epoch"]

            # Remove incompatible keys
            for key in ["prompt_learner.token_prefix", "prompt_learner.token_prefix2",
                       "prompt_learner.token_suffix", "prompt_learner.token_suffix2"]:
                if key in state_dict:
                    del state_dict[key]

            print(f"Loading weights to {name} from '{model_path}' (epoch = {epoch_loaded})")
            self._models[name].load_state_dict(state_dict, strict=False)
            
            if 'Memory' in name or 'AdaptiveMemory' in name:
                if "memory_item" in checkpoint:
                    self._models[name].cache = checkpoint["memory_item"]

    @torch.no_grad()
    def test(self, split=None):
        """Enhanced testing pipeline."""
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        elif split == "train":
            data_loader = self.train_loader
        else:
            split = "test"
            data_loader = self.test_loader

        print(f"Evaluate on the *{split}* set")
        
        for batch in tqdm(data_loader):
            image, label = self.parse_batch_test(batch)
            
            with torch.no_grad():
                tea_image_features, tea_text_features, tea_logits = self.model_teacher(image)
                outputs = self.model(image, tea_text_features)
            
            image_ft = outputs['image_features']
            logit_scale = outputs['logit_scale']
            
            # Get refined text features
            image_fine = outputs.get('image_fine', image_ft)
            refined_text, _ = self.memory(tea_text_features, image_fine)
            
            if self.train_modal == "base2novel":
                if split == "val":
                    output = logit_scale * image_ft @ refined_text[:math.ceil(self.n_cls / 2), :].t()
                elif split == "test":
                    output = logit_scale * image_ft @ refined_text[math.ceil(self.n_cls / 2):, :].t()
            elif self.train_modal == "cross":
                output = logit_scale * image_ft @ refined_text.t()
            
            self.evaluator.process(output, label)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = f"{split}/{k}"
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]
    
    def parse_batch_test(self, batch):
        input_img = batch["img"]
        label = batch["label"]
        input_img = input_img.to(self.device)
        label = label.to(self.device)
        return input_img, label

    def save_model(self, epoch, directory, is_best=False, val_result=None, model_name=""):
        names = self.get_model_names()

        for name in names:
            model_dict = self._models[name].state_dict()
            optim_dict = self._optims[name].state_dict() if self._optims[name] is not None else None
            sched_dict = self._scheds[name].state_dict() if self._scheds[name] is not None else None

            if 'Memory' in name or 'AdaptiveMemory' in name:
                print("save memory item...")
                save_checkpoint(
                    {
                        "memory_item": self._models[name].cache,
                        "state_dict": model_dict,
                        "epoch": epoch + 1,
                        "optimizer": optim_dict,
                        "scheduler": sched_dict,
                        "val_result": val_result
                    },
                    osp.join(directory, name),
                    is_best=is_best,
                    model_name=model_name,
                )
            else:
                save_checkpoint(
                    {
                        "state_dict": model_dict,
                        "epoch": epoch + 1,
                        "optimizer": optim_dict,
                        "scheduler": sched_dict,
                        "val_result": val_result
                    },
                    osp.join(directory, name),
                    is_best=is_best,
                    model_name=model_name,
                )
