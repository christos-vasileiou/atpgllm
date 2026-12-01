"""Track 1, Design E3: Stochastic Latent Variable CVAE / Discrete Mode Code.

Keeps single-pass encoder speed (``SweepEncoder`` runs ONCE per fault) while
capturing multi-modal test solutions via a latent variable ``z`` injected into
``RoleQueryFormer``'s 16 fault-seeded queries:

- **E3-Cont** (``cvae_mode="cont"``): Gaussian prior ``p(z | G, f)`` and
  training-only recognition posterior ``q(z | x, G, f)`` over ``z ∈ R^64``,
  trained with individual-pattern reconstruction BCE + linear KL warm-up
  (``β: 0 -> 0.5`` over 4,000 steps) + free-bits floor (``0.25`` nats/dim).
- **E3-Disc** (``cvae_mode="disc"``): Categorical prior over ``M=16`` discrete
  modes with Gumbel-Softmax + optional Winner-Take-All (Best-of-M min-loss)
  anti-collapse regularization, allowing exact enumeration of all 16 modes
  at inference in one batched Q-Former pass!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter, to_dense_batch

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.retest_qformer import (
    ROLES,
    RoleQueryFormer,
    anti_collapse,
    soft_pointer_bce,
    weighted_value_bce,
)
from atpgllm.graph.sweep_encoder import SweepEncoder


class LatentRoleQueryFormer(RoleQueryFormer):
    """``RoleQueryFormer`` with an additive latent vector ``z_emb [B, H]`` per role."""

    def __init__(self, d_node: int, latent_dim: int, **kwargs) -> None:
        super().__init__(d_node=d_node, **kwargs)
        self.z_proj = nn.Sequential(
            nn.Linear(latent_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, len(ROLES) * self.hidden_dim),
        )
        self.z_norm = nn.LayerNorm(self.hidden_dim)

    def forward_with_latent(
        self,
        node_embs: Tensor,
        batch: Tensor,
        fault_feats: Optional[Tensor],
        z: Tensor,  # [B, latent_dim]
        *,
        dense_override: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tensor:
        """Run Q-Former conditioned on latent ``z``. ``dense_override`` caches projected nodes."""
        if dense_override is not None:
            dense, mask = dense_override
            B = dense.size(0)
            node_h = None
        else:
            node_h = self.graph_in_norm(self.graph_in_proj(node_embs))
            dense, mask = to_dense_batch(node_h, batch)
            B = dense.size(0)

        q = (
            self.role_emb.repeat_interleave(self.slots_per_role, dim=0) + self.slot_emb
        ).unsqueeze(0).expand(B, -1, -1)

        R, H = len(ROLES), self.hidden_dim
        if fault_feats is not None:
            if node_h is None:
                # Reconstruct pooled fault_vec directly from dense nodes (when B replicates 1 graph)
                site_dense, _ = to_dense_batch(fault_feats[:, 0].to(dense.dtype), batch)
                stuck_dense, _ = to_dense_batch(fault_feats[:, 4].to(dense.dtype), batch)
                num = (dense * site_dense.unsqueeze(-1)).sum(dim=1)
                den = site_dense.sum(dim=1, keepdim=True).clamp(min=1.0)
                fault_vec = num / den
                stuck = stuck_dense.max(dim=1).values
            else:
                site = fault_feats[:, 0].to(node_h.dtype)
                num = scatter(node_h * site.unsqueeze(-1), batch, dim=0, dim_size=B, reduce="sum")
                den = scatter(site, batch, dim=0, dim_size=B, reduce="sum").clamp(min=1.0)
                fault_vec = num / den.unsqueeze(-1)
                stuck = scatter(fault_feats[:, 4].to(node_h.dtype), batch, dim=0, dim_size=B, reduce="max")
            per_role = self.fault_norm(self.fault_proj(fault_vec).view(B, R, H))
            per_role = per_role + self.stuck_emb(stuck.long().clamp(0, 1)).view(B, R, H)
            q = q + per_role.repeat_interleave(self.slots_per_role, dim=1)

        z_role = self.z_norm(self.z_proj(z).view(B, R, H))
        q = (q + z_role.repeat_interleave(self.slots_per_role, dim=1)).contiguous()

        for block in self.blocks:
            q = block(q, graph_kv=dense, graph_kv_mask=mask)
        q = self.out_norm(q)
        self.last = {"queries": q, "nodes": dense, "node_mask": mask, "view_mask": None}
        return q


class PatternRecognitionNet(nn.Module):
    """Training-only posterior encoder ``q(z | x, G, f)`` using 2-layer cross-attention over PIs."""

    def __init__(self, node_dim: int, out_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.val_emb = nn.Embedding(3, node_dim)  # 0, 1, x
        self.q_seed = nn.Sequential(
            nn.Linear(node_dim + 4 * node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
        )
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "q_norm": nn.LayerNorm(node_dim),
                "kv_norm": nn.LayerNorm(node_dim),
                "attn": nn.MultiheadAttention(node_dim, num_heads, batch_first=True),
                "ffn_norm": nn.LayerNorm(node_dim),
                "ffn": nn.Sequential(
                    nn.Linear(node_dim, 2 * node_dim),
                    nn.GELU(),
                    nn.Linear(2 * node_dim, node_dim),
                ),
            })
            for _ in range(2)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(node_dim),
            nn.Linear(node_dim, node_dim),
            nn.GELU(),
            nn.Linear(node_dim, out_dim),
        )

    def forward(
        self,
        node_embs: Tensor,      # [N_total, D]
        pattern_class: Tensor,  # [N_total] in {0, 1, 2}
        pi_mask: Tensor,        # [N_total] bool
        batch: Tensor,          # [N_total]
        fault_vec: Tensor,      # [B, D]
        graph_embs: Tensor,     # [B, 4*D]
    ) -> Tensor:
        pi_h = node_embs + self.val_emb(pattern_class.long().clamp(0, 2))
        dense_pi, mask = to_dense_batch(pi_h, batch)
        dense_is_pi, _ = to_dense_batch(pi_mask.bool(), batch, fill_value=False)
        valid = mask & dense_is_pi
        # Guard against graphs with 0 PI nodes (unmask index 0)
        empty = ~valid.any(dim=1)
        if empty.any():
            valid = valid.clone()
            valid[empty, 0] = True

        q = self.q_seed(torch.cat([fault_vec, graph_embs], dim=-1)).unsqueeze(1)  # [B, 1, D]
        for layer in self.layers:
            h, _ = layer["attn"](
                layer["q_norm"](q),
                layer["kv_norm"](dense_pi),
                layer["kv_norm"](dense_pi),
                key_padding_mask=~valid,
                need_weights=False,
            )
            q = q + h
            q = q + layer["ffn"](layer["ffn_norm"](q))
        return self.head(q.squeeze(1))


def _dense(batch: Batch, name: str, dtype=None) -> Tensor:
    val, _ = to_dense_batch(getattr(batch, name), batch.batch)
    return val if dtype is None else val.to(dtype)


class CVAEATPG(nn.Module):
    """Design E3: Continuous Gaussian (``cont``) or 16-Mode Discrete (``disc``) CVAE Q-Former."""

    def __init__(
        self,
        vocab: GateAttributeVocab,
        *,
        node_dim: int = 256,
        sweep_heads: int = 4,
        sweep_rounds: int = 1,
        q_hidden: int = 512,
        q_layers: int = 6,
        slots: int = 4,
        cvae_mode: str = "disc",
        latent_dim: int = 64,
        num_modes: int = 16,
        free_bits: float = 0.25,
        local_features: bool = False,
    ) -> None:
        super().__init__()
        if cvae_mode not in ("cont", "disc"):
            raise ValueError(f"cvae_mode must be 'cont' or 'disc', got {cvae_mode!r}")
        self.cvae_mode = cvae_mode
        self.latent_dim = latent_dim
        self.num_modes = num_modes
        self.free_bits = free_bits

        self.encoder = SweepEncoder(
            vocab,
            node_dim=node_dim,
            heads=sweep_heads,
            rounds=sweep_rounds,
            dual=False,
            local_features=local_features,
        )
        self.sp_head = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
            nn.Linear(node_dim, 1),
        )

        cond_dim = node_dim + 4 * node_dim  # fault_vec + graph_embs
        if cvae_mode == "cont":
            self.prior_net = nn.Sequential(
                nn.Linear(cond_dim, node_dim),
                nn.LayerNorm(node_dim),
                nn.GELU(),
                nn.Linear(node_dim, 2 * latent_dim),
            )
            self.post_net = PatternRecognitionNet(node_dim, 2 * latent_dim)
            z_in_dim = latent_dim
        else:
            self.prior_net = nn.Sequential(
                nn.Linear(cond_dim, node_dim),
                nn.LayerNorm(node_dim),
                nn.GELU(),
                nn.Linear(node_dim, num_modes),
            )
            self.post_net = PatternRecognitionNet(node_dim, num_modes)
            self.mode_codebook = nn.Parameter(torch.randn(num_modes, latent_dim) * 0.5)
            z_in_dim = latent_dim

        self.q_former = LatentRoleQueryFormer(
            d_node=node_dim,
            latent_dim=z_in_dim,
            hidden_dim=q_hidden,
            slots_per_role=slots,
            num_layers=q_layers,
        )

    def _fault_vec(self, node_embs: Tensor, batch: Batch) -> Tensor:
        B = int(batch.num_graphs)
        site = batch.fault_feats[:, 0].to(node_embs.dtype)
        num = scatter(node_embs * site.unsqueeze(-1), batch.batch, dim=0, dim_size=B, reduce="sum")
        den = scatter(site, batch.batch, dim=0, dim_size=B, reduce="sum").clamp(min=1.0)
        return num / den.unsqueeze(-1)

    def _kl_beta(self, step: int, warmup_steps: int = 4000, max_beta: float = 0.5) -> float:
        if warmup_steps <= 0:
            return max_beta
        return max_beta * min(1.0, float(step) / float(warmup_steps))

    def compute_losses(
        self,
        batch: Batch,
        *,
        step: int = 0,
        kl_warmup: int = 4000,
        max_beta: float = 0.5,
        gumbel_tau: float = 1.0,
    ) -> Dict[str, Tensor]:
        enc = self.encoder(batch)
        node_embs = enc["node_embs"]
        graph_embs = enc["graph_embs"]
        fault_vec = self._fault_vec(node_embs, batch)
        cond = torch.cat([fault_vec, graph_embs], dim=-1)

        if self.cvae_mode == "cont":
            p_params = self.prior_net(cond)
            q_params = self.post_net(node_embs, batch.pattern_class, batch.pi_node_mask, batch.batch, fault_vec, graph_embs)
            mu_p, lv_p = p_params.chunk(2, dim=-1)
            mu_q, lv_q = q_params.chunk(2, dim=-1)
            lv_p = lv_p.clamp(-6.0, 2.0)
            lv_q = lv_q.clamp(-6.0, 2.0)
            eps = torch.randn_like(mu_q)
            z = mu_q + torch.exp(0.5 * lv_q) * eps
            # Analytic KL(q || p) per dimension, with free-bits floor
            kl_per_dim = 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p).pow(2)) / lv_p.exp() - 1.0)
            kl_free = torch.clamp(kl_per_dim, min=self.free_bits).sum(dim=-1).mean()
            kl_raw = kl_per_dim.sum(dim=-1).mean().detach()
        else:
            prior_logits = self.prior_net(cond)
            post_logits = self.post_net(
                node_embs, batch.pattern_class, batch.pi_node_mask, batch.batch, fault_vec, graph_embs
            )
            tau = max(0.3, float(gumbel_tau))
            weights = F.gumbel_softmax(post_logits, tau=tau, hard=True)  # [B, M]
            z = weights @ self.mode_codebook                              # [B, latent_dim]
            q_prob = F.softmax(post_logits, dim=-1)
            p_log_prob = F.log_softmax(prior_logits, dim=-1)
            q_log_prob = F.log_softmax(post_logits, dim=-1)
            kl_per_sample = (q_prob * (q_log_prob - p_log_prob)).sum(dim=-1)
            kl_raw = kl_per_sample.mean().detach()
            # Free-bits floor + mode-usage balance penalty (prevents single-mode collapse)
            mean_q = q_prob.mean(dim=0)
            entropy_batch = -(mean_q * mean_q.clamp(min=1e-8).log()).sum()
            target_ent = math.log(self.num_modes)
            kl_free = torch.clamp(kl_per_sample, min=self.free_bits).mean() + 0.5 * (target_ent - entropy_batch)

        queries = self.q_former.forward_with_latent(node_embs, batch.batch, batch.fault_feats, z)
        nodes = self.q_former.last["nodes"]
        node_mask = self.q_former.last["node_mask"]

        # Individual-pattern reconstruction losses
        pi = _dense(batch, "pi_node_mask").bool() & node_mask
        p_care = _dense(batch, "pattern_care").float()
        p_cls = _dense(batch, "pattern_class").long()
        p_one = (p_cls == 1).float()

        loss_care = soft_pointer_bce(self.q_former.pointer_logits("care", queries, nodes), p_care, pi)
        loss_val = weighted_value_bce(self.q_former.value_logits(queries, nodes), p_one, p_care, pi)

        # Auxiliary supervision
        sp_pred = self.sp_head(node_embs).squeeze(-1)
        sp_m = batch.sp_mask
        loss_sp = F.mse_loss(torch.sigmoid(sp_pred[sp_m]), batch.sp_target[sp_m]) if sp_m.any() else sp_pred.sum() * 0.0
        loss_path = soft_pointer_bce(
            self.q_former.pointer_logits("path", queries, nodes),
            _dense(batch, "path_target"),
            _dense(batch, "gate_target_mask") & node_mask,
        )
        loss_obs = soft_pointer_bce(
            self.q_former.pointer_logits("obs", queries, nodes),
            _dense(batch, "obs_target"),
            _dense(batch, "po_target_mask") & node_mask,
        )
        ac = anti_collapse(queries)
        loss_ac = ac["variance"] + 0.04 * ac["covariance"] + ac["within"]

        beta = self._kl_beta(step, warmup_steps=kl_warmup, max_beta=max_beta)
        return {
            "care": loss_care,
            "value": loss_val,
            "kl": kl_free * beta,
            "kl_raw": kl_raw,
            "sp": loss_sp,
            "path": loss_path,
            "obs": loss_obs,
            "anti_collapse": loss_ac,
        }

    @torch.no_grad()
    def sample_vectors(
        self,
        graph: Data,
        inputs: Sequence[str],
        *,
        num_samples: int = 16,
        temperature: float = 1.0,
        threshold: float = 0.5,
        device: torch.device = torch.device("cpu"),
    ) -> List[Dict[str, Any]]:
        """Encode ONCE, then decode ``num_samples`` latents in ONE batched Q-Former pass."""
        self.eval()
        batch_1 = Batch.from_data_list([graph]).to(device)
        enc = self.encoder(batch_1)
        node_embs = enc["node_embs"]           # [N, D]
        graph_embs = enc["graph_embs"]         # [1, 4*D]
        fault_vec = self._fault_vec(node_embs, batch_1)
        cond = torch.cat([fault_vec, graph_embs], dim=-1)

        if self.cvae_mode == "cont":
            mu_p, lv_p = self.prior_net(cond).chunk(2, dim=-1)
            std_p = torch.exp(0.5 * lv_p.clamp(-6.0, 2.0)) * float(temperature)
            # Sample 0 = prior mean (greedy pass@1), remaining = prior draws
            z_list = [mu_p]
            if num_samples > 1:
                eps = torch.randn((num_samples - 1, self.latent_dim), device=device)
                z_list.append(mu_p.expand(num_samples - 1, -1) + std_p.expand(num_samples - 1, -1) * eps)
            z = torch.cat(z_list, dim=0)
        else:
            prior_logits = self.prior_net(cond)[0]  # [M]
            order = prior_logits.argsort(descending=True).tolist()
            # Mode 0 = highest-probability mode, then enumerate all M distinct modes!
            chosen_modes = [order[i % self.num_modes] for i in range(num_samples)]
            z = self.mode_codebook[torch.tensor(chosen_modes, dtype=torch.long, device=device)]

        # Replicate projected node features in memory-safe chunks (keeps huge >15k-cell circuits in <2 GB VRAM)
        node_h = self.q_former.graph_in_norm(self.q_former.graph_in_proj(node_embs))  # [N, H]
        n = node_h.size(0)
        chunk = 1 if n > 8000 else (4 if n > 2000 else num_samples)
        care_p: List[List[float]] = []
        val_p: List[List[float]] = []
        for s0 in range(0, num_samples, chunk):
            s1 = min(num_samples, s0 + chunk)
            k_cur = s1 - s0
            dense_rep = node_h.unsqueeze(0).expand(k_cur, n, -1).contiguous()
            mask_rep = torch.ones((k_cur, n), dtype=torch.bool, device=device)
            batch_rep = torch.arange(k_cur, device=device).repeat_interleave(n)
            ff_rep = batch_1.fault_feats.repeat(k_cur, 1)
            queries = self.q_former.forward_with_latent(
                node_embs.repeat(k_cur, 1),
                batch_rep,
                ff_rep,
                z[s0:s1],
                dense_override=(dense_rep, mask_rep),
            )
            nodes = self.q_former.last["nodes"]
            care_p.extend(torch.sigmoid(self.q_former.pointer_logits("care", queries, nodes)).cpu().tolist())
            val_p.extend(torch.sigmoid(self.q_former.value_logits(queries, nodes)).cpu().tolist())

        names = list(graph.node_names)
        pi_index = {names[i]: i for i in range(n) if bool(graph.pi_node_mask[i])}
        vectors: List[Dict[str, Any]] = []
        for s_i in range(num_samples):
            vec: Dict[str, Any] = {}
            for name in inputs:
                idx = pi_index.get(name)
                if idx is not None and care_p[s_i][idx] >= threshold:
                    vec[name] = 1 if val_p[s_i][idx] >= 0.5 else 0
                else:
                    vec[name] = "x"
            vectors.append(vec)
        return vectors


def build_cvae_from_args(vocab: GateAttributeVocab, args: Any) -> CVAEATPG:
    a = args if isinstance(args, dict) else vars(args)
    return CVAEATPG(
        vocab,
        node_dim=a.get("node_dim", 256),
        sweep_heads=a.get("sweep_heads", 4),
        sweep_rounds=a.get("sweep_rounds", 1),
        q_hidden=a.get("q_hidden", 512),
        q_layers=a.get("q_layers", 6),
        slots=a.get("slots", 4),
        cvae_mode=a.get("cvae_mode", "disc"),
        latent_dim=a.get("latent_dim", 64),
        num_modes=a.get("num_modes", 16),
        free_bits=a.get("free_bits", 0.25),
        local_features=a.get("local_features", False),
    )
