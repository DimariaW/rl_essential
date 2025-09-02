
import numpy as np
import torch


def self_regularized_policy_optimization_loss(
        logits: torch.Tensor, action: torch.Tensor, behavior_log_prob: torch.Tensor, normalized_adv: torch.Tensor,
        action_head_mask: torch.Tensor | None = None, action_mask: torch.Tensor | None = None,
        temperature: float = 1., mix_random_ratio: float = 0., threshold: float = 8.0, rho_epsilon: float = 0.2, rho_eta: float = 2.0, hedge_coef: float = 1.0
        ) -> tuple[torch.Tensor, torch.Tensor]:
    
    # 1. get log_prob, prob, random_prob, mix_prob
    logits_detach = logits.detach()
    log_probs_detach = logits_detach - torch.logsumexp(logits_detach, dim=-1, keepdim=True)
    probs_detach = torch.exp(log_probs_detach)

    logits_detach_temp = logits_detach / temperature
    log_probs_detach_temp = logits_detach_temp - torch.logsumexp(logits_detach_temp, dim=-1, keepdim=True)
    probs_detach_temp = torch.exp(log_probs_detach_temp)

    if action_mask is not None:
        random_probs = action_mask / torch.sum(action_mask, dim=-1, keepdim=True)
    else:
        random_probs = 1. / logits_detach.shape[-1]
    mix_probs = probs_detach_temp + mix_random_ratio*(random_probs-probs_detach_temp)

    # 2. get act_logits weighted by mix_prob
    mix_act_prob = mix_probs.gather(dim=-1, index=action.unsqueeze(-1)).squeeze(-1)
    act_logits = logits.gather(dim=-1, index=action.unsqueeze(-1)).squeeze(-1)
    act_logits_pos_adv = (act_logits <= threshold) * act_logits * mix_act_prob
    act_logits_neg_adv = (act_logits >= -threshold) * act_logits * mix_act_prob

    # 3. get other logits sum
    num_actions = logits_detach.shape[-1]
    action_onehot = torch.nn.functional.one_hot(action, num_actions)
    _logits_sum_pos_adv = (logits_detach >= -threshold) * (1. - action_onehot) * logits * mix_probs
    if action_mask is not None:
        _logits_sum_pos_adv[~action_mask] = 0.
    logits_sum_pos_adv = torch.sum(_logits_sum_pos_adv, dim=-1)

    _logits_sum_neg_adv = (logits_detach <= threshold) * (1. - action_onehot) * logits * mix_probs
    if action_mask is not None:
        _logits_sum_neg_adv[~action_mask] = 0.
    logits_sum_neg_adv = torch.sum(_logits_sum_neg_adv, dim=-1)

    # 4. get rho
    act_log_prob = log_probs_detach.gather(dim=-1, index=action.unsqueeze(-1)).squeeze(-1)
    log_rho = act_log_prob - behavior_log_prob
    rho = torch.exp(log_rho)
   
    # 5. get actor_loss
    act_prob = probs_detach.gather(dim=-1, index=action.unsqueeze(-1)).squeeze(-1)
    act_loss_inside = (normalized_adv >= 0) * (rho <= 1+rho_epsilon) * \
                        ( (1. - act_prob) * act_logits_pos_adv - act_prob * logits_sum_pos_adv) +\
                      (normalized_adv < 0) * ( rho >= 1-rho_epsilon) * (rho <= 1 + rho_eta) *\
                        ( (1. - act_prob) * act_logits_neg_adv - act_prob * logits_sum_neg_adv)
    actor_loss: torch.Tensor = - (hedge_coef * act_loss_inside * normalized_adv / torch.clip(torch.exp(behavior_log_prob), min=0.001))
    if action_head_mask is not None:
        actor_loss[~action_head_mask] = 0.
    
    ## clipped info
    clipped = (rho < 1 - rho_epsilon) | (rho > 1 + rho_epsilon)
    
    return actor_loss, clipped


def entropy_loss(
        logits: torch.Tensor, 
        action_head_mask: torch.Tensor | None = None, 
        action_mask: torch.Tensor|None = None) -> torch.Tensor:
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    probs = torch.exp(log_probs)
    if action_mask is not None:
        log_probs[~action_mask] = 0.
    entropy_loss = torch.sum(probs * log_probs, dim=-1)
    if action_head_mask is not None:
        entropy_loss[~action_head_mask] = 0.
    return entropy_loss


def kl_loss(p_logits: torch.Tensor, q_logits: torch.Tensor, 
        action_head_mask: torch.Tensor | None = None, 
        action_mask: torch.Tensor|None = None):
    p_log_probs = p_logits - torch.logsumexp(p_logits, dim=-1, keepdim=True)
    q_log_probs = q_logits - torch.logsumexp(q_logits, dim=-1, keepdim=True)
    p_probs = torch.exp(p_log_probs)
    if action_mask is not None:
        p_log_probs[~action_mask] = 0.
        q_log_probs[~action_mask] = 0.
    kl_loss = torch.sum(p_probs * (p_log_probs - q_log_probs), dim=-1)
    if action_head_mask is not None:
        kl_loss[~action_head_mask] = 0.
    return kl_loss

    