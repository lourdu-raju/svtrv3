"""Label-constrained CTC forward-backward and Viterbi occupancies. Alignment targets are detached and calculated in fp32. Based on Graves et al., ICML 2006."""

from __future__ import annotations

import torch

# A finite stand-in for log(0).  Real log-probabilities here are O(-100), so
# -1e9 is zero probability for every practical purpose while keeping the
# arithmetic finite -- `-inf - -inf` is NaN and would poison a whole batch.
NEG = -1e9


@torch.no_grad()
def ctc_state_posteriors(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    input_lengths: torch.Tensor | None = None,
    blank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-timestep occupancy of each label position.

    Args:
        log_probs:      (B, T, C) log-softmax over classes, blank at `blank`
        targets:        (B, L) class indices, zero-padded
        target_lengths: (B,) real label length per sample
        input_lengths:  (B,) usable timesteps per sample, or None for all T

    Returns:
        ``(gamma, blank_occupancy)`` with gamma of shape (B, T, L) holding
        P(position i emits at time t | label) and blank_occupancy (B, T).
        Each timestep's gamma plus its blank occupancy sums to one.
    """
    lp = log_probs.detach().float()
    targets = targets.to(lp.device).long()
    b, t, c = lp.shape
    length = int(targets.shape[1])
    device = lp.device
    if length == 0 or t == 0:
        return lp.new_zeros(b, t, length), lp.new_ones(b, t)

    tl = target_lengths.to(device).long().clamp(0, length)
    repeated = (
        (targets[:, 1:] == targets[:, :-1])
        & (torch.arange(max(length - 1, 0), device=device).view(1, -1) < (tl - 1).view(-1, 1))
    ).sum(-1)
    available = torch.full_like(tl, t) if input_lengths is None else input_lengths.to(device).long()
    feasible = available >= tl + repeated

    if input_lengths is not None:
        il = input_lengths.to(device).long().clamp(1, t)
        if int(il.min()) < t:
            # Force the padded tail to be blank with probability one.  The
            # recursion then runs over the full T unchanged and the padded
            # steps contribute nothing but blank occupancy.
            forced = lp.new_full((c,), NEG)
            forced[blank] = 0.0
            pad = torch.arange(t, device=device).view(1, t) >= il.view(b, 1)
            lp = torch.where(pad.unsqueeze(-1), forced.view(1, 1, c), lp)

    # --- blank-interleaved label: _ y1 _ y2 _ ... _ yL _ ---
    s = 2 * length + 1
    ext = targets.new_full((b, s), blank)
    ext[:, 1::2] = targets[:, :length]

    ar_s = torch.arange(s, device=device).view(1, s)
    valid = ar_s < (2 * tl.view(b, 1) + 1)  # (B, S)
    label_state = ar_s % 2 == 1  # odd states emit

    # A state may be reached from s-2 only across a blank-free skip, and only
    # when the two label states differ -- otherwise the repeated character
    # would collapse into one emission.
    prev2 = torch.full_like(ext, blank)
    prev2[:, 2:] = ext[:, :-2]
    skip = label_state & (ext != prev2) & (ar_s >= 2) & valid

    emit = torch.gather(lp, 2, ext.unsqueeze(1).expand(b, t, s))  # (B, T, S)
    emit = emit.masked_fill(~valid.unsqueeze(1), NEG)

    neg1 = lp.new_full((b, 1), NEG)
    neg2 = lp.new_full((b, 2), NEG)

    # --- forward ---
    alpha = lp.new_full((b, s), NEG)
    alpha[:, 0] = emit[:, 0, 0]
    if s > 1:
        alpha[:, 1] = emit[:, 0, 1]
    alpha = alpha.masked_fill(~valid, NEG)
    fwd = [alpha]
    for i in range(1, t):
        stay = alpha
        step = torch.cat([neg1, alpha[:, :-1]], 1)
        jump = torch.cat([neg2, alpha[:, :-2]], 1).masked_fill(~skip, NEG)
        alpha = torch.logsumexp(torch.stack([stay, step, jump], -1), -1) + emit[:, i]
        alpha = alpha.masked_fill(~valid, NEG)
        fwd.append(alpha)
    a = torch.stack(fwd, 1)  # (B, T, S)

    # --- backward ---
    idx = torch.arange(b, device=device)
    last = (2 * tl).clamp(min=0)  # final valid state
    has = tl > 0
    beta = lp.new_full((b, s), NEG)
    beta[idx, last] = emit[idx, t - 1, last]
    prev = (last - 1).clamp(min=0)
    beta[idx[has], prev[has]] = emit[idx[has], t - 1, prev[has]]
    # skip into s+2 is governed by the skip flag of the *destination*
    skip_fwd = torch.cat([skip[:, 2:], skip.new_zeros(b, min(2, s))], 1)[:, :s]
    bwd = [beta]
    for i in range(t - 2, -1, -1):
        stay = beta
        step = torch.cat([beta[:, 1:], neg1], 1)
        jump = torch.cat([beta[:, 2:], neg2], 1)[:, :s].masked_fill(~skip_fwd, NEG)
        beta = torch.logsumexp(torch.stack([stay, step, jump], -1), -1) + emit[:, i]
        beta = beta.masked_fill(~valid, NEG)
        bwd.append(beta)
    bt = torch.stack(bwd[::-1], 1)  # (B, T, S)

    # --- total likelihood: the last two states at the final timestep ---
    end = a[idx, t - 1, last]
    end_prev = torch.where(has, a[idx, t - 1, prev], torch.full_like(end, NEG))
    log_z = torch.logaddexp(end, end_prev)

    gamma = a + bt - emit - log_z.view(b, 1, 1)
    gamma = gamma.masked_fill(~valid.unsqueeze(1), NEG)
    gamma = gamma.clamp(max=0.0).exp()

    cell = gamma[:, :, 1::2]  # (B, T, L)
    blank_occ = gamma[:, :, 0::2].sum(-1)  # (B, T)

    # Renormalise: a degenerate sample (label longer than the timesteps that
    # can hold it) leaves the recursion at zero probability everywhere, and a
    # silent NaN downstream is far worse than a flat posterior.
    total = cell.sum(-1) + blank_occ
    bad = total < 1e-6
    scale = torch.where(bad, torch.ones_like(total), total).clamp(min=1e-6)
    cell = cell / scale.unsqueeze(-1)
    blank_occ = torch.where(bad, torch.ones_like(blank_occ), blank_occ / scale)
    cell = cell * feasible.view(b, 1, 1)
    blank_occ = torch.where(feasible.view(b, 1), blank_occ, torch.ones_like(blank_occ))
    return cell, blank_occ


@torch.no_grad()
def cell_posteriors(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    cell_of: torch.Tensor,
    num_cells: int,
    input_lengths: torch.Tensor | None = None,
    blank: int = 0,
    hard: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Occupancy regrouped from character positions onto digit cells.

    The CTC label and the lamp target are not the same sequence: a '.' is its
    own character for CTC but only a *bit* of the cell it sits on.  `cell_of`
    carries that mapping, so the posterior mass of a '.' lands on the digit it
    belongs to rather than on a cell of its own.

    ``hard=True`` swaps the posterior for the single best path
    (`ctc_viterbi_states`), the baseline the soft alignment is measured against.

    Returns ``(gamma_cells, blank_occupancy)`` with gamma_cells (B, T, C).
    """
    if hard:
        gamma = ctc_viterbi_states(log_probs, targets, target_lengths, input_lengths, blank)
        blank_occ = 1.0 - gamma.sum(-1)
    else:
        gamma, blank_occ = ctc_state_posteriors(
            log_probs, targets, target_lengths, input_lengths, blank
        )
    b, t, length = gamma.shape
    if num_cells <= 0 or length == 0:
        return gamma.new_zeros(b, t, max(num_cells, 0)), blank_occ
    index = cell_of.to(gamma.device).long().clamp(0, num_cells - 1)
    out = gamma.new_zeros(b, t, num_cells)
    out.scatter_add_(2, index.view(b, 1, length).expand(b, t, length), gamma)
    return out, blank_occ


@torch.no_grad()
def ctc_viterbi_states(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    input_lengths: torch.Tensor | None = None,
    blank: int = 0,
) -> torch.Tensor:
    """The single most probable label-constrained CTC path, as one-hot occupancy.

    The hard counterpart of `ctc_state_posteriors`: max-sum instead of
    sum-product over the same blank-interleaved lattice, then a backtrack.  It
    exists as a baseline, because it is what a frame-wise CTC regulariser such
    as DCTC (arXiv:2308.08806) aligns with -- the maximum a posteriori path --
    and the claim that the full posterior is the better target for an auxiliary
    head is only a claim until it is measured against this.

    Returns ``gamma`` of shape (B, T, L): 1 where the best path sits on label
    position i at time t, 0 elsewhere (blank frames are all-zero rows), in the
    same layout `ctc_state_posteriors` returns so the two are interchangeable.
    """
    lp = log_probs.detach().float()
    targets = targets.to(lp.device).long()
    b, t, c = lp.shape
    length = int(targets.shape[1])
    device = lp.device
    if length == 0 or t == 0:
        return lp.new_zeros(b, t, length)
    tl = target_lengths.to(device).long().clamp(0, length)
    repeated = (
        (targets[:, 1:] == targets[:, :-1])
        & (torch.arange(max(length - 1, 0), device=device).view(1, -1) < (tl - 1).view(-1, 1))
    ).sum(-1)
    available = torch.full_like(tl, t) if input_lengths is None else input_lengths.to(device).long()
    feasible = available >= tl + repeated
    if input_lengths is not None:
        il = input_lengths.to(device).long().clamp(1, t)
        if int(il.min()) < t:
            forced = lp.new_full((c,), NEG)
            forced[blank] = 0.0
            pad = torch.arange(t, device=device).view(1, t) >= il.view(b, 1)
            lp = torch.where(pad.unsqueeze(-1), forced.view(1, 1, c), lp)

    s = 2 * length + 1
    ext = targets.new_full((b, s), blank)
    ext[:, 1::2] = targets[:, :length]
    ar_s = torch.arange(s, device=device).view(1, s)
    valid = ar_s < (2 * tl.view(b, 1) + 1)
    prev2 = torch.full_like(ext, blank)
    prev2[:, 2:] = ext[:, :-2]
    skip = (ar_s % 2 == 1) & (ext != prev2) & (ar_s >= 2) & valid
    emit = torch.gather(lp, 2, ext.unsqueeze(1).expand(b, t, s)).masked_fill(
        ~valid.unsqueeze(1), NEG
    )

    neg1, neg2 = lp.new_full((b, 1), NEG), lp.new_full((b, 2), NEG)
    delta = lp.new_full((b, s), NEG)
    delta[:, 0] = emit[:, 0, 0]
    if s > 1:
        delta[:, 1] = emit[:, 0, 1]
    delta = delta.masked_fill(~valid, NEG)
    back = []  # argmax over {stay, step, jump}
    for i in range(1, t):
        cand = torch.stack(
            [
                delta,
                torch.cat([neg1, delta[:, :-1]], 1),
                torch.cat([neg2, delta[:, :-2]], 1).masked_fill(~skip, NEG),
            ],
            -1,
        )
        best, arg = cand.max(-1)
        back.append(arg)
        delta = (best + emit[:, i]).masked_fill(~valid, NEG)

    idx = torch.arange(b, device=device)
    last = 2 * tl
    prev = (last - 1).clamp(min=0)
    end_last = delta[idx, last]
    end_prev = torch.where(tl > 0, delta[idx, prev], torch.full_like(end_last, NEG))
    state = torch.where(end_prev > end_last, prev, last)
    path = [state]
    for i in range(t - 2, -1, -1):
        state = state - back[i][idx, state]
        path.append(state)
    path = torch.stack(path[::-1], 1)  # (B, T) extended-state index

    gamma = lp.new_zeros(b, t, length)
    on_label = path % 2 == 1
    pos = ((path - 1) // 2).clamp(0, max(length - 1, 0))
    gamma.scatter_(2, pos.unsqueeze(-1), on_label.unsqueeze(-1).float())
    return gamma * feasible.view(b, 1, 1)
