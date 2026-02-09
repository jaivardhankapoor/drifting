"""Drifting field V computation (Algorithm 2 from paper) and multi-scale drifting loss.

Key equations:
  V(x) = E_{p,q}[ k~(x,y+) * k~(x,y-) * (y+ - y-) ]     (Eq 11)
  k(x,y) = exp(-||x-y|| / tau)                               (Eq 12)
  loss = E[||phi(x) - stopgrad(phi(x) + V(phi(x)))||^2]      (Eq 13)
"""

import torch
import torch.nn.functional as F


def compute_V(x, y_pos, y_neg, tau):
    """Compute drifting field V for one temperature, one feature scale.

    Algorithm 2 from the paper, verbatim.

    Args:
        x:     (N, D) generated features (negative samples = x itself)
        y_pos: (N_pos, D) positive features (from data)
        y_neg: (N_neg, D) negative features (typically = x)
        tau:   float temperature

    Returns:
        V: (N, D) drift vectors
    """
    N = x.shape[0]
    N_pos = y_pos.shape[0]

    # pairwise L2 distances
    dist_pos = torch.cdist(x, y_pos)  # (N, N_pos)
    dist_neg = torch.cdist(x, y_neg)  # (N, N_neg)

    # self-masking: a sample shouldn't repel itself
    # when y_neg = x, mask the diagonal
    if N == y_neg.shape[0]:
        dist_neg = dist_neg + torch.eye(N, device=x.device) * 1e6

    # logits
    logit_pos = -dist_pos / tau  # (N, N_pos)
    logit_neg = -dist_neg / tau  # (N, N_neg)

    # concatenate and double-softmax (row + col), then geometric mean
    logit = torch.cat([logit_pos, logit_neg], dim=1)  # (N, N_pos + N_neg)

    A_row = logit.softmax(dim=1)  # normalize over y
    A_col = logit.softmax(dim=0)  # normalize over x
    A = (A_row * A_col).sqrt()  # geometric mean

    # split back
    A_pos = A[:, :N_pos]  # (N, N_pos)
    A_neg = A[:, N_pos:]  # (N, N_neg)

    # compute weighted drifts (Eq 11 form)
    # W_pos[i,j] = A_pos[i,j] * sum_k(A_neg[i,k])
    # W_neg[i,j] = A_neg[i,j] * sum_k(A_pos[i,k])
    W_pos = A_pos * A_neg.sum(dim=1, keepdim=True)  # (N, N_pos)
    W_neg = A_neg * A_pos.sum(dim=1, keepdim=True)  # (N, N_neg)

    drift_pos = W_pos @ y_pos  # (N, D)
    drift_neg = W_neg @ y_neg  # (N, D)

    V = drift_pos - drift_neg  # (N, D)
    return V


def compute_V_multi_tau(x, y_pos, y_neg, taus, feat_dim):
    """Compute V summed over multiple temperatures, with feature and drift normalization.

    Paper Appendix A.6: normalize features so avg pairwise dist = sqrt(C),
    normalize drift so E[||V||^2/C] = 1, then sum across taus.
    """
    # feature normalization: scale so average pairwise distance = sqrt(C)
    # compute from x vs concatenation of y_pos and y_neg
    all_y = torch.cat([y_pos, y_neg], dim=0)
    avg_dist = torch.cdist(x, all_y).mean()
    S = avg_dist / (feat_dim**0.5)
    S = S.detach().clamp(min=1e-8)  # stopgrad on normalization scale

    x_n = x / S
    y_pos_n = y_pos / S
    y_neg_n = y_neg / S

    V_sum = torch.zeros_like(x_n)
    for tau in taus:
        tau_scaled = tau * (feat_dim**0.5)  # scale tau by sqrt(C) per paper
        V_tau = compute_V(x_n, y_pos_n, y_neg_n, tau_scaled)

        # drift normalization: make E[||V||^2/C] = 1
        lam = (V_tau.pow(2).mean() / feat_dim).sqrt().detach().clamp(min=1e-8)
        V_tau = V_tau / lam

        V_sum = V_sum + V_tau

    return V_sum


def drifting_loss(x_feats, pos_feats, neg_feats, taus):
    """Compute total drifting loss across all feature scales.

    Args:
        x_feats:   list of (B, n_i, C_i) generated features per scale
        pos_feats: list of (B_pos, n_i, C_i) positive features per scale
        neg_feats: list of (B_neg, n_i, C_i) negative features per scale
        taus:      list of temperature values

    Returns:
        scalar loss
    """
    total_loss = 0.0
    n_terms = 0

    for x_f, p_f, n_f in zip(x_feats, pos_feats, neg_feats):
        B, n_vecs, C = x_f.shape

        # compute loss for each feature vector position independently
        # but share normalization across positions within same scale (paper A.6)
        for j in range(n_vecs):
            xj = x_f[:, j, :]  # (B, C)
            pj = p_f[:, j, :]  # (B_pos, C)
            nj = n_f[:, j, :]  # (B_neg, C)

            V = compute_V_multi_tau(xj, pj, nj, taus, C)

            # drifting loss: ||phi(x) - stopgrad(phi(x) + V)||^2  (Eq 13/26)
            target = (xj + V).detach()
            total_loss = total_loss + F.mse_loss(xj, target)
            n_terms += 1

    return total_loss / max(n_terms, 1)


if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    D = 64
    N = 32
    taus = [0.02, 0.05, 0.2]
    # Use properly scaled tau for raw compute_V tests.
    # In practice, compute_V is always called via compute_V_multi_tau which
    # normalizes features first and scales tau by sqrt(C). For direct tests
    # with random data (avg pairwise dist ~sqrt(2*D)), we need tau ~ sqrt(D).
    tau_test = D**0.5

    # test 1: V should be ~0 when p = q (same distribution)
    # Note: not exactly 0 due to diagonal self-mask and finite-sample column normalization
    print("--- test: V~0 when p=q ---")
    data = torch.randn(N, D, device=device)
    V = compute_V(data, data, data, tau=tau_test)
    print(
        f"  ||V|| when p=q: {V.norm():.6f}  (small relative to ||data||={data.norm():.1f})"
    )

    # test 2: approximate anti-symmetry V(p,q) ~ -V(q,p)
    # Exact anti-symmetry holds in expectation (infinite samples), not per-sample
    print("\n--- test: approximate anti-symmetry ---")
    p = torch.randn(N, D, device=device)
    q = torch.randn(N + 1, D, device=device)  # different size to avoid diagonal mask
    V_pq = compute_V(p, p, q, tau=tau_test)  # x=p, pos=p, neg=q
    V_qp = compute_V(p, q, p, tau=tau_test)  # x=p, pos=q, neg=p
    diff = (V_pq + V_qp).norm() / (V_pq.norm() + 1e-8)
    print(
        f"  ||V(p,q) + V(q,p)|| / ||V(p,q)||: {diff:.6f}  (< 1 shows partial cancellation)"
    )

    # test 3: V has non-zero magnitude when distributions differ
    print("\n--- test: V != 0 when p != q ---")
    x = torch.randn(N, D, device=device)
    y_pos = torch.randn(N + 1, D, device=device) + 5.0  # shifted, different size
    V = compute_V(x, y_pos, x, tau=tau_test)
    print(f"  ||V|| when p != q: {V.norm():.4f}  (should be >> 0)")

    # test 4: multi-tau V (this handles normalization internally)
    print("\n--- test: multi-tau compute_V ---")
    y_pos_mt = torch.randn(N, D, device=device) + 5.0
    V_mt = compute_V_multi_tau(x, y_pos_mt, x, taus, D)
    print(f"  multi-tau V shape: {V_mt.shape}, ||V||: {V_mt.norm():.4f}")

    # test 5: full loss with fake multi-scale features
    print("\n--- test: drifting_loss ---")
    x_feats = [torch.randn(8, 3, 64, device=device)]
    pos_feats = [torch.randn(8, 3, 64, device=device)]
    neg_feats = [torch.randn(8, 3, 64, device=device)]
    loss = drifting_loss(x_feats, pos_feats, neg_feats, taus)
    print(f"  loss: {loss.item():.4f}")
