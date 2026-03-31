"""
PageRank Algorithm with web-Google_10k.txt dataset
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import time


def load_graph(filepath):
    """Load edge list and return adjacency info."""
    edges = []
    nodes = set()
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) >= 2:
                src, dst = int(parts[0]), int(parts[1])
                edges.append((src, dst))
                nodes.add(src)
                nodes.add(dst)

    # Map original node IDs to 0..N-1
    sorted_nodes = sorted(nodes)
    node_to_idx = {n: i for i, n in enumerate(sorted_nodes)}
    N = len(sorted_nodes)

    return edges, node_to_idx, sorted_nodes, N


def build_stochastic_matrix(edges, node_to_idx, N):
    """Build the column-stochastic matrix S (sparse), handling dangling nodes."""
    # Count out-degrees
    out_degree = np.zeros(N)
    rows, cols = [], []
    for src, dst in edges:
        i_src = node_to_idx[src]
        i_dst = node_to_idx[dst]
        rows.append(i_dst)  # S[dst, src] = 1/out_degree(src)
        cols.append(i_src)
        out_degree[i_src] += 1

    # Build H (hyperlink matrix) as sparse
    data = []
    for src, dst in edges:
        i_src = node_to_idx[src]
        data.append(1.0 / out_degree[i_src])

    H = sp.csc_matrix((data, (rows, cols)), shape=(N, N))

    # Identify dangling nodes
    dangling = np.where(out_degree == 0)[0]

    return H, dangling


def pagerank_power_iteration(H, dangling, N, p=0.15, tol=1e-10, max_iter=500):
    """Compute PageRank via power iteration on M = (1-p)*S + (p/N)*ee^T."""
    pi = np.ones(N) / N
    dangling_weight = 1.0 / N

    for iteration in range(max_iter):
        # S * pi: hyperlink contribution + dangling node contribution
        new_pi = (1 - p) * (H.dot(pi) + dangling_weight * pi[dangling].sum()) \
                 + (p / N) * np.ones(N)

        # Check convergence
        diff = np.linalg.norm(new_pi - pi, 1)
        pi = new_pi
        if diff < tol:
            print(f"  Power iteration converged in {iteration + 1} iterations (L1 diff = {diff:.2e})")
            return pi / pi.sum()

    print(f"  Power iteration did NOT converge after {max_iter} iterations (L1 diff = {diff:.2e})")
    return pi / pi.sum()


def pagerank_closed_form(H, dangling, N, p=0.15):
    """
    Compute PageRank via the closed-form:
        pi = (p/N) * [I - (1-p)*S]^(-1) * e

    For S, dangling columns are replaced with 1/N uniform columns.
    We solve: [I - (1-p)*S] * pi = (p/N) * e
    """
    # Build dense S incorporating dangling nodes
    # S = H + (1/N) * e * d^T, where d is the dangling indicator vector
    # [I - (1-p)*S] * pi = (p/N) * e
    # [I - (1-p)*H - (1-p)/N * e * d^T] * pi = (p/N) * e

    # For efficiency, use the Sherman-Morrison formula or solve the sparse system.
    # Since N=10000, we can solve the sparse linear system directly.

    # Build A = I - (1-p)*H  (sparse)
    I_sp = sp.eye(N, format='csc')
    A = I_sp - (1 - p) * H  # This is sparse

    # The dangling correction: -(1-p)/N * e * d^T
    # A_full = A - (1-p)/N * e * d^T
    # A_full * pi = (p/N) * e

    # Use Sherman-Morrison: (A - u*v^T)^{-1} = A^{-1} + A^{-1}*u*(1 - v^T*A^{-1}*u)^{-1}*v^T*A^{-1}
    # But with multiple dangling nodes, let's just solve the system iteratively
    # using the fact that the dangling correction is low-rank.

    # Alternative: solve iteratively
    # (A - (1-p)/N * e * d^T) * pi = (p/N) * e
    # A * pi = (p/N) * e + (1-p)/N * e * (d^T * pi)
    # A * pi = (1/N) * e * [p + (1-p) * (d^T * pi)]
    # Let alpha = p + (1-p) * sum(pi[dangling])
    # A * pi = (alpha / N) * e
    # And sum(pi) = 1

    # Iterate: start with alpha = 1 (since pi sums to 1 and p + (1-p)*sum_dangling ~ 1 if many dangling)
    rhs = (p / N) * np.ones(N)
    pi = spsolve(A, rhs)

    # Correct for dangling nodes iteratively
    for _ in range(50):
        alpha = p + (1 - p) * pi[dangling].sum()
        rhs = (alpha / N) * np.ones(N)
        pi_new = spsolve(A, rhs)
        pi_new = pi_new / pi_new.sum()
        if np.linalg.norm(pi_new - pi, 1) < 1e-12:
            break
        pi = pi_new

    return pi / pi.sum()


def main():
    filepath = r"\web-Google_10k.txt"

    print("=" * 70)
    print("PageRank: Closed-Form vs Power Iteration")
    print("=" * 70)

    # Load graph
    print("\nLoading graph...")
    edges, node_to_idx, sorted_nodes, N = load_graph(filepath)
    print(f"  Nodes: {N}, Edges: {len(edges)}")

    # Build stochastic matrix
    H, dangling = build_stochastic_matrix(edges, node_to_idx, N)
    print(f"  Dangling nodes: {len(dangling)}")

    # Test with different teleportation probabilities
    p_values = [0.05, 0.10, 0.15, 0.30, 0.50, 0.7, 0.9]

    for p in p_values:
        print(f"\n{'-' * 70}")
        print(f"Teleportation probability p = {p}")
        print(f"{'-' * 70}")

        # Power iteration
        t0 = time.time()
        pi_power = pagerank_power_iteration(H, dangling, N, p=p)
        t_power = time.time() - t0

        # Closed-form
        t0 = time.time()
        pi_closed = pagerank_closed_form(H, dangling, N, p=p)
        t_closed = time.time() - t0

        # Compare
        diff = np.linalg.norm(pi_power - pi_closed, 1)
        max_diff = np.max(np.abs(pi_power - pi_closed))

        print(f"  Power iteration time: {t_power:.4f}s")
        print(f"  Closed-form time:     {t_closed:.4f}s")
        print(f"  L1 difference:        {diff:.2e}")
        print(f"  Max abs difference:   {max_diff:.2e}")

        # Top 10 pages
        top10_power = np.argsort(pi_power)[::-1][:10]
        top10_closed = np.argsort(pi_closed)[::-1][:10]

        print(f"\n  Top 10 pages (Power Iteration)       Top 10 pages (Closed-Form)")
        print(f"  {'Rank':<5} {'NodeID':<10} {'Score':<14}   {'NodeID':<10} {'Score':<14}")
        for rank in range(10):
            idx_p = top10_power[rank]
            idx_c = top10_closed[rank]
            print(f"  {rank+1:<5} {sorted_nodes[idx_p]:<10} {pi_power[idx_p]:<14.8f}   "
                  f"{sorted_nodes[idx_c]:<10} {pi_closed[idx_c]:<14.8f}")

    # Show how rank distribution changes with p
    print(f"\n{'=' * 70}")
    print("Analysis: How PageRank distribution changes with p")
    print(f"{'=' * 70}")

    print("\n  p       Max PR       Min PR       Ratio(Max/Min)   Std Dev")
    print("  " + "-" * 62)
    for p in p_values:
        pi = pagerank_power_iteration(H, dangling, N, p=p, tol=1e-12)
        print(f"  {p:<8.2f}{pi.max():<13.8f}{pi.min():<13.8f}"
              f"{pi.max()/pi.min():<17.2f}{pi.std():<12.8f}")


if __name__ == "__main__":
    main()
