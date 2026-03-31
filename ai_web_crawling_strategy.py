"""
AI Crawl Prioritizer: Selecting High-Value Pages for LLM Training Data
"""

import numpy as np
import scipy.sparse as sp
from urllib.parse import urlparse
from pagerank import load_graph, build_stochastic_matrix, pagerank_power_iteration


# ---------------------------------------------------------------------------
# Core: top-k crawl prioritization by PageRank
# ---------------------------------------------------------------------------

def compute_crawl_priority(edges, node_to_idx, sorted_nodes, N,
                           p=0.15, k=10):
    """
    Compute PageRank and return the top-k highest-authority pages to crawl.

    Parameters
    ----------
    edges        : list of (src, dst) integer pairs
    node_to_idx  : dict mapping original node ID -> matrix index
    sorted_nodes : list of original node IDs in index order
    N            : number of nodes
    p            : teleportation probability (default 0.15)
    k            : how many top pages to return

    Returns
    -------
    ranked : list of (node_id, pagerank_score, rank) tuples, length k
    pi     : full PageRank vector (indexed by matrix index)
    """
    H, dangling = build_stochastic_matrix(edges, node_to_idx, N)
    pi = pagerank_power_iteration(H, dangling, N, p=p)

    top_indices = np.argsort(pi)[::-1][:k]
    ranked = []
    for rank, idx in enumerate(top_indices, start=1):
        ranked.append((sorted_nodes[idx], pi[idx], rank))

    return ranked, pi


# ---------------------------------------------------------------------------
# Heuristic: robots.txt-aware filtering (simulated)
# ---------------------------------------------------------------------------

def simulate_robots_policy(node_id, bot_name="GPTBot"):
    """
    Simulate a robots.txt lookup for demonstration purposes.

    In a real crawler this function would:
      1. Derive the domain from the URL.
      2. Fetch and cache https://<domain>/robots.txt
      3. Parse it (e.g., with urllib.robotparser) for the bot's User-Agent.
      4. Return whether the specific path is allowed.

    Here we use a deterministic rule on node IDs to illustrate the filtering
    logic: nodes whose ID is divisible by 7 "block" our bot (roughly 14 %
    of pages), simulating real-world opt-out rates observed for AI crawlers.
    """
    blocked = (node_id % 7 == 0)
    return not blocked          # True = crawling is permitted


def robots_aware_top_k(edges, node_to_idx, sorted_nodes, N,
                       p=0.15, k=10, bot_name="GPTBot"):
    """
    Return the top-k pages that (a) have high PageRank AND (b) permit
    crawling by our bot according to robots.txt.

    This implements the heuristic described in the module docstring:
        crawl_priority(page) = PageRank(page)  if robots allows bot
                             = 0               otherwise
    """
    H, dangling = build_stochastic_matrix(edges, node_to_idx, N)
    pi = pagerank_power_iteration(H, dangling, N, p=p)

    # Sort all nodes by PageRank descending, then filter by robots policy
    all_indices = np.argsort(pi)[::-1]

    filtered = []
    skipped = 0
    for idx in all_indices:
        node_id = sorted_nodes[idx]
        if simulate_robots_policy(node_id, bot_name):
            filtered.append((node_id, pi[idx], len(filtered) + 1))
            if len(filtered) == k:
                break
        else:
            skipped += 1

    return filtered, pi, skipped


# ---------------------------------------------------------------------------
# Small demonstration graph (URLs instead of integer IDs)
# ---------------------------------------------------------------------------

def demo_small_graph():
    """
    A hand-crafted 8-page web graph with readable URLs to illustrate
    how PageRank-based crawl prioritization works.
    """
    web_graph = {
        "https://en.wikipedia.org/wiki/AI":
            ["https://arxiv.org/abs/2005.14165",
             "https://openai.com/research",
             "https://blog.example.com/ai-hype"],
        "https://arxiv.org/abs/2005.14165":
            ["https://openai.com/research"],
        "https://openai.com/research":
            ["https://arxiv.org/abs/2005.14165",
             "https://en.wikipedia.org/wiki/AI"],
        "https://news.ycombinator.com/item?id=1":
            ["https://openai.com/research",
             "https://blog.example.com/ai-hype",
             "https://en.wikipedia.org/wiki/AI"],
        "https://blog.example.com/ai-hype":
            ["https://en.wikipedia.org/wiki/AI"],
        "https://gov.uk/ai-policy":
            ["https://en.wikipedia.org/wiki/AI",
             "https://arxiv.org/abs/2005.14165"],
        "https://spam-farm.biz/cheap-links":
            ["https://spam-farm.biz/buy-now"],
        "https://spam-farm.biz/buy-now":
            ["https://spam-farm.biz/cheap-links"],
    }

    # Assign integer IDs and build edge list
    all_urls = sorted({u for urls in ([k] + v for k, v in web_graph.items()) for u in urls})
    url_to_id = {url: i for i, url in enumerate(all_urls)}
    id_to_url = {i: url for url, i in url_to_id.items()}

    edges = []
    for src_url, dst_urls in web_graph.items():
        for dst_url in dst_urls:
            edges.append((url_to_id[src_url], url_to_id[dst_url]))

    sorted_nodes = [id_to_url[i] for i in range(len(all_urls))]
    node_to_idx = {i: i for i in range(len(all_urls))}
    N = len(all_urls)

    print("=" * 72)
    print("DEMO: Small Web Graph — PageRank Crawl Prioritization")
    print("=" * 72)

    print(f"\nGraph: {N} pages, {len(edges)} links")
    print("\nAdjacency list:")
    for src, dsts in web_graph.items():
        short_src = src.split("//")[1][:40]
        for d in dsts:
            short_dst = d.split("//")[1][:40]
            print(f"  {short_src:<42} -> {short_dst}")

    # Compute PageRank
    H, dangling = build_stochastic_matrix(edges, node_to_idx, N)
    pi = pagerank_power_iteration(H, dangling, N, p=0.15)

    print(f"\n{'Rank':<5} {'PageRank':<12} {'URL'}")
    print("-" * 72)
    for rank, idx in enumerate(np.argsort(pi)[::-1], start=1):
        marker = ""
        if "spam" in sorted_nodes[idx]:
            marker = "  <-- low authority (spam island)"
        print(f"{rank:<5} {pi[idx]:<12.6f} {sorted_nodes[idx]}{marker}")


# ---------------------------------------------------------------------------
# Full-dataset demonstration on web-Google_10k
# ---------------------------------------------------------------------------

def demo_full_dataset():
    filepath = r"\web-Google_10k.txt"

    print("\n" + "=" * 72)
    print("FULL DATASET: web-Google_10k — Top-k Crawl Targets")
    print("=" * 72)

    edges, node_to_idx, sorted_nodes, N = load_graph(filepath)
    print(f"\nGraph: {N} nodes, {len(edges)} edges")

    k = 20
    p = 0.15

    # --- Strategy 1: Pure PageRank ranking ---
    print(f"\n--- Strategy 1: Top {k} by PageRank (p={p}) ---")
    ranked, pi = compute_crawl_priority(edges, node_to_idx, sorted_nodes, N,
                                        p=p, k=k)
    total_pr = sum(score for _, score, _ in ranked)
    print(f"\n{'Rank':<6} {'Node ID':<12} {'PageRank':<14} {'% of Total PR'}")
    print("-" * 50)
    cumulative = 0.0
    for node_id, score, rank in ranked:
        cumulative += score
        print(f"{rank:<6} {node_id:<12} {score:<14.8f} {cumulative/pi.sum()*100:.2f}%")

    print(f"\nThese {k} pages capture {total_pr/pi.sum()*100:.2f}% of total PageRank mass.")
    print("Crawling them first maximizes expected content quality per request.")

    # --- Strategy 2: robots.txt-aware ranking ---
    print(f"\n--- Strategy 2: Top {k} by PageRank, robots.txt-filtered ---")
    filtered, pi2, skipped = robots_aware_top_k(
        edges, node_to_idx, sorted_nodes, N, p=p, k=k
    )

    print(f"  (Skipped {skipped} higher-ranked pages that block our bot)\n")
    print(f"{'Rank':<6} {'Node ID':<12} {'PageRank':<14} {'Crawl Rank'}")
    print("-" * 50)
    for node_id, score, crawl_rank in filtered:
        print(f"{crawl_rank:<6} {node_id:<12} {score:<14.8f}")

if __name__ == "__main__":
    demo_small_graph()
    demo_full_dataset()
