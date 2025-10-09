# analyze_pdm_results.py
import os
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, DefaultDict, Tuple
from collections import defaultdict

import matplotlib.pyplot as plt

# ======== CONFIG ========
PKL_PATH = "path/to/your_timestamp.pkl"   # ← 修改为你的 pkl 路径
THRESHOLD = 0.9                           # pass 判定阈值（对所有指标共用）
OUT_DIR = None                            # = None 时与 PKL 同目录；否则写到此目录
TITLE_PREFIX = "PDMS"                     # 图标题前缀（可自定义）
# ========================

def load_token_results(pkl_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    读取 pkl: List[{token: [pdm_result_dict, ...]}]，合并成 {token: list_of_results}
    并仅保留含 'score' 的条目。
    """
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    token_to_results: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not isinstance(raw, list):
        raise ValueError("PKL root should be a list of {token: [dict,...]}")

    for item in raw:
        if not isinstance(item, dict) or len(item) != 1:
            continue
        (token, results) = next(iter(item.items()))
        if not isinstance(token, str) or not isinstance(results, list):
            continue
        token_to_results[token].extend(results)

    # 只保留含 score 的
    for t in list(token_to_results.keys()):
        token_to_results[t] = [d for d in token_to_results[t] if isinstance(d, dict) and "score" in d]
        if not token_to_results[t]:
            token_to_results.pop(t, None)

    if not token_to_results:
        raise ValueError("No valid {token: [ ...{'score': ...}... ]} found in PKL.")
    return dict(token_to_results)

def assert_equal_length(token2res: Dict[str, List[Dict[str, Any]]]) -> int:
    """
    断言所有 token 的样本数一致，并返回 K。
    """
    lengths = {len(v) for v in token2res.values()}
    if len(lengths) != 1:
        raise AssertionError(f"Not all tokens have the same number of samples: {sorted(lengths)}")
    K = lengths.pop()
    if K <= 0:
        raise AssertionError("Sample count K must be > 0.")
    return K

def collect_numeric_metric_keys(token2res: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    """
    收集所有**数值型**指标的 key（包含 'score'）。
    """
    keys = set()
    for arr in token2res.values():
        for d in arr:
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    keys.add(k)
    # 统一列顺序：score 放第一位，其他按字母序
    keys = list(keys)
    if "score" in keys:
        keys.remove("score")
        keys = ["score"] + sorted(keys)
    else:
        keys = sorted(keys)
    return keys

def best_of_n_means(token2res: Dict[str, List[Dict[str, Any]]], K: int, metric_keys: List[str]) -> Tuple[List[int], List[Dict[str, float]]]:
    """
    Best-of-n：对每个 token，取前 n 个样本里 'score' 最大的那条，把该条的所有指标值拿来；再对 token 求均值。
    返回：
      n_list: [1..K]
      means_per_n: 长度为 K 的列表；每个元素是 {metric_key: mean_value}
    """
    n_list = list(range(1, K + 1))
    means_per_n: List[Dict[str, float]] = []

    for n in n_list:
        sums = {k: 0.0 for k in metric_keys}
        counts = {k: 0 for k in metric_keys}

        for token, arr in token2res.items():
            # 选出前 n 个中 score 最大的样本
            idx_best = max(range(n), key=lambda i: arr[i]["score"])
            best_sample = arr[idx_best]

            for k in metric_keys:
                v = best_sample.get(k, None)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    sums[k] += float(v)
                    counts[k] += 1

        means = {k: (sums[k] / counts[k]) if counts[k] > 0 else float("nan") for k in metric_keys}
        means_per_n.append(means)

    return n_list, means_per_n

def pass_at_k_unbiased(k: int, n: int, c: int) -> float:
    """
    无偏估计（HumanEval/Codex）：
      pass@k = 1 - comb(n-c, k) / comb(n, k)
             = 1 - ∏_{i=n-c+1}^{n} (1 - k/i)
    要求 n>=k；当 n-c<k 时返回 1。
    """
    if k > n:
        raise ValueError("k must be <= n")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= (1.0 - (k / i))
    return 1.0 - prod

def pass_at_k_means(token2res: Dict[str, List[Dict[str, Any]]], K: int, threshold: float, metric_keys: List[str]) -> Tuple[List[int], List[Dict[str, float]]]:
    """
    对每个指标分别：对每个 token 统计 c（≥阈值的样本个数），n=K；
    对每个 k=1..K 用无偏估计算 pass@k，最后对 token 取均值。
    返回：
      k_list: [1..K]
      means_per_k: 长度为 K 的列表；每个元素是 {metric_key: mean_pass_at_k}
    """
    # 先为每个 token、每个 metric_key 统计 c
    per_token_c: Dict[str, Dict[str, int]] = {}
    for token, arr in token2res.items():
        c_map = {}
        for k in metric_keys:
            c = 0
            for d in arr:
                v = d.get(k, None)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if v >= threshold:
                        c += 1
                else:
                    # 若该样本该指标缺失/非数值，视为未通过（计 0）
                    c += 0
            c_map[k] = c
        per_token_c[token] = c_map

    k_list = list(range(1, K + 1))
    means_per_k: List[Dict[str, float]] = []

    for k in k_list:
        sums = {m: 0.0 for m in metric_keys}
        counts = {m: 0 for m in metric_keys}

        for token, c_map in per_token_c.items():
            for m in metric_keys:
                c = c_map[m]
                v = pass_at_k_unbiased(k, K, c)
                sums[m] += v
                counts[m] += 1

        means = {m: (sums[m] / counts[m]) if counts[m] > 0 else float("nan") for m in metric_keys}
        means_per_k.append(means)

    return k_list, means_per_k

def save_metrics_table_txt(path: Path, xs: List[int], dict_list: List[Dict[str, float]], metric_keys: List[str], xname: str):
    """
    保存长表：第一列 x（n 或 k），后面按 metric_keys 输出均值。
    """
    with open(path, "w", encoding="utf-8") as f:
        header = [xname] + metric_keys
        f.write("\t".join(header) + "\n")
        for x, row in zip(xs, dict_list):
            vals = [f"{x}"] + [f"{row.get(m, float('nan')):.6f}" for m in metric_keys]
            f.write("\t".join(vals) + "\n")

def plot_curve(xs: List[int], ys: List[float], save_path: Path, title: str, caption: str, xlabel: str, ylabel: str):
    plt.figure(figsize=(7.2, 4.8))
    plt.plot(xs, ys, marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.figtext(0.5, -0.05, caption, ha="center", fontsize=9)  # 英文 caption
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()

def main():
    token2res = load_token_results(PKL_PATH)
    K = assert_equal_length(token2res)
    metric_keys = collect_numeric_metric_keys(token2res)
    if "score" not in metric_keys:
        raise AssertionError("Metric 'score' not found among numeric keys.")

    out_dir = Path(OUT_DIR) if OUT_DIR else Path(PKL_PATH).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")

    # ===== Best-of-n: 所有指标的均值表 + 只画 score 曲线 =====
    n_list, bon_means_list = best_of_n_means(token2res, K, metric_keys)

    bon_txt = out_dir / f"{stamp}.best_of_n_all_metrics.txt"
    save_metrics_table_txt(
        bon_txt,
        xs=n_list,
        dict_list=bon_means_list,
        metric_keys=metric_keys,
        xname="n",
    )

    # 画 score
    bon_score_series = [row["score"] for row in bon_means_list]
    bon_png = out_dir / f"{stamp}.best_of_n.png"
    plot_curve(
        n_list,
        bon_score_series,
        bon_png,
        title=f"{TITLE_PREFIX}: Best-of-n (using first n samples)",
        caption="Caption: For each token, take the sample with the highest PDMS score among its first n samples; metrics are averaged across tokens.",
        xlabel="n",
        ylabel="Mean best-of-n score",
    )

    # ===== Pass@k: 所有指标的 pass@k 均值表 + 只画 score 曲线 =====
    k_list, pak_means_list = pass_at_k_means(token2res, K, THRESHOLD, metric_keys)

    pak_txt = out_dir / f"{stamp}.pass_at_k_all_metrics.txt"
    save_metrics_table_txt(
        pak_txt,
        xs=k_list,
        dict_list=pak_means_list,
        metric_keys=metric_keys,
        xname=f"k(thr={THRESHOLD})",
    )

    # 画 score
    pak_score_series = [row["score"] for row in pak_means_list]
    pak_png = out_dir / f"{stamp}.pass_at_k.png"
    plot_curve(
        k_list,
        pak_score_series,
        pak_png,
        title=f"{TITLE_PREFIX}: Pass@k (unbiased estimator)",
        caption=f"Caption: Unbiased pass@k computed per metric with threshold {THRESHOLD}, averaged over tokens.",
        xlabel="k",
        ylabel="Mean pass@k (score)",
    )

    print(f"[OK] Saved:\n - {bon_txt}\n - {bon_png}\n - {pak_txt}\n - {pak_png}")

if __name__ == "__main__":
    main()
