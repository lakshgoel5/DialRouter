#!/usr/bin/env python3
"""Audit whether a DialRouter MCTS dataset contains learnable routing signal.

Implements the 6-level trainability diagnostic playbook:
  Level 1: Target & dominance sanity check (expected Q, headroom, ties/margins, Nsa)
  Level 2: Noise floor vs. signal size (repeat-run determinism, pure_2 MCTS, Best-of-K)
  Level 3: Neighbor consistency (model-free local smoothness across distinct cases)
  Level 4: 5-fold GroupKFold feature-ablation probes (step vs. stats vs. text vs. retrieval)
  Level 5: Target & loss denoising (Bellman Q*, immediate delta, SoftQ, Direct Expected-Q)
  Level 6: Qualitative "Human Oracle" high-margin examples (blind or with counterfactuals)

Examples:
    # Full audit on a single dataset (default: qwen3 / jddc)
    python scripts/audit_trainability.py --pool qwen3 --task jddc

    # Audit a custom MCTS run (e.g. a new judge/user simulator)
    python scripts/audit_trainability.py \
        --pool qwen3 --task sharegpt \
        --train-json data/qwen3/sharegpt_train.json \
        --emb-pkl data/qwen3/emb/sharegpt_train_emb.pkl \
        --mcts-train-dir results/qwen3-sharegpt-qwen38 \
        --levels 1,3,4,5,6

    # Run all 6 datasets and save JSON summary
    python scripts/audit_trainability.py --all --levels 1,2,3,4,5 --json-out audit_summary.json

    # Blind qualitative test (hide counterfactual outcomes so you can guess first)
    python scripts/audit_trainability.py --pool qwen3 --task sharegpt --levels 6 --n-qual 10 --blind
"""

import argparse
import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DIAL_ROUTER_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(DIAL_ROUTER_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

SINGLE_NAMES = {
    "qwen3": ["qwen3_4b", "qwen3_8b", "qwen3_14b"],
    "llama3": ["llama3_1b", "llama3_3b", "llama3_8b"],
    "mix2": ["llama3_1b", "qwen3_4b"],
}


def load_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt_dist(preds: np.ndarray, n_classes: int = 3) -> str:
    pcts = [(preds == a).mean() * 100 for a in range(n_classes)]
    return "[" + "/".join(f"{p:4.1f}%" for p in pcts) + "]"


def compute_bellman_max(realizations: dict, num_models: int = 3, gamma: float = 0.999):
    """Exact Bellman-max Q*(s, a) and immediate 1-step delta C(s,a)-C(s) over cached realizations."""
    children = defaultdict(list)
    for k in realizations:
        if k == "":
            continue
        parts = k.split("__")
        parent = "__".join(parts[:-1])
        children[parent].append((int(parts[-1]), k))

    nodes_by_depth = sorted(
        realizations.keys(),
        key=lambda k: 0 if k == "" else len(k.split("__")),
        reverse=True,
    )
    V_rem = {}
    for k in nodes_by_depth:
        _, C_k, done_k = realizations[k]
        C_k = 0.0 if C_k is None else float(C_k)
        if done_k or not children[k]:
            V_rem[k] = 0.0
        else:
            vals = []
            for _, ck in children[k]:
                _, C_c, _ = realizations[ck]
                if C_c is not None:
                    vals.append((float(C_c) - C_k) + gamma * V_rem.get(ck, 0.0))
            V_rem[k] = max(vals) if vals else 0.0

    Q_star, imm_delta = {}, {}
    for k in realizations:
        _, C_k, _ = realizations[k]
        C_k = 0.0 if C_k is None else float(C_k)
        qs = [np.nan] * num_models
        im = [np.nan] * num_models
        for a, ck in children[k]:
            _, C_c, _ = realizations[ck]
            if C_c is None:
                continue
            d = float(C_c) - C_k
            im[a] = d
            qs[a] = d + gamma * V_rem.get(ck, 0.0)
        Q_star[k] = qs
        imm_delta[k] = im
    return Q_star, imm_delta


def extract_surface_features(data: list) -> np.ndarray:
    """Cheap interpretable dialogue statistics (lengths, turn count, punctuation/code)."""
    feats = []
    for row in data:
        st = row["state"]
        last_u = st[-1]["content"] if st else ""
        total_chars = sum(len(t["content"]) for t in st)
        user_chars = sum(len(t["content"]) for t in st if t["role"] == "user")
        asst_chars = total_chars - user_chars
        n_qmarks = last_u.count("?") + last_u.count("？")
        has_code = float("```" in last_u or "def " in last_u or "class " in last_u or "()" in last_u)
        feats.append([
            np.log1p(len(last_u)),
            np.log1p(total_chars),
            np.log1p(user_chars),
            np.log1p(asst_chars),
            len(st),
            n_qmarks,
            has_code,
        ])
    X = np.asarray(feats, dtype=np.float32)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (X - X.mean(axis=0, keepdims=True)) / std


def get_embeddings(data: list, emb_pkl: str, task: str) -> tuple[np.ndarray, str]:
    if emb_pkl and os.path.exists(emb_pkl):
        with open(emb_pkl, "rb") as f:
            emb = pickle.load(f).astype(np.float32)
        if len(emb) == len(data):
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = emb / np.clip(norms, 1e-8, None)
            return emb, f"BGE-M3 ({emb.shape[1]}d)"
    texts = [" ".join(f"{t['role']}: {t['content']}" for t in r["state"]) for r in data]
    vec = TfidfVectorizer(
        max_features=1024,
        ngram_range=(1, 2),
        sublinear_tf=True,
        analyzer="char_wb" if task != "sharegpt" else "word",
    )
    emb = vec.fit_transform(texts).toarray().astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.clip(norms, 1e-8, None)
    return emb, f"TF-IDF ({emb.shape[1]}d fallback)"


def load_mcts_tree_arrays(data: list, mcts_train_dir: str, num_models: int = 3):
    """Align raw mcts/{case}.pkl stats (Ns, Nsa, Bellman Q*, immediate delta) with train rows."""
    mcts_subdir = os.path.join(mcts_train_dir, "mcts")
    if not mcts_train_dir or not os.path.isdir(mcts_subdir):
        return None
    n = len(data)
    Ns_arr = np.full(n, -1, dtype=int)
    Nsa_arr = np.full((n, num_models), -1, dtype=int)
    Q_star_arr = np.full((n, num_models), np.nan, dtype=np.float32)
    imm_arr = np.full((n, num_models), np.nan, dtype=np.float32)

    by_case = defaultdict(list)
    for idx, row in enumerate(data):
        by_case[row["case"]].append((idx, row))

    loaded = 0
    for cid, items in by_case.items():
        mp = os.path.join(mcts_subdir, f"{cid}.pkl")
        if not os.path.exists(mp):
            continue
        with open(mp, "rb") as f:
            mcts = pickle.load(f)
        loaded += 1
        Q_star, imm_delta = compute_bellman_max(mcts["realizations"], num_models=num_models)
        items.sort(key=lambda x: x[1]["step"])
        actions = [it[1]["action"] for it in items]
        for t, (idx, _) in enumerate(items):
            key = "" if t == 0 else "__".join(str(x) for x in actions[:t])
            if key in mcts["Ns"]:
                Ns_arr[idx] = mcts["Ns"][key]
                for a in range(num_models):
                    Nsa_arr[idx, a] = mcts["Nsa"][key][a]
            if key in Q_star:
                Q_star_arr[idx] = Q_star[key]
                imm_arr[idx] = imm_delta[key]

    if loaded == 0:
        return None
    return {
        "loaded_cases": loaded,
        "Ns": Ns_arr,
        "Nsa": Nsa_arr,
        "Q_star": Q_star_arr,
        "imm": imm_arr,
    }


# ---------------------------------------------------------------------------
# LEVEL 1: Target & Dominance Sanity Check
# ---------------------------------------------------------------------------
def run_level1(data: list, Q: np.ndarray, steps: np.ndarray, tree_info: dict | None) -> dict:
    print("\n[LEVEL 1] Target & Dominance Sanity Check (No ML)")
    print("-" * 92)
    n, k_models = Q.shape
    hi = k_models - 1
    means = Q.mean(axis=0)
    best_single = float(means.max())
    best_a = int(means.argmax())
    oracle = float(Q.max(axis=1).mean())
    headroom = oracle - best_single

    q_sorted = np.sort(Q, axis=1)
    margin = q_sorted[:, -1] - q_sorted[:, -2]
    argmax_a = Q.argmax(axis=1)

    mean_str = "[" + ", ".join(f"{m:.4f}" for m in means) + "]"
    idx_str = ",".join(str(a) for a in range(k_models))
    print(f"  Rows: {n} | Mean Q [{idx_str}]: {mean_str} | BestSingle=a{best_a} ({best_single:.4f})")
    print(f"  Oracle Q: {oracle:.4f} | Headroom (Oracle - BestSingle): +{headroom:.4f} | argmax dist: {fmt_dist(argmax_a, k_models)}")
    print(
        f"  Margins (top1 - top2): exact_tie(<1e-6)={(margin < 1e-6).mean()*100:.1f}%, "
        f"<0.05={(margin < 0.05).mean()*100:.1f}%, <0.25={(margin < 0.25).mean()*100:.1f}%, "
        f">=0.50={(margin >= 0.5).mean()*100:.1f}%"
    )

    if tree_info is not None:
        Nsa = tree_info["Nsa"]
        valid = (Nsa >= 0).all(axis=1)
        if valid.any():
            min_nsa = Nsa[valid].min(axis=1)
            print(
                f"  MCTS visits (n={valid.sum()}): Ns mean={tree_info['Ns'][valid].mean():.1f} | "
                f"Nsa==0: {(Nsa[valid]==0).mean()*100:.2f}%, min(Nsa)==1: {(min_nsa==1).mean()*100:.1f}%, "
                f"min(Nsa)>=3: {(min_nsa>=3).mean()*100:.1f}%"
            )

    print("  By turn step:")
    for t in range(min(6, int(steps.max()) + 1)):
        m = steps == t
        if m.sum() < 15:
            continue
        mt = Q[m].mean(axis=0)
        tie_pct = (margin[m] < 1e-6).mean() * 100
        diff_str = f"Q{hi}-Q0={mt[hi]-mt[0]:+.4f}" + (f", Q{hi}-Q1={mt[hi]-mt[1]:+.4f}" if k_models >= 3 else "")
        print(
            f"    t={t} (n={m.sum():4d}): best=a{int(mt.argmax())} | {diff_str} | "
            f"exact_tie={tie_pct:4.1f}% | argmax={fmt_dist(argmax_a[m], k_models)}"
        )

    return {
        "n_rows": n,
        "mean_Q": means.tolist(),
        "best_single": best_single,
        "oracle": oracle,
        "headroom": headroom,
        "exact_tie_pct": float((margin < 1e-6).mean() * 100),
        "high_margin_pct": float((margin >= 0.5).mean() * 100),
    }


# ---------------------------------------------------------------------------
# LEVEL 2: Noise Floor vs. Signal Size
# ---------------------------------------------------------------------------
def run_level2(pool: str, task: str, mcts_test_dir: str, single_dirs: list[str], train_eval_dir: str) -> dict:
    print("\n[LEVEL 2] Noise Floor vs. Signal Size (Simulator / Judge Reliability)")
    print("-" * 92)
    out = {}
    test_jsonl = os.path.join(DIAL_ROUTER_ROOT, "data", f"{task}_test.jsonl")
    if not os.path.exists(test_jsonl):
        print(f"  Skipped: {test_jsonl} not found.")
        return out
    testset = load_jsonl(test_jsonl)
    n_cases = len(testset)

    # 2A: MCTS-test vs Single-model test comparison & Turn-0 determinism
    has_singles = all(os.path.isdir(os.path.join(d, "test")) for d in single_dirs)
    has_mcts_test = bool(mcts_test_dir and os.path.isdir(os.path.join(mcts_test_dir, "mcts")))

    if has_singles and has_mcts_test:
        sr_s = np.zeros((3, n_cases))
        sr_m = np.zeros(n_cases)
        mcts_types = []
        id_sys0 = id_usr1_given_sys = id_rew0_given_sys = 0
        rew_diffs = []
        pure2_m, pure2_s = [], []

        for cid in range(n_cases):
            clen = len(testset[cid]["checklist"])
            mc = load_json(os.path.join(mcts_test_dir, "test", f"{cid}.json"))
            sr_m[cid] = mc[-2]["reward"] / clen
            acts = [t.get("model_id", -1) for t in mc[:-1]]
            aset = set(acts)
            ttype = "pure_2" if aset == {2} else ("pure_0" if aset == {0} else ("pure_1" if aset == {1} else "mixed"))
            mcts_types.append(ttype)

            s2_conv = None
            for m in range(3):
                sc = load_json(os.path.join(single_dirs[m], "test", f"{cid}.json"))
                sr_s[m, cid] = sc[-2]["reward"] / clen
                if m == 2:
                    s2_conv = sc

            if ttype == "pure_2":
                pure2_m.append(sr_m[cid])
                pure2_s.append(sr_s[2, cid])

            with open(os.path.join(mcts_test_dir, "mcts", f"{cid}.pkl"), "rb") as f:
                reals = pickle.load(f)["realizations"]
            if "2" in reals and reals["2"][1] is not None:
                st_m, c_m, _ = reals["2"]
                if st_m.history[1][2] == s2_conv[0]["system"]:
                    id_sys0 += 1
                    if st_m.history[2][2] == s2_conv[1]["user"]:
                        id_usr1_given_sys += 1
                    if abs(c_m - s2_conv[0]["reward"]) < 1e-6:
                        id_rew0_given_sys += 1
                    rew_diffs.append(c_m - s2_conv[0]["reward"])

        best3 = sr_s.max(axis=0).mean() * 100
        s_means = [sr_s[m].mean() * 100 for m in range(3)]
        m_mean = sr_m.mean() * 100
        rd = np.asarray(rew_diffs) if rew_diffs else np.array([0.0])

        print(f"  Test SR (N={n_cases}): Single=[{s_means[0]:.2f}%, {s_means[1]:.2f}%, {s_means[2]:.2f}%] | Best-of-3 Singles={best3:.2f}% (+{best3-s_means[2]:.2f}) | MCTS-Test={m_mean:.2f}% (+{m_mean-s_means[2]:.2f})")
        print(
            f"  Turn-0 Determinism (Model 2, identical sys0={id_sys0}/{n_cases}): "
            f"P(exact usr1|id_sys0)={id_usr1_given_sys/max(id_sys0,1)*100:.1f}% | "
            f"P(exact rew0|id_sys0)={id_rew0_given_sys/max(id_sys0,1)*100:.1f}% | "
            f"std(Δrew0)={rd.std():.3f}"
        )
        if pure2_m:
            pm, ps = np.mean(pure2_m) * 100, np.mean(pure2_s) * 100
            print(f"  Pure-2 MCTS (identical policy to Single-Large, n={len(pure2_m)}): MCTS={pm:.2f}% vs Single-Large={ps:.2f}% (diff={pm-ps:+.2f} pts)")
            out["pure2_mcts_gain_pts"] = float(pm - ps)
        out.update({
            "single_sr": s_means,
            "best_of_3_singles_sr": float(best3),
            "mcts_test_sr": float(m_mean),
            "p_exact_usr1_given_sys0": float(id_usr1_given_sys / max(id_sys0, 1) * 100),
            "turn0_rew_std": float(rd.std()),
        })
    else:
        print("  MCTS-test / single-model test dirs not found — skipping test-split comparison.")

    # 2B: Repeated-epoch test-retest variance & Same-Policy Best-of-K
    eval_test_dir = os.path.join(train_eval_dir, "test") if train_eval_dir else ""
    if eval_test_dir and os.path.isdir(eval_test_dir):
        sr_mat = np.full((15, n_cases), np.nan)
        act_mat = [[None] * n_cases for _ in range(15)]
        for ep in range(1, 16):
            for cid in range(n_cases):
                p = os.path.join(eval_test_dir, f"{ep}-{cid}.json")
                if not os.path.exists(p):
                    continue
                conv = load_json(p)
                sr_mat[ep - 1, cid] = conv[-2]["reward"] / len(testset[cid]["checklist"])
                act_mat[ep - 1][cid] = tuple(t.get("model_id", -1) for t in conv[:-1])
        valid_eps = [e for e in range(15) if np.all(np.isfinite(sr_mat[e]))]
        if len(valid_eps) >= 3:
            sub = sr_mat[valid_eps]
            same_diffs = []
            for cid in range(n_cases):
                by_act = defaultdict(list)
                for e in valid_eps:
                    by_act[act_mat[e][cid]].append(sr_mat[e, cid])
                for srs in by_act.values():
                    if len(srs) >= 2:
                        for i in range(len(srs)):
                            for j in range(i + 1, len(srs)):
                                same_diffs.append(abs(srs[i] - srs[j]))
            mean_ep = sub.mean(axis=1).mean() * 100
            bo3 = sub[:3].max(axis=0).mean() * 100
            bo_all = sub.max(axis=0).mean() * 100
            same_abs = float(np.mean(same_diffs) * 100) if same_diffs else float("nan")
            print(
                f"  Repeated-Epoch Variance ({len(valid_eps)} eps): mean_ep={mean_ep:.2f}% | "
                f"same-action-seq |ΔSR|={same_abs:.2f}% (n={len(same_diffs)}) | "
                f"Same-Policy Bo3={bo3:.2f}% (+{bo3-mean_ep:.2f}), Bo{len(valid_eps)}={bo_all:.2f}% (+{bo_all-mean_ep:.2f})"
            )
            out["same_action_abs_diff_sr"] = same_abs
            out["same_policy_bo3_gain"] = float(bo3 - mean_ep)
            out["same_policy_bo_all_sr"] = float(bo_all)
    else:
        print("  Repeated-epoch eval dir not found — skipping Same-Policy Best-of-K check.")
    return out


# ---------------------------------------------------------------------------
# LEVEL 3: Neighbor Consistency (Model-Free Learnability)
# ---------------------------------------------------------------------------
def run_level3(emb: np.ndarray, emb_desc: str, Q: np.ndarray, cases: np.ndarray) -> dict:
    print(f"\n[LEVEL 3] Neighbor Consistency — Model-Free Learnability ({emb_desc})")
    print("-" * 92)
    n, k_models = Q.shape
    hi = k_models - 1
    sim = emb @ emb.T
    actions = Q.argmax(axis=1)
    q20 = Q[:, hi] - Q[:, 0]
    hm = np.abs(q20) >= 0.5

    cls_freq = np.bincount(actions, minlength=k_models) / n
    rand_agree = float(np.sum(cls_freq ** 2))

    res = {"random_agree_pct": rand_agree * 100}
    for k in (1, 5):
        nn_q20 = np.zeros(n)
        nn_agree = np.zeros(n)
        nn_sim = np.zeros(n)
        for i in range(n):
            s = sim[i].copy()
            s[cases == cases[i]] = -1e9
            top_k = np.argpartition(s, -k)[-k:]
            nn_sim[i] = s[top_k].mean()
            nn_q20[i] = q20[top_k].mean()
            nn_agree[i] = (actions[top_k] == actions[i]).mean()
        corr_all = float(np.corrcoef(q20, nn_q20)[0, 1])
        corr_hm = float(np.corrcoef(q20[hm], nn_q20[hm])[0, 1]) if hm.sum() >= 20 else float("nan")
        agree_pct = float(nn_agree.mean() * 100)
        print(
            f"  Top-{k} cross-case NN: mean_sim={nn_sim.mean():.3f} | "
            f"label_agree={agree_pct:.2f}% (vs rand {rand_agree*100:.2f}%, {agree_pct-rand_agree*100:+.2f}%) | "
            f"corr(Q{hi}-Q0)={corr_all:+.4f} | high-margin corr={corr_hm:+.4f} (n={hm.sum()})"
        )
        res[f"top{k}_agree_pct"] = agree_pct
        res[f"top{k}_corr_q20"] = corr_all
        res[f"top{k}_corr_q20_hm"] = corr_hm
    return res


# ---------------------------------------------------------------------------
# LEVEL 4: 5-Fold GroupKFold Feature-Ablation Probes
# ---------------------------------------------------------------------------
def eval_ridge_oof(X: np.ndarray, Y: np.ndarray, cases: np.ndarray, alpha: float = 50.0, weights=None):
    valid = np.all(np.isfinite(Y), axis=1)
    if weights is not None:
        valid = valid & (weights > 0)
    idx = np.where(valid)[0]
    if len(idx) < 50:
        return None
    X_v, Y_v, g_v = X[idx], Y[idx], cases[idx]
    w_v = weights[idx] if weights is not None else np.ones(len(idx))

    gkf = GroupKFold(n_splits=5)
    oof = np.zeros_like(Y_v, dtype=np.float64)
    for tr, va in gkf.split(X_v, Y_v, g_v):
        reg = Ridge(alpha=alpha)
        reg.fit(X_v[tr], Y_v[tr], sample_weight=w_v[tr])
        oof[va] = reg.predict(X_v[va])
    return _score_oof_predictions(oof, Y_v)


def _score_oof_predictions(oof: np.ndarray, Y: np.ndarray) -> dict:
    k_models = Y.shape[1]
    hi = k_models - 1
    diff_true = Y[:, hi] - Y[:, 0]
    diff_pred = oof[:, hi] - oof[:, 0]
    r2 = float(r2_score(diff_true, diff_pred))
    preds = oof.argmax(axis=1)
    val_q = float(Y[np.arange(len(Y)), preds].mean())
    best_sgl = float(max(Y[:, a].mean() for a in range(k_models)))
    oracle = float(Y.max(axis=1).mean())
    gap = max(oracle - best_sgl, 1e-9)
    hm = np.abs(diff_true) >= 0.5
    auc = float("nan")
    if hm.sum() >= 20 and len(np.unique(diff_true[hm] > 0)) == 2:
        auc = float(roc_auc_score((diff_true[hm] > 0).astype(int), diff_pred[hm]))
    return {
        "n": len(Y),
        "val_q": val_q,
        "best_single": best_sgl,
        "gain": val_q - best_sgl,
        "pct_gap": (val_q - best_sgl) / gap * 100,
        "r2_2v0": r2,
        "auc_hm": auc,
        "preds": preds,
    }


def run_level4(data: list, emb: np.ndarray, Q: np.ndarray, steps: np.ndarray, cases: np.ndarray) -> dict:
    print("\n[LEVEL 4] 5-Fold GroupKFold Feature-Ablation Probes (Zero Case Leakage)")
    print("-" * 92)
    X_step = np.eye(8, dtype=np.float32)[np.clip(steps, 0, 7)]
    X_surf = extract_surface_features(data)

    # Leakage-free nearest-neighbor ref_emb computed strictly within each training fold for D
    gkf = GroupKFold(n_splits=5)
    oof_d = np.zeros_like(Q, dtype=np.float64)
    oof_logreg = np.zeros_like(Q, dtype=np.float64)
    y_cls = Q.argmax(axis=1)

    for tr, va in gkf.split(emb, Q, cases):
        # Retrieve top-1 neighbor from training fold (excluding same case for train rows)
        sim_tr = emb[tr] @ emb[tr].T
        ref_tr = np.zeros_like(emb[tr])
        for i in range(len(tr)):
            s = sim_tr[i].copy()
            s[cases[tr] == cases[tr[i]]] = -1e9
            ref_tr[i] = emb[tr[int(np.argmax(s))]]
        sim_va = emb[va] @ emb[tr].T
        ref_va = emb[tr[np.argmax(sim_va, axis=1)]]

        Xd_tr = np.hstack([X_step[tr], X_surf[tr], emb[tr], ref_tr])
        Xd_va = np.hstack([X_step[va], X_surf[va], emb[va], ref_va])
        oof_d[va] = Ridge(alpha=150.0).fit(Xd_tr, Q[tr]).predict(Xd_va)

        Xc_tr = np.hstack([X_step[tr], emb[tr]])
        Xc_va = np.hstack([X_step[va], emb[va]])
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit(Xc_tr, y_cls[tr])
        oof_logreg[va] = clf.predict_proba(Xc_va)

    probes = [
        ("A. Step only (Ridge)", eval_ridge_oof(X_step, Q, cases, alpha=10.0)),
        ("B. Step + Surface stats (Ridge)", eval_ridge_oof(np.hstack([X_step, X_surf]), Q, cases, alpha=20.0)),
        ("C. Step + Text emb (Ridge)", eval_ridge_oof(np.hstack([X_step, emb]), Q, cases, alpha=100.0)),
        ("D. Step + Stats + Text + Ref (Ridge)", _score_oof_predictions(oof_d, Q)),
        ("E. Step + Text emb (LogReg Hard-CE)", _score_oof_predictions(oof_logreg, Q)),
    ]

    k_models = Q.shape[1]
    dist_hdr = "Pred Dist [" + "/".join(str(a) for a in range(k_models)) + "]"
    print(f"  {'Probe':<38} | {'Val Q':>7} {'Gain':>8} {'%Gap':>6} | {'R2(L-S)':>8} {'HM-AUC':>6} | {dist_hdr:>19}")
    out = {}
    for name, m in probes:
        print(
            f"  {name:<38} | {m['val_q']:7.4f} {m['gain']:+8.4f} {m['pct_gap']:+5.1f}% | "
            f"{m['r2_2v0']:+8.4f} {m['auc_hm']:6.3f} | {fmt_dist(m['preds'], k_models)}"
        )
        out[name] = {k: v for k, v in m.items() if k != "preds"}
    return out


# ---------------------------------------------------------------------------
# LEVEL 5: Target & Loss Denoising Check
# ---------------------------------------------------------------------------
def run_level5(emb: np.ndarray, Q: np.ndarray, steps: np.ndarray, cases: np.ndarray, tree_info: dict | None) -> dict:
    print("\n[LEVEL 5] Target & Loss Denoising Check (5-Fold GroupKFold)")
    print("-" * 92)
    k_models = Q.shape[1]
    hi = k_models - 1
    X_step = np.eye(8, dtype=np.float32)[np.clip(steps, 0, 7)]
    X = np.hstack([X_step, emb]).astype(np.float32)

    q_sorted = np.sort(Q, axis=1)
    margin = q_sorted[:, -1] - q_sorted[:, -2]

    # 5A: Alternative targets / weightings (Ridge)
    target_configs = [
        ("Target: Raw Q (unweighted)", Q, None),
        ("Target: Raw Q (w=margin)", Q, margin),
        ("Target: Raw Q (margin>=0.5 train)*", Q, (margin >= 0.5).astype(float)),
    ]
    if tree_info is not None:
        Nsa = tree_info["Nsa"]
        if (Nsa >= 0).all():
            target_configs.append(("Target: Raw Q (w=min_Nsa)", Q, Nsa.min(axis=1).astype(float)))
        target_configs.append(("Target: Bellman Q* (max backup)", tree_info["Q_star"], None))
        target_configs.append(("Target: Immediate delta C(s,a)-C(s)", tree_info["imm"], None))

    print("  [5A. Alternative Targets & Sample Weightings — Ridge(step + emb)]")
    print(f"  {'Target / Weighting':<38} | {'BestSgl':>7} {'Val Q':>7} {'Gain':>8} {'%Gap':>6} | {'R2(2-0)':>8} {'HM-AUC':>6}")
    out = {"targets": {}, "losses": {}}
    for name, tmat, w in target_configs:
        if "margin>=0.5 train" in name:
            # Train ONLY on margin>=0.5, evaluate on ALL val rows
            gkf = GroupKFold(n_splits=5)
            oof = np.zeros_like(Q, dtype=np.float64)
            ok = True
            for tr, va in gkf.split(X, Q, cases):
                tr_hm = tr[margin[tr] >= 0.5]
                if len(tr_hm) < 20:
                    ok = False
                    break
                oof[va] = Ridge(alpha=100.0).fit(X[tr_hm], Q[tr_hm]).predict(X[va])
            m = _score_oof_predictions(oof, Q) if ok else None
        else:
            m = eval_ridge_oof(X, tmat, cases, alpha=100.0, weights=w)
        if m is None:
            print(f"  {name:<38} | (insufficient samples)")
            continue
        print(
            f"  {name:<38} | {m['best_single']:7.4f} {m['val_q']:7.4f} {m['gain']:+8.4f} {m['pct_gap']:+5.1f}% | "
            f"{m['r2_2v0']:+8.4f} {m['auc_hm']:6.3f}"
        )
        out["targets"][name] = {k: v for k, v in m.items() if k != "preds"}

    # 5B: Neural MLP Loss Comparison (PyTorch)
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        print("  PyTorch not installed — skipping 5B neural loss sweep.")
        return out

    device = torch.device("cpu")
    loss_configs = [
        ("Loss: Hard-CE (baseline)", "hard_ce", 0.0),
        ("Loss: SoftQ (tau=0.3)", "softq_0.3", 0.0),
        ("Loss: Direct Expected-Q", "expected_q", 0.0),
        ("Loss: Advantage-MSE", "adv_mse", 0.0),
        ("Loss: Direct Expected-Q (m>=0.5)", "expected_q", 0.5),
    ]

    dist_hdr = "Pred Dist [" + "/".join(str(a) for a in range(k_models)) + "]"
    print("\n  [5B. MLP Loss Sweep — Watch for Always-Large Collapse Under Direct Expected-Q]")
    print(f"  {'Loss':<38} | {'BestEp':>6} {'Val Q':>7} {'Gain':>8} {'%Gap':>6} | {dist_hdr:>19}")
    best_sgl = float(max(Q[:, a].mean() for a in range(k_models)))
    oracle = float(Q.max(axis=1).mean())
    gap = max(oracle - best_sgl, 1e-9)
    epochs = 15

    for label, lname, mf in loss_configs:
        gkf = GroupKFold(n_splits=5)
        oof_ep = np.zeros((epochs, len(Q), k_models), dtype=np.float32)
        ok = True
        for fold, (tr, va) in enumerate(gkf.split(X, Q, cases)):
            torch.manual_seed(42 + fold)
            tr_use = tr[margin[tr] >= mf] if mf > 0 else tr
            if len(tr_use) < 32:
                ok = False
                break
            X_tr = torch.tensor(X[tr_use], device=device)
            Q_tr = torch.tensor(Q[tr_use], dtype=torch.float32, device=device)
            X_va = torch.tensor(X[va], device=device)
            net = nn.Sequential(
                nn.Linear(X.shape[1], 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(128, k_models),
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
            bs = 256
            for ep in range(epochs):
                net.train()
                perm = torch.randperm(len(tr_use), device=device)
                for s in range(0, len(tr_use), bs):
                    idx = perm[s:s + bs]
                    opt.zero_grad()
                    logits = net(X_tr[idx])
                    q_b = Q_tr[idx]
                    if lname == "hard_ce":
                        loss = F.cross_entropy(logits, q_b.argmax(dim=-1))
                    elif lname == "softq_0.3":
                        tgt = F.softmax(q_b / 0.3, dim=-1)
                        loss = -(tgt * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                    elif lname == "expected_q":
                        loss = -(F.softmax(logits, dim=-1) * q_b).sum(dim=-1).mean()
                    elif lname == "adv_mse":
                        adv = q_b - q_b.mean(dim=-1, keepdim=True)
                        pred_adv = logits - logits.mean(dim=-1, keepdim=True)
                        loss = F.mse_loss(pred_adv, adv)
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    oof_ep[ep, va] = net(X_va).numpy()
        if not ok:
            print(f"  {label:<38} | (insufficient samples)")
            continue
        ep_qs = [float(Q[np.arange(len(Q)), oof_ep[e].argmax(axis=1)].mean()) for e in range(epochs)]
        be = int(np.argmax(ep_qs))
        preds = oof_ep[be].argmax(axis=1)
        gain = ep_qs[be] - best_sgl
        pct = gain / gap * 100
        print(f"  {label:<38} | {be+1:6d} {ep_qs[be]:7.4f} {gain:+8.4f} {pct:+5.1f}% | {fmt_dist(preds, k_models)}")
        out["losses"][label] = {
            "best_ep": be + 1,
            "val_q": ep_qs[be],
            "gain": gain,
            "pct_gap": pct,
            "pct_large": float((preds == hi).mean() * 100),
        }
    return out


# ---------------------------------------------------------------------------
# LEVEL 6: Qualitative "Human Oracle" Check
# ---------------------------------------------------------------------------
def run_level6(data: list, Q: np.ndarray, mcts_train_dir: str, n_qual: int = 6, blind: bool = False, seed: int = 42):
    print(f"\n[LEVEL 6] Qualitative 'Human Oracle' High-Margin Check (n={n_qual}, blind={blind})")
    print("-" * 92)
    rng = np.random.default_rng(seed)
    hi = Q.shape[1] - 1
    diff = Q[:, hi] - Q[:, 0]
    small_wins = np.where(diff <= -0.5)[0]
    large_wins = np.where(diff >= 0.5)[0]

    k_each = max(1, n_qual // 2)
    pick_s = rng.choice(small_wins, size=min(k_each, len(small_wins)), replace=False).tolist() if len(small_wins) else []
    pick_l = rng.choice(large_wins, size=min(k_each, len(large_wins)), replace=False).tolist() if len(large_wins) else []
    picks = pick_s + pick_l
    if blind:
        rng.shuffle(picks)

    mcts_subdir = os.path.join(mcts_train_dir, "mcts") if mcts_train_dir else ""
    by_case_actions = defaultdict(dict)
    for row in data:
        by_case_actions[row["case"]][row["step"]] = row["action"]

    for idx_i, i in enumerate(picks, 1):
        row = data[i]
        cid, stp = row["case"], row["step"]
        q_vals = [round(float(x), 3) for x in Q[i]]
        winner = f"LARGE ({hi})" if diff[i] > 0 else "SMALL (0)"
        header = f"Example #{idx_i} | case={cid}, step={stp}"
        if not blind:
            header += f" | Winner={winner} | Q={q_vals} (Q{hi}-Q0={diff[i]:+.3f})"
        print(f"\n  --- {header} ---")
        last_turns = row["state"][-3:]
        for t in last_turns:
            txt = t["content"].replace("\n", " ")[:220]
            print(f"    [{t['role']:<9}] {txt}")

        if not blind and mcts_subdir and os.path.isdir(mcts_subdir):
            mp = os.path.join(mcts_subdir, f"{cid}.pkl")
            if os.path.exists(mp):
                with open(mp, "rb") as f:
                    reals = pickle.load(f)["realizations"]
                prefix_acts = [by_case_actions[cid][s] for s in range(stp) if s in by_case_actions[cid]]
                prefix = "__".join(str(a) for a in prefix_acts)
                for a, lbl in [(0, "Small(0)"), (hi, f"Large({hi})")]:
                    key = str(a) if prefix == "" else f"{prefix}__{a}"
                    if key in reals:
                        sess, c_val, done_val = reals[key]
                        sys_txt = sess.history[-2][2].replace("\n", " ")[:200]
                        usr_txt = sess.history[-1][2].replace("\n", " ")[:180]
                        print(f"    -> Branch {lbl} (C={c_val}, done={done_val}):")
                        print(f"         sys: {sys_txt}")
                        print(f"         usr: {usr_txt}")


# ---------------------------------------------------------------------------
# Go / No-Go Gate Summary
# ---------------------------------------------------------------------------
def print_gate_summary(pool: str, task: str, l2: dict, l3: dict, l4: dict, l5: dict):
    print("\n" + "=" * 92)
    print(f"GO / NO-GO TRAINABILITY GATES — {pool}/{task}")
    print("=" * 92)

    # Gate 1: Repeat-run variance < 3%
    if "same_action_abs_diff_sr" in l2 and np.isfinite(l2["same_action_abs_diff_sr"]):
        v = l2["same_action_abs_diff_sr"]
        status = "PASS" if v < 3.0 else "FAIL"
        print(f"  [Gate 1: Environment Stability]  {status:<4} | same-action |ΔSR| = {v:.2f}% (target < 3.0%)")
    else:
        print("  [Gate 1: Environment Stability]  SKIP | (no repeated-epoch eval data)")

    # Gate 2: Neighbor corr > 0.10 AND Text improves HM-AUC by >= +0.05 (reaching >= 0.65)
    c5 = l3.get("top5_corr_q20", float("nan"))
    auc_step = l4.get("A. Step only (Ridge)", {}).get("auc_hm", float("nan"))
    auc_txt = l4.get("C. Step + Text emb (Ridge)", {}).get("auc_hm", float("nan"))
    if np.isfinite(c5) and np.isfinite(auc_step) and np.isfinite(auc_txt):
        g2 = (c5 > 0.10) and (auc_txt >= 0.65) and ((auc_txt - auc_step) >= 0.05)
        status = "PASS" if g2 else "FAIL"
        print(
            f"  [Gate 2: Text Signal & Smooth.]  {status:<4} | Top-5 NN corr={c5:+.4f} (>0.10), "
            f"HM-AUC step={auc_step:.3f} -> +text={auc_txt:.3f} (need >=0.65 & +0.05)"
        )
    else:
        print("  [Gate 2: Text Signal & Smooth.]  SKIP | (Levels 3/4 not run)")

    # Gate 3: Direct Expected-Q MLP beats Always-Large without collapsing to >95% Large
    expq = l5.get("losses", {}).get("Loss: Direct Expected-Q")
    if expq is not None:
        g3 = (expq["pct_gap"] >= 3.0) and (expq["pct_large"] < 95.0)
        status = "PASS" if g3 else "FAIL"
        print(
            f"  [Gate 3: Non-Trivial Val Q Gain] {status:<4} | Direct Expected-Q: "
            f"{expq['pct_gap']:+.1f}% oracle gap (need >=+3%), Large usage={expq['pct_large']:.1f}% (<95%)"
        )
    else:
        print("  [Gate 3: Non-Trivial Val Q Gain] SKIP | (Level 5 not run)")


def audit_one(args, pool: str, task: str) -> dict:
    train_json = args.train_json or os.path.join(DIAL_ROUTER_ROOT, "data", pool, f"{task}_train.json")
    emb_pkl = args.emb_pkl or os.path.join(DIAL_ROUTER_ROOT, "data", pool, "emb", f"{task}_train_emb.pkl")
    mcts_train_dir = args.mcts_train_dir or os.path.join(DIAL_ROUTER_ROOT, "results", f"{pool}-{task}-qwen4")
    mcts_test_dir = args.mcts_test_dir or os.path.join(DIAL_ROUTER_ROOT, "results", f"{pool}-{task}-qwen4-mcts-test")
    train_eval_dir = args.train_eval_dir or os.path.join(DIAL_ROUTER_ROOT, "results", f"{pool}-{task}-qwen4-train")
    single_dirs = [
        os.path.join(DIAL_ROUTER_ROOT, "results", f"single-{m}-{task}-qwen4")
        for m in SINGLE_NAMES[pool]
    ]

    print("\n" + "#" * 92)
    print(f"# TRAINABILITY AUDIT: {pool}/{task}")
    print(f"#   train_json : {train_json}")
    print("#" * 92)

    data = load_json(train_json)
    Q = np.asarray([r["reward"] for r in data], dtype=np.float32)
    steps = np.asarray([r["step"] for r in data], dtype=np.int64)
    cases = np.asarray([r["case"] for r in data], dtype=np.int64)

    levels = {int(x.strip()) for x in args.levels.split(",") if x.strip()}
    tree_info = load_mcts_tree_arrays(data, mcts_train_dir, num_models=Q.shape[1]) if levels & {1, 5} else None
    emb, emb_desc = get_embeddings(data, emb_pkl, task) if levels & {3, 4, 5} else (None, "")

    report = {"pool": pool, "task": task}
    l2 = l3 = l4 = l5 = {}
    if 1 in levels:
        report["level1"] = run_level1(data, Q, steps, tree_info)
    if 2 in levels:
        l2 = run_level2(pool, task, mcts_test_dir, single_dirs, train_eval_dir)
        report["level2"] = l2
    if 3 in levels:
        l3 = run_level3(emb, emb_desc, Q, cases)
        report["level3"] = l3
    if 4 in levels:
        l4 = run_level4(data, emb, Q, steps, cases)
        report["level4"] = l4
    if 5 in levels:
        l5 = run_level5(emb, Q, steps, cases, tree_info)
        report["level5"] = l5
    if 6 in levels:
        run_level6(data, Q, mcts_train_dir, n_qual=args.n_qual, blind=args.blind)

    print_gate_summary(pool, task, l2, l3, l4, l5)
    return report


def main():
    p = argparse.ArgumentParser(description="6-level trainability diagnostic for DialRouter MCTS data.")
    p.add_argument("--pool", type=str, default="qwen3", choices=["qwen3", "llama3", "mix2"])
    p.add_argument("--task", type=str, default="jddc", choices=["jddc", "meddg", "sharegpt"])
    p.add_argument("--all", action="store_true", help="Run across all 6 (pool, task) datasets.")
    p.add_argument("--levels", type=str, default="1,2,3,4,5,6", help="Comma-separated levels to run (1..6).")
    p.add_argument("--n-qual", type=int, default=6, help="Number of Level 6 qualitative examples.")
    p.add_argument("--blind", action="store_true", help="Hide winner/branches in Level 6 for blind testing.")
    p.add_argument("--train-json", type=str, default=None, help="Override path to {task}_train.json.")
    p.add_argument("--emb-pkl", type=str, default=None, help="Override path to {task}_train_emb.pkl.")
    p.add_argument("--mcts-train-dir", type=str, default=None, help="Override path to results/{run_id} train MCTS dir.")
    p.add_argument("--mcts-test-dir", type=str, default=None, help="Override path to results/{run_id}-mcts-test dir.")
    p.add_argument("--train-eval-dir", type=str, default=None, help="Override path to results/{run_id}-train dir.")
    p.add_argument("--json-out", type=str, default=None, help="Optional path to dump numeric results as JSON.")
    args = p.parse_args()

    pairs = [(pl, tk) for pl in ["qwen3", "llama3"] for tk in ["jddc", "meddg", "sharegpt"]] if args.all else [(args.pool, args.task)]
    reports = [audit_one(args, pl, tk) for pl, tk in pairs]

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2, ensure_ascii=False)
        print(f"\nSaved JSON audit report -> {args.json_out}")


if __name__ == "__main__":
    main()
