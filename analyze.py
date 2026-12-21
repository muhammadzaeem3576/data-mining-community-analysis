"""DSC306 final project analysis: Julia Discourse Jan-Jun 2023.
Tasks 1-5 pipeline. Writes output/*.csv, output/summary.json, figures/*.png
"""
import json, re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_distances
from wordcloud import WordCloud

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "julia_discourse_cleaned.csv"
OUT = BASE / "output"; FIG = BASE / "figures"
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
RNG = 42
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.labelsize": 10})
NAVY, CYAN, TEAL = "#0b1f3a", "#0891b2", "#14b8a6"

CUSTOM_STOP = set("""just think need want problem question answer thanks thank please help using use used
try tried trying way thing things something anything really actually maybe also like get got make made
one two first second new julia code example file work works working run running version
people know see look looks looking give given take lot bit part point case sure right well
hi hello everyone someone anyone dont doesnt didnt isnt arent cant wont wouldnt couldnt shouldnt
don doe doesn didn isn aren can won wouldn couldn shouldn does did im ive id ill youre thats whats lets
yes probably different difference change changed changes good great better best nice bad useful kind
idea ideas approach approaches thought thoughts sorry post posts check following note notes add added adding
guess going interesting solution solutions general generally value values time times day days mean means meaning
understand understood instead rather quite pretty much many often sometimes always never ever still already yet
even however therefore thus hence although though since because unless whether either neither both each other
another same such certain specific particular available possible likely unlikely able unable easier easy hard
difficult simple simply basically essentially literally currently recently previously finally eventually initially
originally normally usually typically specifically especially particularly mainly mostly largely fully completely
totally very fairly somewhat slightly highly extremely say said says user users inside defined define doing
read reading write writing""".split())
STOP = set(ENGLISH_STOP_WORDS) | CUSTOM_STOP
TOKEN = re.compile(r"[a-z][a-z0-9_+-]{1,}")

def lemmatize(w):
    """Light rule-based lemmatization (plural normalisation)."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("sses", "xes", "zes", "ches", "shes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w

def preprocess(text):
    toks = [t.strip("+-_") for t in TOKEN.findall(str(text).lower())]
    return " ".join(lemmatize(t) for t in toks if t not in STOP and len(t) > 2)

def save_fig(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=200, bbox_inches="tight"); plt.close()

def main():
    df = pd.read_csv(DATA)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    summary = {}
    # ---------- Task 1 ----------
    summary["task1"] = {
        "clean_messages": int(len(df)), "authors": int(df.author.nunique()),
        "distinct_users_total": int(len(set(df.author) | set(df.linked_user))),
        "topics": int(df.topic_id.nunique()),
        "date_min": str(df.timestamp.min()), "date_max": str(df.timestamp.max()),
        "median_words": float(df.word_count.median()), "mean_words": float(df.word_count.mean()),
        "duplicates": int(df.message_id.duplicated().sum()),
        "self_replies": int((df.author == df.linked_user).sum()),
        "missing_author_text_linked": int(df[["author", "text", "linked_user"]].isna().sum().sum()),
        "top_categories": df.category.value_counts().head(10).to_dict(),
    }
    monthly = df.set_index("timestamp").resample("ME").size()
    plt.figure(figsize=(8, 3.6)); monthly.plot(marker="o", color=CYAN, lw=2)
    plt.title("Clean reply messages per month (2023)"); plt.ylabel("Messages"); plt.xlabel("")
    plt.grid(alpha=.25); save_fig("messages_per_month.png")
    cats = df.category.value_counts().head(10).iloc[::-1]
    plt.figure(figsize=(8, 4.2)); cats.plot(kind="barh", color=NAVY)
    plt.title("Top forum categories"); plt.xlabel("Clean messages"); save_fig("top_categories.png")

    # ---------- Task 2 ----------
    df["clean_text"] = df.text.map(preprocess)
    text_df = df[df.clean_text.str.split().str.len() >= 3].reset_index(drop=True)
    vec = TfidfVectorizer(max_features=8000, min_df=5, max_df=0.35, ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform(text_df.clean_text)
    terms = np.array(vec.get_feature_names_out())
    weights = np.asarray(X.mean(axis=0)).ravel()
    top_idx = weights.argsort()[::-1][:20]
    top_terms = pd.DataFrame({"term": terms[top_idx], "mean_tfidf": weights[top_idx]})
    top_terms.to_csv(OUT / "top20_terms.csv", index=False)
    summary["task2"] = {"documents_used": int(len(text_df)), "vocabulary_size": int(len(terms)), "tfidf_shape": list(X.shape),
                        "top20_terms": top_terms.term.tolist()}
    plt.figure(figsize=(8, 5))
    plt.barh(top_terms.term.iloc[::-1], top_terms.mean_tfidf.iloc[::-1], color=CYAN)
    plt.title("Top 20 terms by mean TF-IDF weight"); plt.xlabel("Mean TF-IDF"); save_fig("top20_terms.png")
    freq = {t: float(w) for t, w in zip(terms, weights) if " " not in t}
    wc = WordCloud(width=1100, height=550, background_color="white",
                   colormap="viridis", max_words=120).generate_from_frequencies(freq)
    plt.figure(figsize=(10, 5)); plt.imshow(wc, interpolation="bilinear"); plt.axis("off")
    plt.title("Word cloud of highest-weighted terms"); save_fig("wordcloud.png")

    # ---------- Task 3 ----------
    svd = TruncatedSVD(n_components=40, random_state=RNG)
    Z = normalize(svd.fit_transform(X))
    sample_idx = np.random.RandomState(RNG).choice(len(text_df), size=3000, replace=False)
    rows = []
    for k in range(6, 13):
        km = KMeans(n_clusters=k, n_init=10, random_state=RNG).fit(Z)
        sil = silhouette_score(Z[sample_idx], km.labels_[sample_idx])
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette_sample": float(sil)})
        print("k", k, rows[-1])
    ksel = pd.DataFrame(rows); ksel.to_csv(OUT / "k_selection.csv", index=False)
    # Silhouette keeps rising slowly with k; k=10 is the elbow/interpretability
    # balance: 10 readable topics without fragmenting into near-duplicates.
    chosen_k = 10
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(ksel.k, ksel.inertia, marker="o", color=NAVY, label="Inertia (elbow)")
    ax1.set_xlabel("k"); ax1.set_ylabel("Inertia")
    ax2 = ax1.twinx(); ax2.plot(ksel.k, ksel.silhouette_sample, marker="s", color=TEAL, label="Silhouette")
    ax2.set_ylabel("Silhouette (3,000-message sample)")
    plt.title(f"Choosing k: elbow + silhouette (chosen k={chosen_k})"); save_fig("k_selection.png")

    km = KMeans(n_clusters=chosen_k, n_init=20, random_state=RNG).fit(Z)
    text_df["cluster"] = km.labels_
    km_sil = float(silhouette_score(Z[sample_idx], km.labels_[sample_idx]))
    # DBSCAN with cosine distance on a 4,000-message TF-IDF sample
    db_idx = np.random.RandomState(RNG).choice(len(text_df), size=4000, replace=False)
    D = cosine_distances(X[db_idx])
    best_db = None
    for eps in [0.75, 0.8, 0.85, 0.9]:
        labels = DBSCAN(eps=eps, min_samples=10, metric="precomputed").fit_predict(D)
        ncl = len(set(labels)) - (1 if -1 in labels else 0)
        noise = float((labels == -1).mean())
        if ncl >= 2 and noise < 0.95:
            mask = labels != -1
            sil = float(silhouette_score(D[mask][:, mask], labels[mask], metric="precomputed")) if mask.sum() > ncl else -1
            cand = {"eps": eps, "clusters": int(ncl), "noise_fraction": noise, "silhouette_non_noise": sil}
            print("DBSCAN", cand)
            if best_db is None or sil > best_db["silhouette_non_noise"]:
                best_db = cand
    cluster_rows = []
    for c in range(chosen_k):
        idx = np.where(text_df.cluster.values == c)[0]
        w = np.asarray(X[idx].mean(axis=0)).ravel()
        top = terms[w.argsort()[::-1][:10]].tolist()
        cluster_rows.append({"cluster": c, "size": int(len(idx)),
                             "share_pct": round(100 * len(idx) / len(text_df), 1),
                             "top_terms": ", ".join(top)})
        print(c, len(idx), top)
    clusters = pd.DataFrame(cluster_rows).sort_values("size", ascending=False)
    clusters.to_csv(OUT / "clusters_raw.csv", index=False)
    summary["task3"] = {"chosen_k": chosen_k, "kmeans_silhouette_sample": km_sil,
                        "dbscan_cosine_best": best_db,
                        "svd_explained_variance": float(svd.explained_variance_ratio_.sum())}
    plt.figure(figsize=(8, 4))
    plt.bar(clusters.cluster.astype(str), clusters["size"], color=CYAN)
    plt.title("K-Means cluster sizes"); plt.xlabel("Cluster"); plt.ylabel("Messages")
    save_fig("cluster_sizes.png")

    # ---------- Task 4 ----------
    edges = (df.groupby(["author", "linked_user"]).size().reset_index(name="weight"))
    G = nx.Graph()
    for r in edges.itertuples():
        if G.has_edge(r.author, r.linked_user):
            G[r.author][r.linked_user]["weight"] += r.weight
        else:
            G.add_edge(r.author, r.linked_user, weight=int(r.weight))
    degree = dict(G.degree()); wdegree = dict(G.degree(weight="weight"))
    closeness = nx.closeness_centrality(G)
    betweenness = nx.betweenness_centrality(G, weight=None, seed=RNG)
    pagerank = nx.pagerank(G, weight="weight")
    comms = louvain_communities(G, weight="weight", seed=RNG)
    mod = float(modularity(G, comms, weight="weight"))
    user_community = {}
    for i, members in enumerate(sorted(comms, key=len, reverse=True)):
        for u in members:
            user_community[u] = i
    sent = df.author.value_counts(); received = df.linked_user.value_counts()
    users = pd.DataFrame({
        "user": list(G.nodes),
        "degree": [degree[u] for u in G.nodes],
        "weighted_degree": [wdegree[u] for u in G.nodes],
        "closeness": [closeness[u] for u in G.nodes],
        "betweenness": [betweenness[u] for u in G.nodes],
        "pagerank": [pagerank[u] for u in G.nodes],
        "community": [user_community[u] for u in G.nodes],
        "messages_sent": [int(sent.get(u, 0)) for u in G.nodes],
        "replies_received": [int(received.get(u, 0)) for u in G.nodes],
    }).sort_values("pagerank", ascending=False)
    users.to_csv(OUT / "user_metrics.csv", index=False)
    users.head(10).to_csv(OUT / "top10_influencers.csv", index=False)
    comm_sizes = Counter(user_community.values())
    summary["task4"] = {
        "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
        "density": float(nx.density(G)), "components": nx.number_connected_components(G),
        "communities": len(comms), "modularity": mod,
        "community_sizes_top10": [int(comm_sizes[i]) for i in range(min(10, len(comms)))],
        "top10_pagerank": users.head(10).user.tolist(),
        "top_degree": users.sort_values("degree", ascending=False).head(5).user.tolist(),
        "top_betweenness": users.sort_values("betweenness", ascending=False).head(5).user.tolist(),
        "top_closeness": users.sort_values("closeness", ascending=False).head(5).user.tolist(),
    }
    # Network figure: 320 highest-degree users for readability
    keep = [u for u, _ in sorted(degree.items(), key=lambda x: -x[1])[:320]]
    H = G.subgraph(keep)
    pos = nx.spring_layout(H, seed=RNG, weight="weight", k=0.35)
    plt.figure(figsize=(10, 8))
    nx.draw_networkx_edges(H, pos, alpha=0.12, width=0.5)
    nx.draw_networkx_nodes(H, pos, node_size=[30 + degree[u] * 1.6 for u in H.nodes],
                           node_color=[user_community[u] for u in H.nodes],
                           cmap="tab20", alpha=0.9, linewidths=0)
    labels = {u: u for u in users.head(12).user if u in H}
    nx.draw_networkx_labels(H, pos, labels=labels, font_size=8)
    plt.title("Interaction network coloured by Louvain community\n(320 highest-degree users shown)")
    plt.axis("off"); save_fig("network_communities.png")
    plt.figure(figsize=(8, 4.4))
    top10 = users.head(10).iloc[::-1]
    plt.barh(top10.user, top10.pagerank, color=TEAL)
    plt.title("Top 10 influencers by PageRank"); plt.xlabel("PageRank"); save_fig("top10_pagerank.png")

    # ---------- Task 5 ----------
    dom = (text_df.groupby(["author", "cluster"]).size().reset_index(name="n")
             .sort_values(["author", "n"], ascending=[True, False])
             .drop_duplicates("author").rename(columns={"author": "user", "cluster": "dominant_cluster"}))
    dom["community"] = dom.user.map(user_community)
    dom = dom.merge(users[["user", "pagerank", "degree"]], on="user", how="left")
    dom.to_csv(OUT / "user_dominant_topics.csv", index=False)
    crosstab = pd.crosstab(dom.community, dom.dominant_cluster)
    crosstab.to_csv(OUT / "community_topic_crosstab.csv")
    purity = float(crosstab.max(axis=1).sum() / crosstab.values.sum())
    nmi = float(normalized_mutual_info_score(dom.community, dom.dominant_cluster))
    top_per_topic = (dom.sort_values("pagerank", ascending=False)
                        .drop_duplicates("dominant_cluster")
                        .sort_values("dominant_cluster"))
    top_per_topic.to_csv(OUT / "top_influencer_per_topic.csv", index=False)
    summary["task5"] = {"authors_with_dominant_topic": int(len(dom)), "purity": purity, "nmi": nmi,
                        "top_influencer_per_cluster": {int(r.dominant_cluster): r.user
                                                       for r in top_per_topic.itertuples()}}
    big = crosstab.loc[crosstab.sum(axis=1).sort_values(ascending=False).head(12).index]
    plt.figure(figsize=(9, 5.5))
    plt.imshow(big.values, cmap="YlGnBu", aspect="auto")
    plt.colorbar(label="Users")
    plt.xticks(range(len(big.columns)), [f"C{c}" for c in big.columns])
    plt.yticks(range(len(big.index)), [f"Community {i}" for i in big.index])
    for i in range(big.shape[0]):
        for j in range(big.shape[1]):
            if big.values[i, j] > 0:
                plt.text(j, i, int(big.values[i, j]), ha="center", va="center", fontsize=8)
    plt.title("Network communities vs dominant topics (12 largest communities)")
    plt.xlabel("Dominant topic cluster"); save_fig("community_topic_heatmap.png")

    text_df[["message_id", "author", "linked_user", "timestamp", "category", "topic", "cluster"]].to_csv(
        OUT / "message_clusters.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))

if __name__ == "__main__":
    main()
