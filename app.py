"""Premium 1 — Executive Dark Analytics GUI (Streamlit).
Run:  streamlit run app.py
"""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
OUT, FIG, DATA = BASE / "output", BASE / "figures", BASE / "data"

st.set_page_config(page_title="Community Mining — DSC306", page_icon="◈", layout="wide")
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#050d1d 0%,#0a1a33 55%,#071426 100%); color:#e6f1ff;}
section[data-testid="stSidebar"] {background:#061224; border-right:1px solid #12365e;}
section[data-testid="stSidebar"] * {color:#dbeafe !important;}
h1,h2,h3 {color:#f0f9ff !important; letter-spacing:.2px;}
.kpi {background:linear-gradient(160deg,#0d2447,#081830); border:1px solid #164e7e;
      border-radius:16px; padding:18px 20px; box-shadow:0 10px 30px rgba(0,0,0,.35);}
.kpi .label {color:#7dd3fc; font-size:12px; text-transform:uppercase; letter-spacing:1.6px;}
.kpi .value {color:#ffffff; font-size:34px; font-weight:800; line-height:1.15;}
.kpi .sub {color:#93c5fd; font-size:13px;}
.card {background:rgba(13,36,71,.72); border:1px solid #164e7e; border-radius:16px; padding:18px 20px;}
div[data-testid="stMetric"] {background:rgba(13,36,71,.72); border:1px solid #164e7e; border-radius:14px; padding:12px;}
.stDataFrame {border:1px solid #164e7e; border-radius:12px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load():
    summary = json.loads((OUT / "summary.json").read_text())
    return {
        "summary": summary,
        "clusters": pd.read_csv(OUT / "clusters.csv"),
        "top_terms": pd.read_csv(OUT / "top20_terms.csv"),
        "influencers": pd.read_csv(OUT / "top10_influencers.csv"),
        "users": pd.read_csv(OUT / "user_metrics.csv"),
        "dominant": pd.read_csv(OUT / "user_dominant_topics.csv"),
        "per_topic": pd.read_csv(OUT / "top_influencer_per_topic.csv"),
        "messages": pd.read_csv(DATA / "julia_discourse_cleaned.csv"),
        "message_clusters": pd.read_csv(OUT / "message_clusters.csv"),
    }

D = load(); S = D["summary"]

with st.sidebar:
    st.markdown("## ◈ Community Mining")
    st.caption("DSC306 DATA MINING (LAB)")
    page = st.radio("Navigate", ["Overview", "Text Mining", "Topic Clusters", "Network Graph",
                                  "Influencers", "User Search", "Insights"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Muhammad Zaeem**  \nSP25-BDS-030 · Solo")
    st.caption("Julia Discourse · Jan–Jun 2023")
    st.success("Pipeline status: complete")

def kpi(col, label, value, sub):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)

if page == "Overview":
    st.title("Mining an Online Discussion Community")
    st.caption("Topics, influencers and communities — Julia Discourse reply posts, 1 January–30 June 2023")
    c = st.columns(4)
    kpi(c[0], "Clean messages", f"{S['task1']['clean_messages']:,}", "minimum required: 2,000")
    kpi(c[1], "Distinct users", f"{S['task1']['distinct_users_total']:,}", "minimum required: 200")
    kpi(c[2], "K-Means topics", S["task3"]["chosen_k"], f"silhouette {S['task3']['kmeans_silhouette_sample']:.3f} (sample)")
    kpi(c[3], "Louvain communities", S["task4"]["communities"], f"modularity {S['task4']['modularity']:.3f}")
    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Interaction network")
        st.image(str(FIG / "network_communities.png"), use_container_width=True)
    with right:
        st.subheader("Topic discovery")
        st.bar_chart(D["clusters"].set_index("topic_name")["size"])
        st.markdown('<div class="card"><b>Integration result</b><br>'
                    f"Community–topic purity = <b>{S['task5']['purity']:.3f}</b> · "
                    f"NMI = <b>{S['task5']['nmi']:.3f}</b><br>"
                    "Communities are real, but they are not pure topic groups: "
                    "generalist experts bridge several topics.</div>", unsafe_allow_html=True)

elif page == "Text Mining":
    st.title("Text Mining")
    st.caption("Lower-casing → tokenization → stop-word removal → rule-based lemmatization → TF-IDF (1–2 grams)")
    c = st.columns(3)
    kpi(c[0], "Documents used", f"{S['task2']['documents_used']:,}", "≥3 cleaned tokens")
    kpi(c[1], "Vocabulary", f"{S['task2']['vocabulary_size']:,}", "TF-IDF features")
    kpi(c[2], "Median length", f"{S['task1']['median_words']:.0f} words", "per clean message")
    st.write("")
    a, b = st.columns(2)
    with a: st.image(str(FIG / "top20_terms.png"), use_container_width=True)
    with b: st.image(str(FIG / "wordcloud.png"), use_container_width=True)
    st.dataframe(D["top_terms"], use_container_width=True, hide_index=True)

elif page == "Topic Clusters":
    st.title("Topic Clusters")
    st.caption("TF-IDF → LSA/SVD (40 components) → K-Means, k = 10 chosen by elbow + silhouette + interpretability")
    a, b = st.columns(2)
    with a: st.image(str(FIG / "k_selection.png"), use_container_width=True)
    with b: st.image(str(FIG / "cluster_sizes.png"), use_container_width=True)
    st.dataframe(D["clusters"][["cluster", "topic_name", "size", "share_pct", "top_terms"]],
                 use_container_width=True, hide_index=True)
    topic = st.selectbox("Explore a topic", D["clusters"].topic_name)
    cid = int(D["clusters"].loc[D["clusters"].topic_name == topic, "cluster"].iloc[0])
    sample = D["message_clusters"][D["message_clusters"].cluster == cid].head(15)
    st.dataframe(sample[["author", "linked_user", "category", "topic"]],
                 use_container_width=True, hide_index=True)

elif page == "Network Graph":
    st.title("Network Graph")
    st.caption("Nodes = users · edges = replies · edge weight = number of interactions")
    c = st.columns(4)
    kpi(c[0], "Nodes", f"{S['task4']['nodes']:,}", "users")
    kpi(c[1], "Edges", f"{S['task4']['edges']:,}", "unique interactions")
    kpi(c[2], "Density", f"{S['task4']['density']:.4f}", "sparse expert network")
    kpi(c[3], "Components", S["task4"]["components"], "one connected graph")
    st.write("")
    st.image(str(FIG / "network_communities.png"), use_container_width=True)
    st.info(f"Louvain found {S['task4']['communities']} communities with modularity "
            f"{S['task4']['modularity']:.3f}. Largest communities: "
            f"{', '.join(map(str, S['task4']['community_sizes_top10']))} users.")

elif page == "Influencers":
    st.title("Influencers")
    st.caption("Degree, closeness, betweenness and PageRank — rankings differ because each measures a different kind of influence")
    a, b = st.columns([1, 1.2])
    with a: st.image(str(FIG / "top10_pagerank.png"), use_container_width=True)
    with b:
        st.dataframe(D["influencers"].round(4), use_container_width=True, hide_index=True)
    st.subheader("Most influential user per topic")
    st.dataframe(D["per_topic"][["topic_name", "user", "pagerank", "degree", "community"]]
                 .round(4), use_container_width=True, hide_index=True)

elif page == "User Search":
    st.title("User Search")
    query = st.text_input("Search a username", placeholder="e.g. ChrisRackauckas")
    users = D["users"]
    if query:
        users = users[users.user.str.contains(query, case=False, na=False)]
    st.dataframe(users.head(50).round(4), use_container_width=True, hide_index=True)
    if query and len(users):
        user = st.selectbox("Open profile", users.user.head(50))
        row = D["users"][D["users"].user == user].iloc[0]
        dom = D["dominant"][D["dominant"].user == user]
        c = st.columns(4)
        kpi(c[0], "PageRank", f"{row.pagerank:.4f}", "influence")
        kpi(c[1], "Degree", int(row.degree), "distinct partners")
        kpi(c[2], "Messages sent", int(row.messages_sent), "clean replies")
        kpi(c[3], "Community", int(row.community), "Louvain")
        st.write("")
        if len(dom):
            st.success(f"Dominant topic: {dom.iloc[0].topic_name} "
                       f"({int(dom.iloc[0].n)} of their clustered messages)")
        msgs = D["messages"][D["messages"].author == user].head(10)
        st.dataframe(msgs[["timestamp", "linked_user", "category", "topic"]],
                     use_container_width=True, hide_index=True)

else:  # Insights
    st.title("Insights for the Community Moderator")
    st.image(str(FIG / "community_topic_heatmap.png"), use_container_width=True)
    insights = [
        ("Protect the bridges", "ChrisRackauckas, stevengj and odow connect otherwise separate "
         "groups (highest betweenness/PageRank). If they go inactive, whole topic areas lose "
         "their fastest path to an expert — recognise and support them first."),
        ("Package help is a first-class need", "Packages/registry/dependencies is a full topic "
         "cluster (1,539 messages) and Tools/REPL/VS Code another (1,851). Pinned, maintained "
         "guides for installation and environment problems would cut repeat questions."),
        ("Communities ≠ topics", f"Purity is only {S['task5']['purity']:.2f} and NMI "
         f"{S['task5']['nmi']:.2f}: people who talk together do not only discuss one topic. "
         "Route questions by topic experts (per-topic influencers), not only by social group."),
        ("Performance is the identity topic", "Performance/arrays/multithreading (2,062 messages) "
         "plus types/dispatch (1,353) show the community's core promise. Benchmarks and "
         "type-stability explainers deserve flagship documentation."),
        ("Errors need templates", "Errors & troubleshooting (798 messages) and GitHub-issue "
         "discussions (865) suggest a standard 'minimal reproducible example' template would "
         "speed up answers and reduce back-and-forth."),
    ]
    for title, body in insights:
        st.markdown(f'<div class="card"><b>{title}</b><br>{body}</div>', unsafe_allow_html=True)
        st.write("")
    st.caption("Limitations: public forum replies only; linked user for general topic replies is the "
               "topic creator; code blocks removed before text mining; silhouette values are low, "
               "as is normal for overlapping forum topics.")
