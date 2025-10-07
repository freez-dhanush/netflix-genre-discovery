import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# --- Page Configuration ---
st.set_page_config(
    page_title="Netflix Content Genre Discovery",
    page_icon="🎬",
    layout="wide"
)

# --- NLP Preprocessing Functions ---
# Download NLTK data (cached for performance)
@st.cache_resource
def download_nltk_data():
    nltk.download('stopwords')
    nltk.download('punkt')
    nltk.download('punkt_tab')   # ✅ Added line to fix LookupError
    nltk.download('wordnet')
    return True

# Run the download setup
if download_nltk_data():
    st.sidebar.success("✅ NLTK data ready!")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)  # ✅ Fixed — now punkt_tab is available
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    return ' '.join(cleaned_tokens)

# --- Caching Data Loading and Processing ---
@st.cache_data
def load_and_process_data():
    df = pd.read_csv('netflix_titles.csv')
    df.dropna(subset=['description'], inplace=True)
    df_nlp = df[['title', 'description', 'listed_in']].copy()
    df_nlp['cleaned_description'] = df_nlp['description'].apply(clean_text)
    return df_nlp

# --- NLP Model Execution ---
@st.cache_data
def run_nlp_model(_df):
    tfidf_vectorizer = TfidfVectorizer(max_df=0.8, min_df=5, max_features=3000)
    tfidf_matrix = tfidf_vectorizer.fit_transform(_df['cleaned_description'])
    
    svd = TruncatedSVD(n_components=100, random_state=42)
    tfidf_matrix_reduced = svd.fit_transform(tfidf_matrix)
    
    k = 8
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    clusters = kmeans.fit_predict(tfidf_matrix_reduced)
    
    # Get top terms
    original_space_centroids = svd.inverse_transform(kmeans.cluster_centers_)
    order_centroids = original_space_centroids.argsort()[:, ::-1]
    terms = tfidf_vectorizer.get_feature_names_out()
    
    return clusters, terms, order_centroids, k

# --- Main App ---
st.title("🎬 Unsupervised Genre Discovery for Netflix Content")
st.markdown("""
This app uses Natural Language Processing (NLP) and K-Means clustering to automatically discover thematic categories in the Netflix content library based on their descriptions.
""")

# Load data and run model
df_nlp = load_and_process_data()
df_nlp['cluster'], terms, order_centroids, k = run_nlp_model(df_nlp)

# --- Sidebar for user input ---
st.sidebar.header("Explore Clusters")
cluster_names = {
    0: "International Dramas & Thrillers",
    1: "Documentary & Docuseries",
    2: "Stand-Up & Dark Comedy",
    3: "Family & Kids' Animation",
    4: "Crime & Action Movies",
    5: "Romantic Comedies & Dramas",
    6: "Independent & Arthouse Films",
    7: "TV Shows & Series"
}
selected_cluster = st.sidebar.selectbox(
    "Select a Genre Cluster", 
    options=sorted(cluster_names.keys()), 
    format_func=lambda x: f"Cluster {x}: {cluster_names[x]}"
)

# --- Main content display ---
st.header("Distribution of Content Clusters")
st.write("This chart shows how many titles fall into each automatically discovered category.")

# Countplot
fig, ax = plt.subplots(figsize=(10, 6))
sns.countplot(
    y='cluster', 
    data=df_nlp, 
    orient='h', 
    ax=ax, 
    palette='viridis', 
    order=df_nlp['cluster'].value_counts().index
)
ax.set_yticklabels([cluster_names[i] for i in df_nlp['cluster'].value_counts().index])
ax.set_title('Number of Titles in Each Cluster')
ax.set_xlabel('Number of Titles')
ax.set_ylabel('Discovered Genre Cluster')
st.pyplot(fig)

# --- Cluster Details ---
st.header(f"Exploring Cluster {selected_cluster}: {cluster_names[selected_cluster]}")

# Top terms
st.subheader("Top Keywords for this Cluster:")
top_terms = [terms[ind] for ind in order_centroids[selected_cluster, :10]]
st.info(', '.join(top_terms))

# Example titles
st.subheader("Example Titles from this Cluster:")
st.dataframe(df_nlp[df_nlp['cluster'] == selected_cluster][['title', 'listed_in', 'description']].head(10))
