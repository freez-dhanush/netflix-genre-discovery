# Unsupervised Genre Discovery for Netflix Content

**Live App Demo:** https://netflix-nlp-clustering.streamlit.app/

## 📖 Project Overview
This project uses unsupervised machine learning and Natural Language Processing (NLP) to analyze the descriptions of over 8,000 movies and TV shows in the Netflix library. By applying TF-IDF vectorization and K-Means clustering, the goal is to automatically discover hidden thematic categories and content genres, providing insights that could inform content strategy and recommendation engines.

---

## 💡 Key Findings: Discovered Genres
The model successfully identified 8 distinct content themes based on the show/movie descriptions:

- **Cluster 0: International Dramas & Thrillers**
- **Cluster 1: Documentary & Docuseries**
- **Cluster 2: Stand-Up & Dark Comedy**
- **Cluster 3: Family & Kids' Animation**
- **Cluster 4: Crime & Action Movies**
- **Cluster 5: Romantic Comedies & Dramas**
- **Cluster 6: Independent & Arthouse Films**
- **Cluster 7: TV Shows & Series**

These algorithmically-generated categories show a strong correlation with the human-assigned genres, validating the model's effectiveness. The interactive dashboard provides a tool for exploring these themes in detail.

---

## ⚙️ Technical Workflow
1.  **Data Preprocessing:** Cleaned the raw dataset by handling missing values and developed an NLP pipeline using NLTK for text processing (lowercasing, removing stopwords, and lemmatization).
2.  **Feature Extraction:** Converted the cleaned text descriptions into a numerical format using `TfidfVectorizer`, creating a matrix of over 8,000 documents and 3,000 features.
3.  **Dimensionality Reduction:** Optimized the model by applying `TruncatedSVD` to reduce the feature space from 3,000 to 100 principal components, improving clustering performance and reducing noise.
4.  **Unsupervised Learning:** Implemented K-Means clustering to group the content into 8 distinct thematic categories, with the optimal number of clusters determined by the Elbow Method.
5.  **Interactive Dashboard:** Built and deployed an interactive web application using Streamlit to present the findings, allowing users to explore the discovered genres, view top keywords, and see example titles from each category.

---

## 🚀 Getting Started
To run this project on your local machine, please follow these steps.

#### **Prerequisites**
You need to have Python (version 3.8 or higher) and pip installed on your system.

#### **Installation & Setup**

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/netflix-genre-discovery.git](https://github.com/your-username/netflix-genre-discovery.git)
    cd netflix-genre-discovery
    ```

2.  **Create and activate a virtual environment (Recommended):**
    * On Windows:
        ```bash
        python -m venv venv
        .\venv\Scripts\activate
        ```
    * On macOS/Linux:
        ```bash
        python3 -m venv venv
        source venv/bin/activate
        ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Streamlit application:**
    ```bash
    streamlit run app.py
    ```

5.  **Access the app:** Open your web browser and navigate to `http://localhost:8501`.

---

## 🛠️ Tools and Libraries Used
- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **NLP:** NLTK, Scikit-learn (`TfidfVectorizer`)
- **Machine Learning:** Scikit-learn (`TruncatedSVD`, `KMeans`)
- **Dashboard:** Streamlit
- **Visualization:** Matplotlib, Seaborn
