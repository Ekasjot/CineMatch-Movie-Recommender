# 🎬 CineMatch — NLP-Based Movie Recommendation System

CineMatch is a content-based movie recommendation system built using Natural Language Processing (NLP) and Machine Learning.

The application recommends movies based on the similarity of their textual content, including movie overviews, genres, and combined tags. It uses **TF-IDF Vectorization** to convert text into numerical representations and **Cosine Similarity** to identify movies with similar content.

The project also features a clean, minimal Streamlit web interface where users can search for movies, select a title, and discover eight similar movie recommendations.

## ✨ Features

- **Content-Based Filtering:** Recommends movies based on their textual content.
- **TF-IDF Vectorization:** Converts movie-related text into numerical feature vectors.
- **Cosine Similarity:** Measures similarity between movies to generate recommendations.
- **Searchable Movie Selection:** Search and select movies using an interactive dropdown.
- **Top 8 Recommendations:** Displays eight movies most similar to the selected movie.
- **Movie Information:** Displays genres, descriptions, ratings, and similarity scores.
- **Interactive Streamlit UI:** A clean, minimal interface designed for a smooth user experience.

## 🧠 Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NLP | Text processing and feature representation |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | TF-IDF vectorization |
| Cosine Similarity | Movie similarity calculation |
| SciPy | Sparse matrix operations |
| Streamlit | Interactive web application |
| Pickle | Saving and loading trained preprocessing artifacts |

## ⚙️ How It Works

The recommendation pipeline follows these steps:

**1. Text Processing**

Movie overviews, genres, and combined tags are used to represent the content of each movie.

**2. TF-IDF Vectorization**

TF-IDF (Term Frequency–Inverse Document Frequency) transforms textual information into numerical feature vectors, highlighting words that are more informative across the movie collection.

**3. Similarity Calculation**

Cosine similarity is used to compare the TF-IDF vectors of movies and measure how closely their content matches.

**4. Recommendation Generation**

When a user selects a movie, the system calculates similarity scores against the movie collection and retrieves the eight most similar titles.

**5. User Interface**

Streamlit provides an interactive interface for searching movies and displaying personalized content-based recommendations.

## 📂 Project Structure

```text
CineMatch-Movie-Recommender/
│
├── app.py
│
├── indices(1).pkl
├── tfidf(1).pkl
├── tfidf_matrix.pkl
├── df(1).pkl
│
├── requirements.txt
└── README.md
```

## 🚀 Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/YOUR-USERNAME/CineMatch-Movie-Recommender.git
```

**2. Navigate to the project directory**

```bash
cd CineMatch-Movie-Recommender
```

**3. Create a virtual environment (recommended)**

```bash
python -m venv venv
```

Activate it:

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the application**

```bash
streamlit run app.py
```

The application will open automatically in your browser.

## 📊 Dataset & Model Artifacts

The project uses a movie dataset containing **45,443 movie records**.

The following serialized files are used by the application:

- `df(1).pkl` — Movie dataset and metadata.
- `indices(1).pkl` — Movie title-to-index mapping.
- `tfidf(1).pkl` — Saved TF-IDF vectorizer.
- `tfidf_matrix.pkl` — Precomputed TF-IDF feature matrix.

These artifacts allow the application to generate recommendations without rebuilding the text-processing pipeline every time it starts.

## 🎯 Learning Outcomes

Through this project, I explored and implemented:

- Practical applications of Natural Language Processing.
- Text representation using TF-IDF.
- Vector-based similarity calculations.
- Content-based recommendation techniques.
- Sparse matrix operations.
- Model artifact serialization using Pickle.
- Building interactive machine learning applications with Streamlit.

## 🔮 Future Improvements

- Integrate movie posters using a movie database API.
- Add movie recommendations based on multiple selected titles.
- Improve the search experience with fuzzy matching.
- Deploy the application for public access.
- Explore more advanced NLP techniques and recommendation approaches.

---

**Built with Python, NLP, Machine Learning, and Streamlit.**

*An exploration of how textual data can be transformed into meaningful movie recommendations.*
