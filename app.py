import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. വെബ് പേജിന്റെ ടൈറ്റിൽ സെറ്റ് ചെയ്യുന്നു
st.set_page_config(page_title="AI Book Recommender", layout="centered")
st.title("📚 AI Book Recommendation System")
st.write("നിങ്ങൾക്കിഷ്ടമുള്ള ഒരു പുസ്തകത്തിന്റെ പേര് നൽകൂ, സമാനമായ മറ്റ് പുസ്തകങ്ങൾ AI കണ്ടെത്തി തരും!")

# 2. ഡാറ്റ ലോഡ് ചെയ്യുകയും മോഡൽ ട്രെയിൻ ചെയ്യുകയും ചെയ്യുന്നു (Caching ഉപയോഗിച്ച് വേഗത്തിലാക്കുന്നു)
@st.cache_data
def load_data_and_model():
    df = pd.read_csv('cleaned_books.csv')
    df['content_mix'] = df['authors'].fillna('') + " " + df['title'].fillna('')
    
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['content_mix'])
    
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(df.index, index=df['title'].str.lower()).drop_duplicates()
    return df, cosine_sim, indices

df_books, cosine_sim, indices = load_data_and_model()

# 3. യൂസറിൽ നിന്നും പുസ്തകത്തിന്റെ പേര് വാങ്ങാനുള്ള സെർച്ച് ബോക്സ്
book_list = df_books['title'].values
selected_book = st.selectbox("ഏതെങ്കിലും ഒരു പുസ്തകം തിരഞ്ഞെടുക്കുക അല്ലെങ്കിൽ ടൈപ്പ് ചെയ്യുക:", book_list)

# 4. റെക്കമെൻഡേഷൻ ഫങ്ക്ഷൻ
def get_recommendations(book_title):
    title_lower = book_title.lower()
    if title_lower not in indices:
        return None
    idx = indices[title_lower]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]
    book_indices = [i[0] for i in sim_scores]
    return df_books[['title', 'authors', 'average_rating']].iloc[book_indices]

# 5. ബട്ടൺ ക്ലിക്ക് ചെയ്യുമ്പോൾ റിസൾട്ട് കാണിക്കുന്നു
if st.button("Recommend Books ✨"):
    with st.spinner('AI ആലോചിച്ചു കൊണ്ടിരിക്കുകയാണ്...'):
        recommendations = get_recommendations(selected_book)
        
        if recommendations is not None:
            st.success("നിങ്ങൾക്കായി കണ്ടെത്തിയ Top 5 പുസ്തകങ്ങൾ താഴെ നൽകുന്നു:")
            st.dataframe(recommendations.reset_index(drop=True), use_container_width=True)
        else:
            st.error("Sorry, ആ പുസ്തകം കണ്ടെത്താൻ കഴിഞ്ഞില്ല.")
