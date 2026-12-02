
import streamlit as st
import pandas as pd
import joblib

import json
import re
from datetime import datetime
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity

MODEL_FILE = Path(__file__).with_name("model.pkl")
PROFILES_FILE = Path(__file__).with_name("profiles.json")
HISTORY_FILE = Path(__file__).with_name("learning_history.json")

if not MODEL_FILE.exists():
    st.error("Model not found! Please run student.ipynb first.")
    st.stop()

model_data = joblib.load(MODEL_FILE)

data = model_data["data"]
tfidf = model_data["tfidf"]
features = model_data["features"]
knn = model_data["knn"]
valid_course_mask = (
    data["course_title"].notna()
    & data["course_title"].astype(str).str.strip().ne("")
)
course_data = data.loc[valid_course_mask]


def load_json(path, default):
    if not path.exists():
        return default
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return default


def save_json(path, value):
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)


def extract_profile_terms(text, known_terms):
    normalized_text = str(text).lower()
    return [
        term for term in known_terms
        if re.search(rf"\b{re.escape(term)}\b", normalized_text)
    ]


def get_known_terms(course_data):
    terms = set()
    for column in ("skills", "category", "career_path"):
        if column not in course_data.columns:
            continue
        for value in course_data[column].dropna().astype(str):
            terms.update(
                item.strip().lower()
                for item in re.split(r"[,/|]", value)
                if item.strip()
            )
    return sorted(terms, key=len, reverse=True)


def profile_search_text(profile, known_terms):
    raw_text = " ".join(
        str(profile.get(field, ""))
        for field in ("skills", "interests", "career_goal", "level")
    )
    extracted_terms = extract_profile_terms(raw_text, known_terms)
    return " ".join(dict.fromkeys([raw_text.lower(), *extracted_terms]))


def record_learning_event(history, profile_name, course_title, event):
    history.append(
        {
            "profile": profile_name,
            "course_title": course_title,
            "event": event,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
    )
    return history


known_terms = get_known_terms(data)
profiles = load_json(PROFILES_FILE, {})
learning_history = load_json(HISTORY_FILE, [])


st.set_page_config(
    page_title="CourseFinder | Personalized Learning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #18212f;
        --muted: #68738a;
        --brand: #6c63ff;
        --brand-dark: #5048d8;
        --surface: #ffffff;
        --line: #e8ebf2;
        --soft: #f7f8fc;
    }

    html, body, [class*="css"] {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        background: #fbfcff;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        letter-spacing: -0.02em;
    }

    h1 { font-size: clamp(2rem, 4vw, 3.1rem) !important; font-weight: 800 !important; }
    h2 { font-size: 1.65rem !important; font-weight: 800 !important; }
    h3 { font-size: 1.12rem !important; font-weight: 800 !important; }

    .main .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 4rem;
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
        padding-top: .5rem;
    }
    [data-testid="stSidebar"] * { color: #3e4960; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 12px;
        padding: .2rem .5rem;
        transition: .2s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #f2f1ff;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
        margin: .15rem 0;
    }

    .eyebrow {
        color: var(--brand);
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
        font-size: .75rem;
        margin-bottom: .4rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 88% 20%, rgba(108,99,255,.16), transparent 18rem),
            linear-gradient(125deg, #f4f3ff 0%, #fafaff 60%, #edf9f7 100%);
        border: 1px solid #e5e4fa;
        border-radius: 28px;
        padding: 2.6rem 3rem;
        margin: .5rem 0 1.5rem;
    }
    .hero h1 { max-width: 760px; margin-bottom: .7rem; }
    .hero p { color: var(--muted); font-size: 1.08rem; max-width: 650px; line-height: 1.7; }
    .hero-accent {
        display: inline-block;
        color: var(--brand-dark);
        background: #e9e7ff;
        border-radius: 999px;
        padding: .32rem .75rem;
        margin-bottom: 1rem;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: .04em;
    }
    .section-label {
        color: var(--muted);
        font-size: .8rem;
        font-weight: 800;
        letter-spacing: .10em;
        text-transform: uppercase;
        margin: 1.5rem 0 .7rem;
    }
    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 8px 24px rgba(23, 32, 51, .045);
    }
    div[data-testid="stMetric"] label { color: var(--muted); }
    .course-meta {
        color: var(--muted);
        font-size: .88rem;
        margin: .2rem 0 .8rem;
    }
    .badge {
        display: inline-block;
        background: #f1f0ff;
        color: #554ed1;
        border-radius: 999px;
        padding: .28rem .65rem;
        font-size: .76rem;
        font-weight: 800;
        margin: 0 .25rem .35rem 0;
    }
    .tip {
        background: #f8f9fd;
        border-left: 4px solid var(--brand);
        border-radius: 10px;
        color: var(--muted);
        padding: 1rem 1.1rem;
    }
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 11px;
        font-weight: 800;
        border: 0;
        background: var(--brand);
        color: white;
        min-height: 44px;
        padding: 0 1.1rem;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: var(--brand-dark);
        color: white;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border-radius: 10px;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        background: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("## CourseFinder")
st.sidebar.caption("Personalized course recommendations")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Student Profile",
        "Recommendations",
        "Learning History",
        "Course Explorer",
        "About"
    ]
)

if page == "Home":

    st.markdown('<div class="eyebrow">Personalized learning, made simple</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <span class="hero-accent">Your learning, your direction</span>
            <h1>Build skills that move your career forward.</h1>
            <p>Share your interests and career goals. CourseFinder will help you discover courses that match your background and ambitions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Courses", len(course_data))

    col2.metric(
        "Categories",
        course_data["category"].nunique()
    )

    if "rating" in data.columns:
        rating = pd.to_numeric(data["rating"], errors="coerce")
        average_rating = rating.mean()
    else:
        average_rating = 0

    col3.metric(
        "Average Rating",
        round(average_rating, 2) if pd.notna(average_rating) else "N/A"
    )

    st.markdown('<div class="section-label">How it works</div>', unsafe_allow_html=True)
    steps = st.columns(3)
    for column, number, title, copy in zip(
        steps,
        ["01", "02", "03"],
        ["Create your profile", "Explore your matches", "Keep growing"],
        ["Add your skills, interests, and target role.", "Compare courses ranked for your goals.", "Use your shortlist to plan your next step."],
    ):
        with column:
            st.markdown(f"**{number}  {title}**")
            st.caption(copy)

    st.markdown(
        '<div class="tip">Start with <b>Student Profile</b> to unlock recommendations tailored to you.</div>',
        unsafe_allow_html=True,
    )

elif page == "Student Profile":

    st.markdown('<div class="eyebrow">Step 1 of 2</div>', unsafe_allow_html=True)
    st.title("Tell us about yourself")
    st.caption("A few details help us find courses that fit your ambitions.")

    profile_names = sorted(profiles)
    selected_profile = st.selectbox(
        "Load saved profile",
        ["New profile"] + profile_names,
    )
    saved_profile = (
        st.session_state.get("profile", {})
        if selected_profile == "New profile"
        else profiles[selected_profile]
    )

    with st.form("profile_form"):

        name = st.text_input("Student Name", value=saved_profile.get("name", ""))

        skills = st.text_area(
            "Your Skills",
            value=saved_profile.get("skills", ""),
            placeholder="Python, SQL, Pandas"
        )

        interests = st.text_area(
            "Your Interests",
            value=saved_profile.get("interests", ""),
            placeholder="Data Science, AI, ML"
        )

        career_goal = st.text_input(
            "Career Goal",
            value=saved_profile.get("career_goal", ""),
            placeholder="Data Scientist"
        )

        level = st.selectbox(
            "Your Level",
            ["beginner", "intermediate", "advanced"],
            index=["beginner", "intermediate", "advanced"].index(
                saved_profile.get("level", "beginner")
            ),
        )

        submit = st.form_submit_button("Save Profile")

    if submit:

        if not name.strip():
            st.warning("Please enter your name.")

        elif not any([skills.strip(), interests.strip(), career_goal.strip()]):
            st.warning("Please enter at least one skill, interest or career goal.")

        else:

            profile = {
                "name": name,
                "skills": skills,
                "interests": interests,
                "career_goal": career_goal,
                "level": level,
                "extracted_terms": extract_profile_terms(
                    f"{skills} {interests} {career_goal}",
                    known_terms,
                ),
            }
            profiles[name.strip()] = profile
            save_json(PROFILES_FILE, profiles)
            st.session_state["profile"] = profile

            st.success("Profile Saved Successfully!")

elif page == "Recommendations":

    st.markdown('<div class="eyebrow">Step 2 of 2</div>', unsafe_allow_html=True)
    st.title("Your course matches")
    st.caption("Ranked by how closely each course aligns with your profile.")

    if "profile" not in st.session_state:

        st.warning(
            "Please complete your Student Profile first."
        )
    else:
        profile = st.session_state["profile"]

        st.markdown(f"Welcome back, **{profile['name']}**")

        with st.expander("Recommendation settings", expanded=False):
            method = st.selectbox(
                "Recommendation method",
                ["Cosine Similarity", "KNN"]
            )

            top_n = st.slider(
                "Number of recommendations",
                1,
                min(10, len(course_data)),
                min(5, len(course_data))
            )

        if st.button("Find my courses", type="primary"):

            student_vector = tfidf.transform(
                [profile_search_text(profile, known_terms)]
            )

            if method == "Cosine Similarity":

                scores = cosine_similarity(
                    student_vector,
                    features
                ).flatten()
                result = course_data.copy()
                result["match_score"] = scores[valid_course_mask.to_numpy()] * 100

                result = result.sort_values(
                    by="match_score",
                    ascending=False
                ).head(top_n)

            else:
                missing_title_count = int((~valid_course_mask).sum())
                distances, indices = knn.kneighbors(
                    student_vector,
                    n_neighbors=min(top_n + missing_title_count, len(data))
                )

                result = data.iloc[indices[0]].copy()

                result["match_score"] = (
                    1 - distances[0]
                ) * 100
                result = result.loc[valid_course_mask.iloc[indices[0]].to_numpy()].head(top_n)

            st.session_state["recommendations"] = result

        if "recommendations" in st.session_state:

            result = st.session_state["recommendations"]

            st.subheader(f"Top {len(result)} matches for you")

            for rank, (_, row) in enumerate(result.iterrows(), start=1):

                with st.container(border=True):

                    score = float(row["match_score"])
                    title_col, score_col = st.columns([4, 1])
                    title_col.markdown(f"**{rank:02d}  {str(row['course_title']).title()}**")
                    score_col.metric("Match", f"{score:.0f}%")
                    st.markdown(
                        f'<div class="course-meta"><span class="badge">{row["category"] or "General"}</span>'
                        f'<span class="badge">{row["level"]}</span>'
                        f'<span class="badge">{row.get("rating", "N/A")} / 5 rating</span></div>',
                        unsafe_allow_html=True,
                    )
                    if "description" in row.index and pd.notna(row["description"]):
                        st.caption(str(row["description"]))
                    st.write(f"**Skills:** {row['skills']}")
                    st.write(f"**Career path:** {row['career_path']}")
                    if "duration_weeks" in data.columns:
                        st.caption(f"Estimated duration: {row['duration_weeks']} weeks")
                    st.progress(min(max(score / 100, 0), 1))
                    if st.button(
                        "Mark as completed",
                        key=f"complete_{row['course_id']}",
                    ):
                        record_learning_event(
                            learning_history,
                            profile["name"],
                            row["course_title"],
                            "completed",
                        )
                        save_json(HISTORY_FILE, learning_history)
                        st.success("Added to your learning history.")


elif page == "Learning History":

    st.markdown('<div class="eyebrow">Your progress</div>', unsafe_allow_html=True)
    st.title("Learning History")
    profile = st.session_state.get("profile")

    if not profile:
        st.info("Complete your Student Profile to view learning history.")
    else:
        profile_history = [
            item for item in learning_history
            if item.get("profile") == profile["name"]
        ]
        if not profile_history:
            st.info("No completed courses yet.")
        else:
            history_frame = pd.DataFrame(profile_history)
            history_frame["course_title"] = (
                history_frame["course_title"]
                .fillna("")
                .astype(str)
                .str.strip()
            )
            history_frame = history_frame[history_frame["course_title"].ne("")].copy()
            if history_frame.empty:
                st.info("No completed courses with a course name are available yet.")
            else:
                history_frame["course_title"] = history_frame["course_title"].str.title()
                st.dataframe(
                    history_frame[["course_title", "event", "timestamp"]].rename(
                        columns={
                            "course_title": "Course",
                            "event": "Status",
                            "timestamp": "Completed on",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                missing_history_count = len(profile_history) - len(history_frame)
                if missing_history_count:
                    st.caption(
                        f"{missing_history_count} history record(s) without a course name were hidden."
                    )

elif page == "Course Explorer":

    st.markdown('<div class="eyebrow">Browse the catalog</div>', unsafe_allow_html=True)
    st.title("Explore courses")
    st.caption("Search the full catalog and narrow it down by what matters to you.")

    categories = sorted(
        data["category"].dropna().unique().tolist()
    )

    search_col, category_col, level_col = st.columns([2, 1, 1])
    search = search_col.text_input("Search courses", placeholder="Try: Python, AI, marketing")
    category = category_col.selectbox("Category", ["All"] + categories)
    levels = sorted(data["level"].dropna().unique().tolist()) if "level" in data.columns else []
    selected_level = level_col.selectbox("Level", ["All"] + levels)

    filtered_data = course_data.copy()
    if category != "All":
        filtered_data = filtered_data[filtered_data["category"] == category]
    if selected_level != "All":
        filtered_data = filtered_data[filtered_data["level"] == selected_level]
    if search.strip():
        search_text = search.strip().lower()
        searchable = filtered_data.fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        filtered_data = filtered_data[searchable.str.contains(search_text, regex=False)]

    st.markdown(f"**{len(filtered_data)} courses found**")

    st.dataframe(
        filtered_data,
        use_container_width=True,
        hide_index=True
    )

elif page == "About":

    st.markdown('<div class="eyebrow">Behind the recommendations</div>', unsafe_allow_html=True)
    st.title("About CourseFinder")

    st.write(
        "CourseFinder helps students discover relevant courses based on their "
        "skills, interests, experience level, and career objectives."
    )

    tech_col, model_col = st.columns(2)
    with tech_col:
        st.subheader("Built with")
        st.markdown("**Python** Â· **Pandas** Â· **Scikit-learn** Â· **Streamlit** Â· **Joblib**")
    with model_col:
        st.subheader("Recommendation engine")
        st.markdown("**TF-IDF** understands course content, while **Cosine Similarity** and **KNN** rank the closest matches.")

    st.subheader("Project Workflow")
    st.markdown("`Dataset` -> `Preprocessing` -> `TF-IDF` -> `Similarity ranking` -> `Recommendations`")
