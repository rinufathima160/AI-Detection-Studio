
import streamlit as st

st.set_page_config(
    page_title="AI Detection Studio",
    page_icon="🤖",
    layout="wide"
)

# ---------------- MODULE DATA ----------------

modules = {
    "Home": "Welcome to AI Detection Studio. Select a machine learning module to get started.",
    "Age & Gender Detection": "Estimate age and gender from facial images.",
    "Long Hair Identification": "Identify long and short hair categories.",
    "Senior Citizen Detection": "Detect multiple people and identify senior citizens.",
    "Voice Age & Emotion": "Analyse male voice age and emotion.",
    "Sign Language Detection": "Recognise selected sign language gestures.",
    "Car Colour Detection": "Detect vehicles and identify car colours.",
    "Nationality Detection": "Explore nationality-related user-provided information."
}
if "selected_module" not in st.session_state:
    st.session_state.selected_module = "Home"


def navigate_to(page):
    st.session_state.selected_module = page
    st.rerun()


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* General */

#MainMenu, footer, header {
    visibility: hidden;
}

.stApp {
    background: #f4f5fa;
}

.block-container {
    padding: 1.2rem 2rem 2rem 2rem;
    max-width: 1600px;
}
/* Apply styling only to detection cards */

[data-testid="stVerticalBlockBorderWrapper"]:has(.card-title) {
    background: #ffffff;
    border: 1px solid #e8e8f0;
    border-radius: 16px;
    padding: 12px;
    box-shadow: 0 4px 14px rgba(35, 35, 70, 0.04);
}

.card-title {
    color: #34324f;
    font-size: 17px;
    font-weight: 750;
    margin-bottom: 10px;
}

.card-description {
    color: #858498;
    font-size: 13px;
    min-height: 42px;
    line-height: 1.6;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e8e8ef;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.5rem 1rem;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #6957d5;
    padding: 8px 10px 25px 10px;
}

.brand span {
    color: #27263b;
}

.sidebar-caption {
    color: #9695a7;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 18px 10px 8px 10px;
}

/* Sidebar buttons */

[data-testid="stSidebar"] div.stButton {
    margin-bottom: 5px;
}

[data-testid="stSidebar"] div.stButton > button {
    width: 100%;
    background: transparent;
    color: #626174;
    border: none;
    border-radius: 10px;
    text-align: left;
    padding: 12px 14px;
    font-size: 13px;
    font-weight: 550;
    box-shadow: none;
    transition: background 0.2s;
}

[data-testid="stSidebar"] div.stButton > button:hover {
    background: #f0eff8;
    color: #5d4bb7;
    border: none;
}

/* Active sidebar item */

[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background: #242329;
    color: white;
    border: none;
}

[data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {
    background: #383640;
    color: white;
}

/* Header */

.top-header {
    background: white;
    border: 1px solid #e9e9f0;
    border-radius: 15px;
    padding: 12px 18px;
    margin-bottom: 28px;
}

.profile-text {
    color: #45445a;
    font-size: 13px;
    font-weight: 650;
    text-align: center;
    white-space: nowrap;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 42px;
    width: 100%;
}

/* Welcome section */

.welcome-title {
    color: #29283d;
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 4px;
}

.welcome-subtitle {
    color: #858498;
    font-size: 13px;
}

/* Hero */

.hero {
    background: linear-gradient(110deg, #dceaff, #e9e2ff);
    padding: 30px;
    border-radius: 19px;
    margin-top: 22px;
    margin-bottom: 30px;
}

.hero h2 {
    color: #35305e;
    font-size: 25px;
    font-weight: 750;
    margin-bottom: 9px;
}

.hero p {
    color: #6e698a;
    font-size: 14px;
    margin-bottom: 0;
}

/* Detection cards */

.card-container {
    background: #ffffff;
    border: 1px solid #e9e9f0;
    border-radius: 17px;
    padding: 22px;
    min-height: 155px;
    margin-bottom: 10px;
    box-shadow: 0 4px 15px rgba(35, 35, 70, 0.035);
}

.card-container h3 {
    color: #34324f;
    font-size: 17px;
    font-weight: 750;
    margin-bottom: 9px;
}

.card-container p {
    color: #858498;
    font-size: 12px;
    line-height: 1.6;
    min-height: 38px;
}

/* Main buttons */

div.stButton > button {
    width: 100%;
    border-radius: 10px;
    font-size: 12px;
    font-weight: 650;
    padding: 10px;
    transition: 0.2s;
}

div.stButton > button[kind="secondary"] {
    background: #f1efff;
    color: #5547a6;
    border: 1px solid #e3dfff;
}

div.stButton > button[kind="secondary"]:hover {
    background: #5547a6;
    color: white;
    border-color: #5547a6;
}

/* Footer */

.footer {
    text-align: center;
    color: #a0a0ae;
    font-size: 11px;
    padding: 35px 0 10px 0;
}

/* Module page */

.page-panel {
    background: white;
    border: 1px solid #e9e9f0;
    border-radius: 17px;
    padding: 25px;
    margin-top: 22px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown(
        '<div class="brand">✦ <span>AI STUDIO</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">MAIN</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "⌂    Dashboard",
        key="nav_home",
        type="primary" if st.session_state.selected_module == "Home" else "secondary"
    ):
        navigate_to("Home")

    st.markdown(
        '<div class="sidebar-caption">DETECTION TOOLS</div>',
        unsafe_allow_html=True
    )

    menu_items = [
        "Age & Gender Detection",
        "Long Hair Identification",
        "Senior Citizen Detection",
        "Voice Age & Emotion",
        "Sign Language Detection",
        "Car Colour Detection",
        "Nationality Detection"
    ]

    for name in menu_items:

        if st.button(
            name,
            key="nav_" + name,
            type="primary" if st.session_state.selected_module == name else "secondary"
        ):
            navigate_to(name)

    st.markdown("---")
    st.caption("AI Detection Studio")
    st.caption("Version 1.0 | 2026")



# ---------------- TOP HEADER ----------------

header_col1, header_col2, header_col3 = st.columns(
    [7, 2, 2],
    gap="medium"
)

with header_col1:
    search = st.text_input(
        "Search",
        placeholder="Search for a detection feature...",
        label_visibility="collapsed"
    )

with header_col2:
    st.markdown(
        '<div class="profile-text">♧ Notifications</div>',
        unsafe_allow_html=True
    )

with header_col3:
    st.markdown(
        '<div class="profile-text">AI Workspace</div>',
        unsafe_allow_html=True
    )



# ---------------- HOME DASHBOARD ----------------

filtered_modules = []
if st.session_state.selected_module == "Home":

    st.markdown(
        '<div class="welcome-title">Hello, Welcome!</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="welcome-subtitle">Your intelligent detection workspace</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h2>One Platform. Multiple AI Solutions.</h2>
        <p>Access your machine learning applications from one integrated workspace.</p>
    </div>
    """, unsafe_allow_html=True)

    # Search filtering


    for name, description in modules.items():

        if (
            search.lower() in name.lower()
            or search.lower() in description.lower()
        ):
            filtered_modules.append((name, description))




# ---------------- DETECTION CARDS ----------------

for start in range(0, len(filtered_modules), 2):

    columns = st.columns(2)

    for col, item in zip(columns, filtered_modules[start:start + 2]):

        name, description = item

        with col:

            with st.container(border=True):

                st.markdown(
                    f'<div class="card-title">{name}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="card-description">{description}</div>',
                    unsafe_allow_html=True
                )

                if st.button(
                    "Open Workspace  →",
                    key="card_" + name
                ):
                    navigate_to(name)



# ---------------- DETECTION PAGE ----------------

else:

    selected_module = st.session_state.selected_module

    if selected_module == "Age & Gender Detection":

        from age_gender import show_age_gender

        show_age_gender()
    elif selected_module == "Senior Citizen Detection":
        from senior_citizen import show_senior_citizen
        show_senior_citizen()

    else:

        st.markdown(
            f'<div class="welcome-title">{selected_module}</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="welcome-subtitle">{modules[selected_module]}</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="page-panel">
            <h3 style="color:#34324f;">Detection Workspace</h3>
            <p style="color:#858498;">
                This workspace is ready for integration with its machine learning model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    if st.button("← Back to Dashboard"):
        navigate_to("Home")