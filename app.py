
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 2. CUSTOM STYLING
# ==================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F8FAFC;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1150px;
    }

    .hero {
        background: linear-gradient(120deg, #312E81, #6366F1);
        padding: 38px;
        border-radius: 18px;
        color: white;
        margin-bottom: 30px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
        margin-bottom: 10px;
    }

    .hero p {
        color: #E0E7FF;
        font-size: 16px;
    }

    .section-title {
        color: #1E293B;
        font-size: 25px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .section-description {
        color: #64748B;
        font-size: 15px;
        margin-bottom: 22px;
    }

    .product-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 22px;
        min-height: 125px;
        margin-bottom: 12px;
    }

    .product-rank {
        color: #6366F1;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .product-name {
        color: #1E293B;
        font-size: 16px;
        font-weight: 600;
    }

    .segment-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        margin-top: 20px;
    }

    .segment-card h2 {
        color: #312E81;
        font-size: 29px;
    }

    div.stButton > button {
        background-color: #4F46E5;
        color: white;
        border-radius: 9px;
        border: none;
        padding: 10px 22px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #3730A3;
        color: white;
    }

    div[data-baseweb="tab-list"] {
        gap: 12px;
    }

    div[data-baseweb="tab"] {
        font-weight: 600;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD MODEL ARTIFACTS
# ==================================================

@st.cache_resource
def load_artifacts():

    kmeans_model = joblib.load(
        BASE_DIR / "kmeans_model.pkl"
    )

    scaler = joblib.load(
        BASE_DIR / "rfm_scaler.pkl"
    )

    cluster_mapping = joblib.load(
        BASE_DIR / "cluster_mapping.pkl"
    )

    product_similarity_df = joblib.load(
        BASE_DIR / "product_similarity_df.pkl"
    )

    return (
        kmeans_model,
        scaler,
        cluster_mapping,
        product_similarity_df
    )


try:
    (
        kmeans_model,
        scaler,
        cluster_mapping,
        product_similarity_df
    ) = load_artifacts()

except Exception as e:
    st.error(
        "We couldn't load the application data. "
        "Please check that all model files are present."
    )
    st.stop()


# ==================================================
# 4. PRODUCT RECOMMENDATION
# ==================================================

def recommend_products(product_name, top_n=5):

    product_matches = {
        str(product).strip().casefold(): product
        for product in product_similarity_df.columns
    }

    search_name = str(product_name).strip().casefold()

    if search_name not in product_matches:
        return None

    actual_name = product_matches[search_name]

    scores = product_similarity_df[actual_name]

    recommendations = (
        scores
        .drop(actual_name)
        .sort_values(ascending=False)
        .head(top_n)
    )

    return recommendations.index.tolist()


# ==================================================
# 5. CUSTOMER SEGMENT PREDICTION
# ==================================================

def predict_customer_segment(recency, frequency, monetary):

    input_data = pd.DataFrame(
        [[recency, frequency, monetary]],
        columns=["Recency", "Frequency", "Monetary"]
    )

    input_log = np.log1p(input_data)

    input_scaled = scaler.transform(input_log)

    cluster = int(kmeans_model.predict(input_scaled)[0])

    return cluster_mapping.get(cluster, "Unknown")


segment_details = {
    "High-Value": {
        "description": (
            "You're one of our most valuable customers! "
            "Enjoy discovering products selected around "
            "your shopping interests."
        ),
        "tip": "Explore new arrivals and exclusive collections."
    },

    "Regular": {
        "description": (
            "You enjoy shopping with us regularly. "
            "Discover more products that match your interests."
        ),
        "tip": "Explore products you may also love."
    },

    "Occasional": {
        "description": (
            "It's great to have you here! Discover products "
            "that might make your next shopping experience special."
        ),
        "tip": "Check out popular products and recommendations."
    },

    "At-Risk": {
        "description": (
            "We'd love to welcome you back! Take a look at "
            "products you might enjoy on your next visit."
        ),
        "tip": "Explore what's new in our collection."
    }
}


# ==================================================
# 6. APPLICATION HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <h1>🛍️ Shopper Spectrum</h1>
    <p>
        Discover products you'll love.
        Find recommendations and explore your shopping profile
        through a simpler shopping experience.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 7. NAVIGATION TABS
# ==================================================

tab1, tab2 = st.tabs([
    "🛒 Discover Products",
    "👤 My Shopping Profile"
])


# ==================================================
# TAB 1: PRODUCT RECOMMENDATIONS
# ==================================================

with tab1:

    st.markdown(
        '<div class="section-title">Find your next favourite</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Choose a product you like and discover five '
        'other products you may enjoy.'
        '</div>',
        unsafe_allow_html=True
    )

    product_list = sorted(
        product_similarity_df.columns.tolist(),
        key=lambda x: str(x).strip().casefold()
    )

    selected_product = st.selectbox(
        "What product are you interested in?",
        options=product_list,
        format_func=lambda x: str(x).strip(),
        index=None,
        placeholder="Search or select a product..."
    )

    if st.button(
        "Find Products For Me",
        use_container_width=True
    ):

        if selected_product is None:

            st.warning("Please select a product first.")

        else:

            recommendations = recommend_products(
                selected_product,
                top_n=5
            )

            if recommendations:

                st.markdown("---")

                st.markdown(
                    '<div class="section-title">'
                    'You might also love these'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "Here are five products selected based on "
                    "similar customer shopping patterns."
                )

                columns = st.columns(2)

                for i, product in enumerate(recommendations):

                    with columns[i % 2]:

                        st.markdown(
                            f"""
                            <div class="product-card">
                                <div class="product-rank">
                                    RECOMMENDATION {i + 1}
                                </div>
                                <div class="product-name">
                                    {str(product).strip()}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

            else:

                st.info(
                    "We couldn't find recommendations "
                    "for this product."
                )


# ==================================================
# TAB 2: CUSTOMER SEGMENTATION
# ==================================================

with tab2:

    st.markdown(
        '<div class="section-title">'
        'Understand your shopping profile'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Enter your shopping activity to discover your '
        'customer profile.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "This feature uses your shopping history to identify "
        "your customer profile. Enter your values below."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        recency = st.number_input(
            "Days since last purchase",
            min_value=0,
            value=30,
            step=1,
            help="How many days have passed since your last purchase?"
        )

    with col2:

        frequency = st.number_input(
            "Number of purchases",
            min_value=1,
            value=5,
            step=1,
            help="Enter the number of distinct invoices."
        )

    with col3:

        monetary = st.number_input(
            "Total spending",
            min_value=0.0,
            value=1000.0,
            step=100.0,
            help="Enter your total spending in the dataset's currency."
        )

    if st.button(
        "Discover My Profile",
        use_container_width=True
    ):

        predicted_segment = predict_customer_segment(
            recency,
            frequency,
            monetary
        )

        details = segment_details.get(
            predicted_segment,
            {
                "description": "Your shopping profile is ready.",
                "tip": ""
            }
        )

        st.markdown(
            f"""
            <div class="segment-card">
                <p style="color:#64748B;">
                    YOUR SHOPPING PROFILE
                </p>
                <h2>{predicted_segment}</h2>
                <p style="color:#475569; font-size:16px;">
                    {details["description"]}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("")

        st.success(details["tip"])


# ==================================================
# 8. FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#94A3B8;
                font-size:13px; padding:12px;">
        Shopper Spectrum · A smarter way to discover products
    </div>
    """,
    unsafe_allow_html=True
)
