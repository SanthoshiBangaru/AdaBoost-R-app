# ==========================================================
# ADABOOST REGRESSOR DASHBOARD
# California Housing Dataset
# ==========================================================

import warnings
warnings.filterwarnings("ignore")
import os
import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="AdaBoost Regressor Dashboard",
    page_icon="📈",
    layout="wide"
)

# ==========================================================
# LOAD CSS
# ==========================================================

try:
    with open("style.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )
except:
    pass

# ==========================================================
# HEADER
# ==========================================================

st.title("🚀 AdaBoost Regressor Dashboard")

st.markdown("""
### Predict California Housing Prices using AdaBoost Regressor

This dashboard demonstrates:

- Exploratory Data Analysis
- Hyperparameter Tuning
- Model Evaluation
- Feature Importance
- Real-Time Predictions
""")

# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data():

    data = fetch_california_housing()

    df = pd.DataFrame(
        data.data,
        columns=data.feature_names
    )

    df["Target"] = data.target

    return df


df = load_data()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("⚙ Model Settings")

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2,
    0.05
)

random_state = st.sidebar.slider(
    "Random State",
    1,
    100,
    42
)

# ==========================================================
# DATA OVERVIEW
# ==========================================================

st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Rows",
        df.shape[0]
    )

with col2:
    st.metric(
        "Columns",
        df.shape[1]
    )

with col3:
    st.metric(
        "Missing Values",
        df.isnull().sum().sum()
    )

st.dataframe(df.head())

# ==========================================================
# EDA
# ==========================================================

st.header("📈 Exploratory Data Analysis")

tab1, tab2, tab3 = st.tabs(
    [
        "Target Distribution",
        "Correlation",
        "Scatter Analysis"
    ]
)

with tab1:

    fig = px.histogram(
        df,
        x="Target",
        nbins=40,
        title="House Price Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with tab2:

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    sns.heatmap(
        df.corr(),
        cmap="coolwarm",
        annot=False,
        ax=ax
    )

    st.pyplot(fig)

with tab3:

    feature = st.selectbox(
        "Select Feature",
        df.columns[:-1]
    )

    fig = px.scatter(
        df,
        x=feature,
        y="Target",
        title=f"{feature} vs Target"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==========================================================
# SPLIT DATA
# ==========================================================

X = df.drop("Target", axis=1)
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state
)

# ==========================================================
# PARAMETER TUNING
# ==========================================================

st.header("🎯 Hyperparameter Tuning")

run_tuning = st.checkbox(
    "Run Grid Search Optimization"
)

if run_tuning:

    with st.spinner(
        "Finding Best Parameters..."
    ):

        param_grid = {
            "n_estimators": [50, 100, 150],
            "learning_rate": [0.01, 0.1, 1.0]
        }

        base_model = AdaBoostRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=4
            ),
            random_state=random_state
        )

        grid = GridSearchCV(
            base_model,
            param_grid,
            cv=3,
            scoring="r2",
            n_jobs=-1
        )

        grid.fit(
            X_train,
            y_train
        )

        best_model = grid.best_estimator_

        st.success(
            f"Best Parameters: {grid.best_params_}"
        )

else:

    best_model = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(
            max_depth=4
        ),
        n_estimators=100,
        learning_rate=0.1,
        random_state=random_state
    )

    best_model.fit(
        X_train,
        y_train
    )

# ==========================================================
# PREDICTIONS
# ==========================================================

y_pred = best_model.predict(X_test)

# ==========================================================
# METRICS
# ==========================================================

st.header("📊 Model Performance")

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "R² Score",
    round(r2, 4)
)

c2.metric(
    "MAE",
    round(mae, 4)
)

c3.metric(
    "RMSE",
    round(rmse, 4)
)

# ==========================================================
# ACTUAL VS PREDICTED
# ==========================================================

st.header("📉 Actual vs Predicted")

comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

fig = px.scatter(
    comparison,
    x="Actual",
    y="Predicted",
    trendline="ols"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================================
# RESIDUAL ANALYSIS
# ==========================================================

st.header("📌 Residual Analysis")

residuals = y_test - y_pred

fig = px.histogram(
    residuals,
    nbins=40,
    title="Residual Distribution"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

st.header("🔥 Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================================
# MODEL INSIGHTS
# ==========================================================

st.header("💡 Model Insights")

top_feature = importance.iloc[0]["Feature"]

st.info(
    f"""
    Most Influential Feature:
    {top_feature}

    AdaBoost combines multiple weak
    Decision Trees to improve prediction
    accuracy and reduce bias.
    """
)

# ==========================================================
# CUSTOM PREDICTION
# ==========================================================

st.header("🏠 Predict House Value")

user_inputs = {}

cols = st.columns(4)

for i, feature in enumerate(X.columns):

    with cols[i % 4]:

        user_inputs[feature] = st.number_input(
            feature,
            value=float(
                X[feature].mean()
            )
        )

input_df = pd.DataFrame(
    [user_inputs]
)

if st.button("Predict Price"):

    prediction = best_model.predict(
        input_df
    )[0]

    st.markdown(
        f"""
        <div class='prediction-box'>
        Predicted House Value:
        ${prediction*100000:,.0f}
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================================
# DOWNLOAD RESULTS
# ==========================================================

st.header("⬇ Save & Download Results")

os.makedirs("data", exist_ok=True)

output_file = "data/adaboost_predictions.csv"

comparison.to_csv(

    output_file,

    index=False

)

st.success(

    f"Predictions saved successfully to:\n{output_file}"

)

# Download button

with open(output_file, "rb") as file:

    st.download_button(

        label="Download Predictions CSV",

        data=file,

        file_name="adaboost_predictions.csv",

        mime="text/csv"

    )

st.success("Dashboard Loaded Successfully ✅")