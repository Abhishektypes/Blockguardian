import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
from utils import preprocess_data, predict_with_rl_model, load_rl_model
from cv_train import run_cv

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="BlockGuardian - Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Custom Styling ----------------
st.markdown("""
    <style>
    /* ===== Sidebar Styling ===== */
    [data-testid="stSidebar"] {
        background-color: #1c1f26 !important;
    }

    [data-testid="stSidebar"] div[class*="css"] label {
        color: #e0e0e0 !important;
        font-weight: 600 !important;
    }

    /* ===== Page Background ===== */
    .stApp {
        background-color: #0f1116 !important;
        color: #f5f5f5 !important;
    }

    /* ===== Headers ===== */
    h1, h2, h3, h4 {
        color: #1E88E5 !important;
        margin-bottom: 1rem;
    }

    /* ===== Custom Container Styling ===== */
    .custom-container {
        background-color: #1e1e24 !important;   /* dark tone */
        color: #ffffff !important;              /* readable text */
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        margin-bottom: 20px;
    }

    /* ===== Metrics Styling ===== */
    [data-testid="stMetricValue"] {
        font-size: 24px !important;
        color: #42a5f5 !important;
    }

    /* ===== Links and Lists ===== */
    a, li, p {
        color: #d0d0d0 !important;
        font-size: 16px;
    }

    ul {
        list-style-type: disc;
        margin-left: 20px;
    }

    /* ===== Container Headings ===== */
    .custom-container h3 {
        color: #90caf9 !important;
        margin-bottom: 10px;
    }

    /* ===== Download Buttons ===== */
    div[data-testid="stDownloadButton"] button {
        background-color: #1E88E5 !important;
        color: white !important;
        border-radius: 6px;
        border: none;
        font-weight: 600;
    }

    div[data-testid="stDownloadButton"] button:hover {
        background-color: #1565C0 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.sidebar.markdown("<div class='sidebar-title'>🛡️ BlockGuardian Menu</div>", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigate",
    ["Home", "Predict Fraud", "Explainability", "About"],
    key="main_menu"
)
if page == "Home":
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        # 🛡️ Welcome to BlockGuardian
        ## Advanced Ethereum Fraud Detection Platform
        """)
        
        st.markdown("""
        <div class="custom-container">
        <h3>🎯 What We Do</h3>
        BlockGuardian is a cutting-edge Financial Fraud Analytics Platform powered by:
        
        - 🤖 Advanced Machine Learning
        - 🔄 Reinforcement Learning
        - ⚡ Real-time Transaction Analysis
        - 🔒 Blockchain Security
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="custom-container">
        <h3>🎯 Key Benefits</h3>
        
        - 🔍 **Real-time Fraud Detection**: Instant analysis of suspicious activities
        - 📊 **Advanced Analytics**: Deep insights into transaction patterns
        - 🛡️ **Proactive Protection**: Prevention of potential fraud scenarios
        - 📈 **High Accuracy**: Powered by state-of-the-art ML/RL models
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.image("f.jpg", use_container_width=True)
        
        st.markdown("""
        <div class="custom-container">
        <h3>👥 Perfect For:</h3>
        
        - 🏢 FinTech Companies
        - 🏦 Banking Institutions
        - 💰 Investment Firms
        - 🔐 Security Analysts
        - 🌐 Blockchain Platforms
        </div>
        """, unsafe_allow_html=True)

elif page == "Predict Fraud":
    st.markdown("# 🔍 Financial Fraud Prediction & Analytics")
    
    try:
        df = pd.read_csv("Complete.csv")
        model = load_rl_model("rl_model.pkl")
        processed = preprocess_data(df)
        preds, probs = predict_with_rl_model(model, processed)
        
        df["Prediction"] = preds
        df["Probability"] = probs
        df["Status"] = df["Prediction"].apply(lambda x: "⚠️ FRAUD" if x == 1 else "✅ SAFE")
        
    except Exception as e:
        st.error(f"⚠️ Error: {str(e)}")
        st.stop()

    # Show main statistics
    if "total_ether_sent" in df.columns:
        st.markdown("### 💰 Financial Overview")
        stat_cols = st.columns(2)
        
        with stat_cols[0]:
            avg_sent = df["total_ether_sent"].mean()
            st.metric(
                "Average Ether Sent",
                f"{avg_sent:.2f} ETH"
            )
            
        with stat_cols[1]:
            avg_received = df["total_ether_received"].mean() if "total_ether_received" in df.columns else 0
            st.metric(
                "Average Ether Received",
                f"{avg_received:.2f} ETH"
            )
    
    # Add download button
    st.download_button(
        label="📥 Download Full Results",
        data=df.to_csv(index=False).encode('utf-8'),
        file_name="fraud_detection_results.csv",
        mime="text/csv",
    )

    # Financial Insights with improved visuals
    st.markdown("## 📊 Financial Insights")
    
    insight_cols = st.columns(2)
    
    with insight_cols[0]:
        st.markdown('<div class="custom-container">', unsafe_allow_html=True)
        if "total_ether_sent" in df.columns:
            st.metric(
                "💰 Average Ether Sent",
                f"{df['total_ether_sent'].mean():,.2f} ETH",
                f"{df['total_ether_sent'].std():,.2f} ETH (Std Dev)",
            )
        st.markdown("</div>", unsafe_allow_html=True)
        
    with insight_cols[1]:
        st.markdown('<div class="custom-container">', unsafe_allow_html=True)
        if "total_ether_received" in df.columns:
            st.metric(
                "💰 Average Ether Received",
                f"{df['total_ether_received'].mean():,.2f} ETH",
                f"{df['total_ether_received'].std():,.2f} ETH (Std Dev)",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # Top Accounts
    if "total_ether_sent" in df.columns and "Address" in df.columns:
        st.subheader("🏆 Top 5 Accounts by Total Ether Sent")
        top_accounts = df.sort_values("total_ether_sent", ascending=False).head(5)
        st.dataframe(
            top_accounts[["Address", "total_ether_sent", "Status"]],
            use_container_width=True
        )

    # Analysis Dashboard
    if df is not None and "Status" in df.columns:
        st.markdown("## 📊 Analysis Dashboard")
        
        # Summary metrics in a nice grid
        col1, col2, col3 = st.columns(3)
        counts = df["Status"].value_counts()
        
        # Total Accounts
        with col1:
            st.markdown("""
            <div class="custom-container" style="text-align: center;">
                <h3>📊 Total Accounts</h3>
                <h2 style="color: #1E88E5;">{}</h2>
            </div>
            """.format(len(df)), unsafe_allow_html=True)
        
        # Fraudulent Accounts
        with col2:
            st.markdown("""
            <div class="custom-container" style="text-align: center;">
                <h3>⚠️ Fraudulent</h3>
                <h2 style="color: #ff4444;">{}</h2>
            </div>
            """.format(counts.get('⚠️ FRAUD', 0)), unsafe_allow_html=True)
        
        # Safe Accounts
        with col3:
            st.markdown("""
            <div class="custom-container" style="text-align: center;">
                <h3>✅ Safe</h3>
                <h2 style="color: #00C851;">{}</h2>
            </div>
            """.format(counts.get('✅ SAFE', 0)), unsafe_allow_html=True)

    # Cross-validation (optional run)
    with st.expander("🔁 Run 10-fold Cross-Validation", expanded=False):
        st.write("Run a Stratified 10-fold cross-validation on the current dataset. Results will be saved to `cv_results.csv`.")
        if st.button("Run 10-fold CV"):
            with st.spinner("Running 10-fold CV (this may take a minute)..."):
                try:
                    results = run_cv(csv_path="Complete.csv", n_splits=10, random_state=42, save_results=True)
                    st.success("✅ Cross-validation finished")
                    # Show summary
                    st.markdown("### CV Summary")
                    for metric, vals in results.items():
                        st.write(f"**{metric.capitalize()}** — mean: {vals['mean']:.4f}, std: {vals['std']:.4f}")

                    # Load per-fold results if available
                    try:
                        cv_df = pd.read_csv("cv_results.csv")
                        st.markdown("### Per-fold results")
                        st.dataframe(cv_df, use_container_width=True)

                        # Simple charts
                        if 'fold' in cv_df.columns:
                            plot_df = cv_df.set_index('fold')
                            st.markdown("### CV Charts")
                            st.line_chart(plot_df[['accuracy','f1','precision','recall']])
                    except Exception as e:
                        st.warning(f"Could not load per-fold results: {e}")
                except Exception as e:
                    st.error(f"Error running CV: {e}")

    # Detailed Prediction Results
    st.markdown("## 🔎 Detailed Prediction Results")
    
    if df is not None and all(col in df.columns for col in ["Prediction", "Probability", "Status"]):
        # Add filter options
        st.markdown('<div class="custom-container">', unsafe_allow_html=True)
        filter_status = st.radio(
            "Filter accounts by status:",
            ["All Accounts", "Fraudulent Accounts", "Safe Accounts"],
            horizontal=True
        )
        
        # Filter the dataframe based on selection
        if filter_status == "Fraudulent Accounts":
            filtered_df = df[df["Status"] == "⚠️ FRAUD"].copy()
        elif filter_status == "Safe Accounts":
            filtered_df = df[df["Status"] == "✅ SAFE"].copy()
        else:
            filtered_df = df.copy()
            
        # Show the number of displayed accounts
        st.markdown(f"Showing **{len(filtered_df)}** accounts")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Define display columns
        available_cols = ["Prediction", "Probability", "Status"]
        if "Address" in df.columns:
            available_cols.insert(0, "Address")
        display_cols = [col for col in available_cols if col in filtered_df.columns]

        def color_status(val):
            if val == "⚠️ FRAUD":
                return "background-color: #ffcccc; color: red; font-weight: bold;"
            elif val == "✅ SAFE":
                return "background-color: #d4efdf; color: green; font-weight: bold;"
            return ""

        try:
            # Apply styling to the filtered dataframe
            if "Status" in display_cols and len(filtered_df) > 0:
                styled_table = filtered_df[display_cols].style.applymap(color_status, subset=["Status"])
                st.dataframe(styled_table, use_container_width=True, height=400)
            else:
                st.dataframe(filtered_df[display_cols], use_container_width=True, height=400)

            # Download button
            if len(filtered_df) > 0:
                csv = filtered_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Fraud Detection Results (CSV)",
                    data=csv,
                    file_name="fraud_detection_results.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error displaying data: {str(e)}")

elif page == "Explainability":
    st.header("📊 Explainable AI - SHAP Values")
    try:
        df = pd.read_csv("Complete.csv")
        model = load_rl_model("rl_model.pkl")
        processed = preprocess_data(df)
        explainer = shap.Explainer(model.predict, processed)
        shap_values = explainer(processed[:100])
        
        plt.figure(figsize=(10, 6))
        shap.plots.bar(shap_values, max_display=10, show=False)
        st.pyplot(plt.gcf())
        plt.clf()

        # Additional evaluation visuals: Accuracy pie chart and confusion matrix
        try:
            # Prepare true labels and predictions
            if 'FLAG' in df.columns:
                y_true = df['FLAG'].astype(int).values
            else:
                st.warning("No 'FLAG' column found in dataset — cannot compute accuracy/confusion matrix.")
                y_true = None

            if y_true is not None:
                # Use the same preprocessing pipeline to get features for prediction
                X = preprocess_data(df)
                y_pred = model.predict(X)

                # Accuracy
                acc = accuracy_score(y_true, y_pred)
                st.markdown(f"### Model accuracy: **{acc:.4f}**")

                # Pie chart of correct vs incorrect predictions
                correct = (y_true == y_pred).sum()
                incorrect = (y_true != y_pred).sum()
                fig1, ax1 = plt.subplots(figsize=(4, 4))
                ax1.pie([correct, incorrect], labels=[f'Correct ({correct})', f'Incorrect ({incorrect})'],
                        autopct='%1.1f%%', startangle=90, colors=['#4CAF50', '#FF5252'])
                ax1.set_title('Prediction Accuracy (Correct vs Incorrect)')
                st.pyplot(fig1)
                plt.clf()

                # Confusion matrix (Actual vs Predicted)
                cm = confusion_matrix(y_true, y_pred)
                fig2, ax2 = plt.subplots(figsize=(5, 4))
                im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                ax2.figure.colorbar(im, ax=ax2)
                ax2.set(xticks=[0, 1], yticks=[0, 1],
                        xticklabels=['Pred Safe (0)', 'Pred Fraud (1)'],
                        yticklabels=['True Safe (0)', 'True Fraud (1)'],
                        title='Confusion Matrix',
                        ylabel='True label',
                        xlabel='Predicted label')

                # Loop over data dimensions and create text annotations.
                fmt = 'd'
                thresh = cm.max() / 2.
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax2.text(j, i, format(cm[i, j], fmt),
                                 ha="center", va="center",
                                 color="white" if cm[i, j] > thresh else "black")

                st.pyplot(fig2)
                plt.clf()
        except Exception as e:
            st.warning(f"Could not compute evaluation visuals: {e}")
    except:
        st.error("⚠️ Error loading data or generating SHAP values.")
        st.stop()
elif page == "About":
    st.markdown("""
        <div style='text-align: center; padding: 20px; margin-bottom: 30px;'>
            <h1 style='color: #1E88E5; font-size: 2.5em; margin-bottom: 10px;'>👋 About BlockGuardian</h1>
            <p style='color: #666; font-size: 1.2em;'>Advancing Blockchain Security Through AI Innovation</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Project Details
        st.markdown("""
        <div class="custom-container" style='margin-bottom: 20px;'>
            <h2 style='color: #1E88E5; margin-bottom: 15px;'>🎓 Project Information</h2>
            <ul style='list-style-type: none; padding-left: 0;'>
                <li style='margin-bottom: 15px; padding: 10px; background-color: #f8f9fa; border-radius: 5px;'>
                    <strong style='color: #1565C0;'>👤 Developer</strong><br>
                    Shravani Ravindra Pawar
                </li>
                <li style='margin-bottom: 15px; padding: 10px; background-color: #f8f9fa; border-radius: 5px;'>
                    <strong style='color: #1565C0;'>🏢 Institution</strong><br>
                    K. K. Wagh Institute of Engineering Education and Research, Nashik
                </li>
                <li style='padding: 10px; background-color: #f8f9fa; border-radius: 5px;'>
                    <strong style='color: #1565C0;'>🌟 Project Focus</strong><br>
                    BlockGuardian – Ethereum Fraud Detection using ML + RL
                </li>
            </ul>
        </div>

        <div class="custom-container">
            <h2 style='color: #1E88E5; margin-bottom: 15px;'>🛠️ Technology Stack</h2>
            <div style='display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px;'>
                <div style='padding: 10px; background-color: #f8f9fa; border-radius: 5px; text-align: center;'>
                    <strong style='color: #1565C0;'>🤖 Machine Learning</strong>
                </div>
                <div style='padding: 10px; background-color: #f8f9fa; border-radius: 5px; text-align: center;'>
                    <strong style='color: #1565C0;'>🔄 Reinforcement Learning</strong>
                </div>
                <div style='padding: 10px; background-color: #f8f9fa; border-radius: 5px; text-align: center;'>
                    <strong style='color: #1565C0;'>⚡ Python</strong>
                </div>
                <div style='padding: 10px; background-color: #f8f9fa; border-radius: 5px; text-align: center;'>
                    <strong style='color: #1565C0;'>🔗 Blockchain</strong>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
   