import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Set page configuration
st.set_page_config(
    page_title="Flood Risk Predictor",
    page_icon="🌊",
    layout="wide"
)

# Simple CSS to remove number input spinners only
st.markdown("""
<style>
input::-webkit-outer-spin-button,
input::-webkit-inner-spin-button {
    -webkit-appearance: none;
    margin: 0;
}
input[type=number] {
    -moz-appearance: textfield;
}
</style>
""", unsafe_allow_html=True)

# Load model components
@st.cache_resource
def load_model_components():
    try:
        scaler = joblib.load('scaler.pkl')
        accuracies = joblib.load('model_accuracies.pkl')
        model = joblib.load('Random_Forest_model.pkl')
        return scaler, accuracies, model, None
    except FileNotFoundError as e:
        error_msg = f"Model file not found: {str(e)}"
        return None, None, None, error_msg
    except Exception as e:
        error_msg = f"Error loading model: {str(e)}"
        return None, None, None, error_msg

# Load models
scaler, accuracies, rf_model, error = load_model_components()

# Check for loading errors
if error:
    st.error(f"⚠️ {error}")
    st.info("Please ensure the following files are in the same directory:")
    st.code("• scaler.pkl\n• model_accuracies.pkl\n• Random_Forest_model.pkl")
    st.stop()

# Header
st.title("🌊 Flood Risk Predictor")
st.write("Advanced Random Forest Model for Flood Risk Assessment")

# Input fields
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🌍 Geographic Data")
    latitude = st.number_input(
        "Latitude", 
        min_value=-90.0, 
        max_value=90.0, 
        value=0.0, 
        step=0.01,
        key="lat"
    )
    longitude = st.number_input(
        "Longitude", 
        min_value=-180.0, 
        max_value=180.0, 
        value=0.0, 
        step=0.01,
        key="lon"
    )
    elevation_m = st.number_input(
        "Elevation (m)", 
        min_value=-500, 
        max_value=8000, 
        value=100,
        key="elev"
    )
    dem_source = st.selectbox(
        "DEM Source", 
        options=[0, 1, 2, 3],
        format_func=lambda x: ["SRTM", "ASTER", "NED", "LIDAR"][x],
        key="dem"
    )

with col2:
    st.subheader("🏞️ Land & Soil Data")
    land_use = st.selectbox(
        "Land Use", 
        options=[0, 1, 2, 3, 4],
        format_func=lambda x: ["Urban", "Agricultural", "Forest", "Water", "Barren"][x],
        key="land"
    )
    soil_group = st.selectbox(
        "Soil Group", 
        options=[0, 1, 2, 3],
        format_func=lambda x: ["Group A", "Group B", "Group C", "Group D"][x],
        key="soil"
    )
    drainage_density = st.number_input(
        "Drainage Density (km/km²)", 
        min_value=0.0, 
        max_value=20.0,
        value=2.0, 
        step=0.1,
        key="drain"
    )

with col3:
    st.subheader("🌧️ Infrastructure & Weather")
    storm_drain_proximity = st.number_input(
        "Storm Drain Proximity (m)", 
        min_value=0, 
        max_value=5000, 
        value=500,
        key="prox"
    )
    storm_drain_type = st.selectbox(
        "Storm Drain Type", 
        options=[0, 1, 2],
        format_func=lambda x: ["None", "Open", "Closed"][x],
        key="drain_type"
    )
    rainfall_source = st.selectbox(
        "Rainfall Source", 
        options=[0, 1, 2],
        format_func=lambda x: ["Gauge", "Radar", "Satellite"][x],
        key="rain_src"
    )
    rainfall_intensity = st.number_input(
        "Rainfall Intensity (mm/hr)", 
        min_value=0.0,
        max_value=200.0, 
        value=10.0, 
        step=0.5,
        key="rain_int"
    )
    return_period = st.selectbox(
        "Return Period (years)", 
        options=[2, 5, 10, 25, 50, 100],
        key="period"
    )

# Prediction button
st.markdown("---")
if st.button("🔮 Predict Flood Risk", use_container_width=True):
    try:
        # Prepare input array
        input_data = np.array([[
            latitude, longitude, elevation_m, dem_source, land_use, soil_group,
            drainage_density, storm_drain_proximity, storm_drain_type,
            rainfall_source, rainfall_intensity, return_period
        ]])
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = rf_model.predict(input_scaled)[0]
        prediction_proba = rf_model.predict_proba(input_scaled)[0]
        
        # Get model accuracy
        rf_accuracy = accuracies.get('Random Forest', 0.0)
        
        # Format accuracy properly
        if isinstance(rf_accuracy, (int, float)):
            accuracy_display = f"{rf_accuracy:.3f}"
        else:
            accuracy_display = str(rf_accuracy)
        
        # Determine risk level
        risk_label = "High Risk" if prediction == 1 else "Low Risk"
        risk_emoji = "⚠️" if prediction == 1 else "✅"
        confidence = prediction_proba[1] if prediction == 1 else prediction_proba[0]
        
        # Display results
        st.subheader(f"{risk_emoji} Prediction Result")
        
        # Create result container with color
        if prediction == 1:
            st.error(f"**{risk_label}**")
        else:
            st.success(f"**{risk_label}**")
        
        # Show metrics
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Confidence", f"{confidence:.1%}")
        with col_b:
            st.metric("Model Accuracy", accuracy_display)
        
        # Probability breakdown
        st.subheader("📈 Probability Breakdown")
        prob_col1, prob_col2 = st.columns(2)
        
        with prob_col1:
            st.metric("Low Risk Probability", f"{prediction_proba[0]:.1%}")
        
        with prob_col2:
            st.metric("High Risk Probability", f"{prediction_proba[1]:.1%}")
    
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")

# Input Summary
with st.expander("📋 Input Summary"):
    input_summary = pd.DataFrame({
        'Parameter': [
            'Latitude', 'Longitude', 'Elevation (m)', 'DEM Source',
            'Land Use', 'Soil Group', 'Drainage Density (km/km²)',
            'Storm Drain Proximity (m)', 'Storm Drain Type',
            'Rainfall Source', 'Rainfall Intensity (mm/hr)',
            'Return Period (years)'
        ],
        'Value': [
            f"{latitude:.2f}", f"{longitude:.2f}", elevation_m,
            ["SRTM", "ASTER", "NED", "LIDAR"][dem_source],
            ["Urban", "Agricultural", "Forest", "Water", "Barren"][land_use],
            ["Group A", "Group B", "Group C", "Group D"][soil_group],
            f"{drainage_density:.1f}", storm_drain_proximity,
            ["None", "Open", "Closed"][storm_drain_type],
            ["Gauge", "Radar", "Satellite"][rainfall_source],
            f"{rainfall_intensity:.1f}", return_period
        ]
    })
    st.dataframe(input_summary, use_container_width=True)

# Sidebar
st.sidebar.title("🌊 Model Information")
st.sidebar.info("**Random Forest Classifier** - Uses ensemble learning for robust flood risk prediction")

st.sidebar.subheader("Risk Factors")
st.sidebar.write("• Geographic location")
st.sidebar.write("• Land use and soil type")
st.sidebar.write("• Rainfall patterns")
st.sidebar.write("• Drainage infrastructure")

st.sidebar.subheader("Risk Categories")
st.sidebar.write("**✅ Low Risk:** Minimal flood probability")
st.sidebar.write("**⚠️ High Risk:** Elevated flood probability")

# Footer
st.markdown("---")
st.write("🔬 Powered by Random Forest ML Algorithm | ⚠️ For informational purposes only")
