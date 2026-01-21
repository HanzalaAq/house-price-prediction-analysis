import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="House Price Dashboard", page_icon="🏠")

st.title("House Price Dashboard")
st.write("Simple dashboard to explore house prices and predict new prices")
st.markdown("---")

@st.cache_data
def load_data():
    """Load the cleaned data"""
    df = pd.read_csv('house_price_sample.csv')
    
    def clean_area(text):
        if pd.isna(text):
            return None
        numbers = ''.join(c for c in str(text) if c.isdigit() or c == '.')
        return float(numbers) if numbers else None
    
    def clean_number(text):
        if pd.isna(text):
            return 0
        numbers = ''.join(c for c in str(text) if c.isdigit())
        return int(numbers) if numbers else 0
    
    df['Area'] = df['Carpet Area'].apply(clean_area)
    df['Bathrooms'] = df['Bathroom'].apply(clean_number)
    df['Balconies'] = df['Balcony'].apply(clean_number)
    
    df = df[
        (df['Price (in rupees)'] > 500) &      
        (df['Price (in rupees)'] < 50000) &   
        (df['Area'] > 100) &
        (df['Area'] < 5000)
    ].copy()
    df['Price_Lakhs'] = df['Price (in rupees)'] / 100
    
    return df

@st.cache_resource
def train_model(df):
    """Train the ML model"""
    # Get top 20 most common locations
    top_locations = df['location'].value_counts().head(20).index.tolist()
    
    # Filter data to only include top locations
    df_filtered = df[df['location'].isin(top_locations)].copy()
    
    # Encode location as numbers (Label Encoding)
    location_mapping = {loc: idx for idx, loc in enumerate(top_locations)}
    df_filtered['location_encoded'] = df_filtered['location'].map(location_mapping)
    
    # Prepare data for ML
    # Features: Area, Bathrooms, Balconies, Location
    X = df_filtered[['Area', 'Bathrooms', 'Balconies', 'location_encoded']]
    y = df_filtered['Price_Lakhs']
    
    # Split into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train the Random Forest model (better than Linear Regression!)
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    # Test the model
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    return model, r2, mae, top_locations, location_mapping

# Load the data and train model
df = load_data()
model, r2_score_value, mae_value, top_locations, location_mapping = train_model(df)

st.success(f"Loaded {len(df)} houses | Model Accuracy: {r2_score_value*100:.1f}%")


st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page:",
    ["📊 Data Summary", "📈 Graphs", "🔮 Price Prediction"]
)

if page == "Data Summary":
    st.header("Data Summary")
    
    # Show key numbers
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Houses", f"{len(df):,}")
    
    with col2:
        avg_price = df['Price_Lakhs'].mean()
        st.metric("Average Price", f"₹{avg_price:.1f} L")
    
    with col3:
        avg_area = df['Area'].mean()
        st.metric("Average Area", f"{avg_area:.0f} sqft")
    
    with col4:
        st.metric("Model Accuracy", f"{r2_score_value*100:.1f}%")
    
    st.markdown("---")
    

    st.subheader("Machine Learning Model Info")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Type:** Random Forest Regressor")
        st.write("**Features Used:** Area, Bathrooms, Balconies, Location")
        st.write(f"**R² Score:** {r2_score_value:.3f} ({r2_score_value*100:.1f}%)")
    
    with col2:
        st.write("**Training Data:** 80% of dataset")
        st.write("**Testing Data:** 20% of dataset")
        st.write(f"**Mean Error:** ₹{mae_value:.2f} Lakhs")
    
    st.info("R² Score shows how well the model predicts. Higher is better! (0-100%)")
    
    st.markdown("---")
    
    # Show some data
    st.subheader("Sample Data")
    st.write("First 10 houses in our dataset:")
    st.dataframe(df[['Price_Lakhs', 'Area', 'location', 'Bathrooms', 'Balconies']].head(10))
    
    st.markdown("---")
    
    st.subheader("Basic Statistics")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Price Statistics (in Lakhs)**")
        st.write(f"Minimum: ₹{df['Price_Lakhs'].min():.1f}")
        st.write(f"Maximum: ₹{df['Price_Lakhs'].max():.1f}")
        st.write(f"Average: ₹{df['Price_Lakhs'].mean():.1f}")
    
    with col2:
        st.write("**Area Statistics (sqft)**")
        st.write(f"Minimum: {df['Area'].min():.0f}")
        st.write(f"Maximum: {df['Area'].max():.0f}")
        st.write(f"Average: {df['Area'].mean():.0f}")

elif page == " Graphs":
    st.header("Visualizations")
    
    # Graph 1: Price Distribution
    st.subheader("1.Price Distribution")
    st.write("How many houses at each price range?")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df['Price_Lakhs'], bins=30, color='skyblue', edgecolor='black')
    ax.set_xlabel('Price (Lakhs)')
    ax.set_ylabel('Number of Houses')
    ax.set_title('Price Distribution')
    ax.grid(axis='y', alpha=0.3)
    st.pyplot(fig)
    
    st.markdown("---")
    
    # Graph 2: Area Distribution
    st.subheader("2.Area Distribution")
    st.write("How many houses at each size?")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df['Area'], bins=30, color='lightgreen', edgecolor='black')
    ax.set_xlabel('Area (sqft)')
    ax.set_ylabel('Number of Houses')
    ax.set_title('Area Distribution')
    ax.grid(axis='y', alpha=0.3)
    st.pyplot(fig)
    
    st.markdown("---")
    
    # Graph 3: Price vs Area
    st.subheader("3.Price vs Area")
    st.write("Do bigger houses cost more?")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(df['Area'], df['Price_Lakhs'], alpha=0.5, color='blue', s=10)
    ax.set_xlabel('Area (sqft)')
    ax.set_ylabel('Price (Lakhs)')
    ax.set_title('Price vs Area')
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    
    st.markdown("---")
    
    # Graph 4: Price by Bathrooms
    st.subheader("4.Average Price by Bathrooms")
    st.write("How does number of bathrooms affect price?")
    
    bathroom_avg = df.groupby('Bathrooms')['Price_Lakhs'].mean()
    bathroom_avg = bathroom_avg[bathroom_avg.index <= 5]
    
    fig, ax = plt.subplots(figsize=(8, 4))
    bathroom_avg.plot(kind='bar', ax=ax, color='coral', edgecolor='black')
    ax.set_xlabel('Number of Bathrooms')
    ax.set_ylabel('Average Price (Lakhs)')
    ax.set_title('Average Price by Bathrooms')
    ax.set_xticklabels(bathroom_avg.index, rotation=0)
    ax.grid(axis='y', alpha=0.3)
    st.pyplot(fig)

elif page == "🔮 Price Prediction":
    st.header("Predict House Price")
    st.write("Enter house details to get an AI-powered price prediction")
    
    st.info("Using Random Forest ML Algorithm trained on 14,000+ houses")
    
    st.markdown("---")
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        area = st.number_input(
            "Enter Carpet Area (sqft)",
            min_value=100,
            max_value=5000,
            value=1000,
            step=100
        )
        
        bathrooms = st.selectbox(
            "Number of Bathrooms",
            [1, 2, 3, 4, 5],
            index=1
        )
    
    with col2:
        balconies = st.selectbox(
            "Number of Balconies",
            [0, 1, 2, 3],
            index=1
        )
        
        location = st.selectbox(
            "Location",
            top_locations
        )
    
    st.markdown("---")
    
    # Predict button
    if st.button("🔮 Predict Price", type="primary"):
        
        # Encode the location
        location_code = location_mapping.get(location, 0)
        
        # Use ML model to predict
        input_data = [[area, bathrooms, balconies, location_code]]
        predicted_lakhs = model.predict(input_data)[0]
        predicted_price = predicted_lakhs * 100000  # Convert to rupees
        
        # Show result
        st.success("✅ Price Predicted by AI Model!")
        
        # Display in big boxes
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Predicted Price",
                f"₹{predicted_lakhs:.2f} L"
            )
        
        with col2:
            st.metric(
                "In Rupees",
                f"₹{predicted_price:,.0f}"
            )
        
        with col3:
            price_per_sqft = predicted_price / area
            st.metric(
                "Price per Sqft",
                f"₹{price_per_sqft:,.0f}"
            )
        
        st.markdown("---")
        
        # Show comparison
        st.subheader("📊 Market Comparison")
        market_avg = df['Price_Lakhs'].mean()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Your Property Details:**")
            st.write(f"- Area: {area} sqft")
            st.write(f"- Bathrooms: {bathrooms}")
            st.write(f"- Balconies: {balconies}")
            st.write(f"- Location: {location}")
            st.write(f"- **Predicted: ₹{predicted_lakhs:.2f} Lakhs**")
        
        with col2:
            st.write("**Market Statistics:**")
            st.write(f"- Market Average: ₹{market_avg:.2f} Lakhs")
            diff = predicted_lakhs - market_avg
            diff_percent = (diff / market_avg) * 100
            
            if diff > 0:
                st.write(f"- Your property: **₹{diff:.2f} L above average**")
                st.write(f"- That's **{diff_percent:.1f}% higher**")
            else:
                st.write(f"- Your property: **₹{abs(diff):.2f} L below average**")
                st.write(f"- That's **{abs(diff_percent):.1f}% lower**")
        
        # Confidence info
        st.markdown("---")
        st.info(f"**Model Confidence:** This prediction is based on {len(df):,} houses with {r2_score_value*100:.1f}% accuracy. Average prediction error is ±₹{mae_value:.2f} Lakhs.")


st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>House Price Dashboard | Made by Wania, Mubarra, Anoosha and Tasbiha</p>
    </div>
""", unsafe_allow_html=True)