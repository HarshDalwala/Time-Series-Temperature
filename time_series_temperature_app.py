import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import pickle
import warnings

from pathlib import Path

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Melbourne Temperature Time Series Analysis",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Melbourne Daily Minimum Temperature")
st.caption("Time Series Analysis and Forecasting")


# ---------------------------------------------------------
# Data Collection
# Keep daily_minimum_temperatures.csv in the same folder
# as this Python file, OR update the full path below.
# ---------------------------------------------------------
base_folder = Path(
    r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 8 - Time series analysis streamlit app - temp\daily_minimum_temperatures.csv"
)

if not base_folder.exists():
    local_folder = Path(__file__).resolve().parent
    possible_files = [
        local_folder / "daily_minimum_temperatures.csv"
    ]

    dataset_path = next(
        (file for file in possible_files if file.exists()),
        None
    )
else:
    dataset_path = base_folder

if dataset_path is None:
    st.error(
        "Dataset file not found. Please check the CSV path or keep "
        "'daily_minimum_temperatures.csv' in the same folder as this Python file."
    )
    st.stop()


@st.cache_data
def load_data(file_path):
    # Python engine handles the extra descriptive footer line in this CSV.
    data = pd.read_csv(
        file_path,
        engine="python",
        skip_blank_lines=True,
        on_bad_lines="skip"
    )

    if data.shape[1] < 2:
        raise ValueError("The CSV must contain a date column and a temperature column.")

    data = data.iloc[:, :2].copy()
    data.columns = ["Date", "Temperature"]

    return data


try:
    df_original = load_data(str(dataset_path))
except Exception as error:
    st.error("Dataset could not be loaded. Please check the CSV file.")
    st.code(str(error))
    st.stop()


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
df = df_original.copy()

# Convert Date into datetime
df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

# Convert temperature values into numeric.
# Values such as ?0.2 become missing values.
df["Temperature"] = pd.to_numeric(
    df["Temperature"],
    errors="coerce"
)

invalid_date_count = int(df["Date"].isna().sum())
invalid_temperature_count = int(df["Temperature"].isna().sum())

# Remove rows where the date is invalid
df.dropna(subset=["Date"], inplace=True)

# Remove duplicate dates and sort chronologically
duplicate_count = int(df.duplicated(subset=["Date"]).sum())
df.drop_duplicates(subset=["Date"], keep="first", inplace=True)
df.sort_values("Date", inplace=True)

# Time-based interpolation for invalid/missing temperature values
df.set_index("Date", inplace=True)
df["Temperature"] = df["Temperature"].interpolate(
    method="time",
    limit_direction="both"
)

df.dropna(subset=["Temperature"], inplace=True)

if df.empty:
    st.error("No valid time series records remain after cleaning.")
    st.stop()

df = df[["Temperature"]].astype(float)


# ---------------------------------------------------------
# Time Series Preparation
# Daily data is resampled to monthly mean temperature.
# Monthly data makes the annual seasonal period = 12.
# ---------------------------------------------------------
daily_series = df["Temperature"].copy()

monthly_series = daily_series.resample("MS").mean()
monthly_series = monthly_series.interpolate(
    method="time",
    limit_direction="both"
)
monthly_series = monthly_series.dropna()

if len(monthly_series) < 36:
    st.error(
        "At least 36 monthly observations are required for this "
        "ARIMA/SARIMA/Holt-Winters workflow."
    )
    st.stop()


# ---------------------------------------------------------
# Sidebar Navigation ONLY
# ---------------------------------------------------------
st.sidebar.header("Navigation")

if "active_section" not in st.session_state:
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Collection", use_container_width=True):
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Cleaning", use_container_width=True):
    st.session_state.active_section = "Data Cleaning"

if st.sidebar.button("Time Series Preparation", use_container_width=True):
    st.session_state.active_section = "Time Series Preparation"

if st.sidebar.button("EDA - Time Series Analysis", use_container_width=True):
    st.session_state.active_section = "EDA"

if st.sidebar.button("Rolling Statistics", use_container_width=True):
    st.session_state.active_section = "Rolling Statistics"

if st.sidebar.button("Stationarity Test - ADF", use_container_width=True):
    st.session_state.active_section = "Stationarity Test"

if st.sidebar.button("Seasonal Decomposition", use_container_width=True):
    st.session_state.active_section = "Seasonal Decomposition"

if st.sidebar.button("ACF and PACF", use_container_width=True):
    st.session_state.active_section = "ACF and PACF"

if st.sidebar.button("Train-Test Split", use_container_width=True):
    st.session_state.active_section = "Train-Test Split"

if st.sidebar.button("Forecast Model Training", use_container_width=True):
    st.session_state.active_section = "Forecast Model Training"

if st.sidebar.button("Best Model", use_container_width=True):
    st.session_state.active_section = "Best Model"

if st.sidebar.button("Future Forecast", use_container_width=True):
    st.session_state.active_section = "Future Forecast"

if st.sidebar.button("Save / Download Model", use_container_width=True):
    st.session_state.active_section = "Save Model"

active_section = st.session_state.active_section


# ---------------------------------------------------------
# Main Screen: Section-specific Settings
# ---------------------------------------------------------
test_months = st.session_state.get("test_months", 12)
forecast_horizon = st.session_state.get("forecast_horizon", 12)

if active_section == "Train-Test Split":
    st.header("Time-Based Train-Test Split Settings")

    test_months = st.slider(
        "Number of Months for Testing",
        min_value=6,
        max_value=min(24, len(monthly_series) // 3),
        value=min(int(test_months), min(24, len(monthly_series) // 3)),
        step=1,
        key="test_months"
    )

elif active_section == "Future Forecast":
    st.header("Future Forecast Settings")

    forecast_horizon = st.slider(
        "Select Future Forecast Horizon (Months)",
        min_value=1,
        max_value=36,
        value=int(forecast_horizon),
        step=1,
        key="forecast_horizon"
    )


# ---------------------------------------------------------
# Train-Test Split
# Do NOT shuffle time series data.
# The final months are used as the test set.
# ---------------------------------------------------------
train_series = monthly_series.iloc[:-int(test_months)]
test_series = monthly_series.iloc[-int(test_months):]

current_training_config = int(test_months)

if (
    "saved_training_config" in st.session_state
    and st.session_state.saved_training_config != current_training_config
):
    for key in [
        "forecast_results",
        "evaluated_models",
        "best_model_full",
        "best_model_name",
        "saved_training_config"
    ]:
        st.session_state.pop(key, None)


# ---------------------------------------------------------
# Forecast Model Functions
# ---------------------------------------------------------
def fit_forecast_model(model_name, series):
    series = series.astype(float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if model_name == "Naive":
            return {
                "model_type": "Naive",
                "last_value": float(series.iloc[-1])
            }

        elif model_name == "Seasonal Naive":
            if len(series) < 12:
                raise ValueError("Seasonal Naive requires at least 12 training months.")

            return {
                "model_type": "Seasonal Naive",
                "last_season": series.iloc[-12:].astype(float).to_numpy()
            }

        elif model_name == "ARIMA":
            model = ARIMA(
                series,
                order=(2, 1, 2)
            )
            return model.fit()

        elif model_name == "SARIMA":
            model = SARIMAX(
                series,
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            return model.fit(
                disp=False,
                maxiter=200
            )

        elif model_name == "Holt-Winters":
            model = ExponentialSmoothing(
                series,
                trend="add",
                seasonal="add",
                seasonal_periods=12,
                damped_trend=True,
                initialization_method="estimated"
            )
            return model.fit(optimized=True)

        else:
            raise ValueError("Unknown forecasting model selected.")


def generate_forecast(model_name, fitted_model, steps):
    if model_name == "Naive":
        return np.repeat(
            fitted_model["last_value"],
            steps
        )

    elif model_name == "Seasonal Naive":
        last_season = fitted_model["last_season"]
        return np.resize(last_season, steps)

    else:
        forecast_values = fitted_model.forecast(steps=steps)
        return np.asarray(forecast_values, dtype=float)


def evaluate_forecast(actual, predicted):
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)

    mae = np.mean(np.abs(actual_values - predicted_values))
    mse = np.mean((actual_values - predicted_values) ** 2)
    rmse = np.sqrt(mse)

    non_zero = actual_values != 0
    if np.any(non_zero):
        mape = np.mean(
            np.abs(
                (actual_values[non_zero] - predicted_values[non_zero])
                / actual_values[non_zero]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape
    }


forecast_model_list = [
    "Naive",
    "Seasonal Naive",
    "ARIMA",
    "SARIMA",
    "Holt-Winters"
]


# ---------------------------------------------------------
# Helper: Plot Time Series
# ---------------------------------------------------------
def show_time_series_chart(series, title):
    chart_df = series.rename("Temperature").reset_index()
    chart_df.columns = ["Date", "Temperature"]

    chart = px.line(
        chart_df,
        x="Date",
        y="Temperature",
        title=title
    )

    st.plotly_chart(chart, use_container_width=True)


# ---------------------------------------------------------
# Data Collection
# ---------------------------------------------------------
if active_section == "Data Collection":
    st.header("Data Collection")

    col1, col2, col3 = st.columns(3)
    col1.metric("Daily Records", f"{df_original.shape[0]:,}")
    col2.metric("Columns", df_original.shape[1])
    col3.metric("Monthly Records", f"{monthly_series.shape[0]:,}")

    st.subheader("Dataset Path")
    st.write(str(dataset_path))

    st.subheader("Dataset Preview")
    st.dataframe(df_original.head(), use_container_width=True)

    st.subheader("Dataset Columns")
    st.write(df_original.columns.tolist())

    st.subheader("Dataset Information")
    info_df = pd.DataFrame({
        "Column": df_original.columns,
        "Data Type": df_original.dtypes.astype(str).values,
        "Missing Values": df_original.isnull().sum().values
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Daily Temperature Overview")
    st.write(f"Start Date: {daily_series.index.min().date()}")
    st.write(f"End Date: {daily_series.index.max().date()}")
    st.write(f"Minimum Temperature: {daily_series.min():.2f} °C")
    st.write(f"Maximum Temperature: {daily_series.max():.2f} °C")
    st.write(f"Average Temperature: {daily_series.mean():.2f} °C")

    show_time_series_chart(
        daily_series,
        "Daily Minimum Temperature in Melbourne"
    )


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
elif active_section == "Data Cleaning":
    st.header("Data Cleaning")

    col1, col2, col3 = st.columns(3)
    col1.metric("Original Rows", f"{df_original.shape[0]:,}")
    col2.metric("Cleaned Rows", f"{df.shape[0]:,}")
    col3.metric("Duplicate Dates Removed", f"{duplicate_count:,}")

    st.subheader("Invalid Values")
    col1, col2 = st.columns(2)
    col1.metric("Invalid Dates", f"{invalid_date_count:,}")
    col2.metric("Invalid Temperature Values", f"{invalid_temperature_count:,}")

    st.subheader("Cleaning Steps")
    st.write("1. Read the CSV and selected the Date and Temperature columns.")
    st.write("2. Converted Date into datetime format.")
    st.write("3. Converted Temperature into numeric format.")
    st.write("4. Invalid values such as '?0.2' were treated as missing.")
    st.write("5. Removed rows with invalid dates.")
    st.write("6. Removed duplicate dates.")
    st.write("7. Sorted records by date.")
    st.write("8. Filled missing temperature values using time-based interpolation.")

    st.subheader("Missing Values After Cleaning")
    missing_after = df.isnull().sum().reset_index()
    missing_after.columns = ["Column", "Missing Values"]
    st.dataframe(missing_after, use_container_width=True)

    st.subheader("Cleaned Daily Dataset")
    st.dataframe(df.head(20), use_container_width=True)

    st.success("Data cleaning completed successfully.")


# ---------------------------------------------------------
# Time Series Preparation
# ---------------------------------------------------------
elif active_section == "Time Series Preparation":
    st.header("Time Series Preparation")

    st.write(
        "The original dataset contains daily observations. "
        "For forecasting, daily temperatures are converted into monthly "
        "average temperatures using month-start frequency."
    )

    col1, col2 = st.columns(2)
    col1.metric("Daily Observations", f"{daily_series.shape[0]:,}")
    col2.metric("Monthly Observations", f"{monthly_series.shape[0]:,}")

    st.subheader("Daily Data")
    st.dataframe(daily_series.head(), use_container_width=True)

    st.subheader("Monthly Average Temperature")
    monthly_df = monthly_series.rename("Temperature").reset_index()
    monthly_df.columns = ["Date", "Temperature"]
    st.dataframe(monthly_df.head(15), use_container_width=True)

    st.subheader("Monthly Time Series")
    show_time_series_chart(
        monthly_series,
        "Monthly Average Minimum Temperature"
    )

    st.info(
        "Monthly frequency is used so yearly seasonality can be represented "
        "with a seasonal period of 12."
    )

    csv_data = monthly_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Monthly Time Series CSV",
        data=csv_data,
        file_name="monthly_minimum_temperatures.csv",
        mime="text/csv"
    )


# ---------------------------------------------------------
# EDA - Time Series Analysis
# ---------------------------------------------------------
elif active_section == "EDA":
    st.header("EDA - Time Series Analysis")

    chart_type = st.selectbox(
        "Select Analysis",
        [
            "Daily Temperature Trend",
            "Monthly Average Temperature",
            "Year-wise Temperature",
            "Temperature Distribution"
        ],
        key="time_series_eda_type"
    )

    if chart_type == "Daily Temperature Trend":
        show_time_series_chart(
            daily_series,
            "Daily Minimum Temperature"
        )

    elif chart_type == "Monthly Average Temperature":
        show_time_series_chart(
            monthly_series,
            "Monthly Average Minimum Temperature"
        )

    elif chart_type == "Year-wise Temperature":
        yearly_series = daily_series.resample("YE").mean()
        yearly_df = yearly_series.rename("Average Temperature").reset_index()
        yearly_df.columns = ["Year", "Average Temperature"]

        chart = px.bar(
            yearly_df,
            x="Year",
            y="Average Temperature",
            title="Year-wise Average Minimum Temperature"
        )
        st.plotly_chart(chart, use_container_width=True)

    elif chart_type == "Temperature Distribution":
        chart = px.histogram(
            daily_series.reset_index(),
            x="Temperature",
            nbins=30,
            title="Daily Temperature Distribution"
        )
        st.plotly_chart(chart, use_container_width=True)

    st.subheader("Monthly Summary")
    st.dataframe(monthly_series.describe().to_frame("Temperature"))


# ---------------------------------------------------------
# Rolling Statistics
# ---------------------------------------------------------
elif active_section == "Rolling Statistics":
    st.header("Rolling Statistics")

    rolling_window = st.slider(
        "Select Rolling Window (Months)",
        min_value=2,
        max_value=24,
        value=12,
        step=1,
        key="rolling_window"
    )

    rolling_mean = monthly_series.rolling(
        window=rolling_window
    ).mean()

    rolling_std = monthly_series.rolling(
        window=rolling_window
    ).std()

    rolling_df = pd.DataFrame({
        "Original": monthly_series,
        "Rolling Mean": rolling_mean,
        "Rolling Standard Deviation": rolling_std
    })

    chart = px.line(
        rolling_df,
        title=f"Rolling Mean and Standard Deviation ({rolling_window} Months)"
    )
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("Rolling Statistics Preview")
    st.dataframe(rolling_df.tail(20), use_container_width=True)


# ---------------------------------------------------------
# Stationarity Test - ADF
# ---------------------------------------------------------
elif active_section == "Stationarity Test":
    st.header("Stationarity Test - Augmented Dickey-Fuller (ADF)")

    st.write(
        "ADF test checks whether a time series has a unit root. "
        "A p-value below 0.05 provides evidence against the unit-root "
        "null hypothesis."
    )

    first_difference = monthly_series.diff().dropna()

    selected_test = st.selectbox(
        "Select Series for ADF Test",
        [
            "Original Monthly Series",
            "First Difference"
        ],
        key="adf_series_choice"
    )

    if selected_test == "Original Monthly Series":
        adf_series = monthly_series
    else:
        adf_series = first_difference

    adf_result = adfuller(adf_series.dropna(), autolag="AIC")

    col1, col2, col3 = st.columns(3)
    col1.metric("ADF Statistic", f"{adf_result[0]:.4f}")
    col2.metric("p-value", f"{adf_result[1]:.6f}")
    col3.metric("Lags Used", int(adf_result[2]))

    st.write("Number of Observations:", int(adf_result[3]))

    st.subheader("Critical Values")
    critical_values = pd.DataFrame(
        list(adf_result[4].items()),
        columns=["Significance Level", "Critical Value"]
    )
    st.dataframe(critical_values, use_container_width=True)

    if adf_result[1] < 0.05:
        st.success(
            "The ADF test rejects the unit-root null hypothesis at the 5% level."
        )
    else:
        st.warning(
            "The ADF test does not reject the unit-root null hypothesis "
            "at the 5% level."
        )

    st.subheader("Selected Series")
    show_time_series_chart(adf_series, selected_test)


# ---------------------------------------------------------
# Seasonal Decomposition
# ---------------------------------------------------------
elif active_section == "Seasonal Decomposition":
    st.header("Seasonal Decomposition")

    st.write(
        "Seasonal decomposition separates a time series into observed, "
        "trend, seasonal and residual components."
    )

    if st.button("Run Seasonal Decomposition"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            decomposition = seasonal_decompose(
                monthly_series,
                model="additive",
                period=12,
                extrapolate_trend="freq"
            )

        st.session_state.decomposition = decomposition
        st.success("Seasonal decomposition completed.")

    if "decomposition" in st.session_state:
        decomposition = st.session_state.decomposition

        fig, axes = plt.subplots(
            4,
            1,
            figsize=(13, 10),
            sharex=True
        )

        axes[0].plot(decomposition.observed)
        axes[0].set_title("Observed")

        axes[1].plot(decomposition.trend)
        axes[1].set_title("Trend")

        axes[2].plot(decomposition.seasonal)
        axes[2].set_title("Seasonal")

        axes[3].plot(decomposition.resid)
        axes[3].set_title("Residual")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Click 'Run Seasonal Decomposition' to view the components.")


# ---------------------------------------------------------
# ACF and PACF
# ---------------------------------------------------------
elif active_section == "ACF and PACF":
    st.header("ACF and PACF Analysis")

    selected_acf_series = st.selectbox(
        "Select Series",
        [
            "Original Monthly Series",
            "First Difference"
        ],
        key="acf_series_choice"
    )

    if selected_acf_series == "Original Monthly Series":
        acf_series = monthly_series
    else:
        acf_series = monthly_series.diff().dropna()

    max_lags = min(24, len(acf_series) // 2 - 1)

    if max_lags < 1:
        st.warning("Not enough observations for ACF/PACF.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(8, 4))
            plot_acf(
                acf_series,
                lags=max_lags,
                ax=ax
            )
            ax.set_title("Autocorrelation Function (ACF)")
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(8, 4))
            plot_pacf(
                acf_series,
                lags=max_lags,
                method="ywm",
                ax=ax
            )
            ax.set_title("Partial Autocorrelation Function (PACF)")
            st.pyplot(fig)
            plt.close(fig)

    st.info(
        "ACF helps understand correlation with past lags. PACF shows "
        "the direct correlation at a lag after accounting for shorter lags."
    )


# ---------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------
elif active_section == "Train-Test Split":
    st.header("Time-Based Train-Test Split")

    st.write(
        "The series is split chronologically. Earlier months are used for "
        "training and the final selected months are used for testing."
    )

    col1, col2 = st.columns(2)
    col1.metric("Training Months", f"{len(train_series):,}")
    col2.metric("Testing Months", f"{len(test_series):,}")

    st.write(
        f"Training Period: {train_series.index.min().date()} to "
        f"{train_series.index.max().date()}"
    )
    st.write(
        f"Testing Period: {test_series.index.min().date()} to "
        f"{test_series.index.max().date()}"
    )

    split_df = pd.DataFrame({
        "Training": train_series,
        "Testing": test_series
    })

    chart = go.Figure()
    chart.add_trace(
        go.Scatter(
            x=train_series.index,
            y=train_series.values,
            mode="lines",
            name="Training"
        )
    )
    chart.add_trace(
        go.Scatter(
            x=test_series.index,
            y=test_series.values,
            mode="lines",
            name="Testing"
        )
    )
    chart.update_layout(
        title="Chronological Train-Test Split",
        xaxis_title="Date",
        yaxis_title="Temperature (°C)"
    )
    st.plotly_chart(chart, use_container_width=True)

    st.success("Time-based split completed without shuffling.")


# ---------------------------------------------------------
# Forecast Model Training
# ---------------------------------------------------------
elif active_section == "Forecast Model Training":
    st.header("Forecast Model Training")

    st.write(
        "The following models are trained on the earlier months and evaluated "
        "on the final test months."
    )

    st.subheader("Forecasting Models")
    st.write("1. Naive Forecast")
    st.write("2. Seasonal Naive Forecast")
    st.write("3. ARIMA (2, 1, 2)")
    st.write("4. SARIMA (1, 1, 1) × (1, 1, 1, 12)")
    st.write("5. Holt-Winters Additive Seasonal Model")

    if st.button("Train and Compare Forecasting Models"):
        results = []
        fitted_models = {}
        failed_models = []

        progress = st.progress(0)
        status = st.empty()

        for index, model_name in enumerate(forecast_model_list):
            status.write(f"Training: {model_name}")

            try:
                fitted_model = fit_forecast_model(
                    model_name,
                    train_series
                )

                predictions = generate_forecast(
                    model_name,
                    fitted_model,
                    len(test_series)
                )

                scores = evaluate_forecast(
                    test_series.values,
                    predictions
                )

                scores["Model"] = model_name
                results.append(scores)

                fitted_models[model_name] = fitted_model

            except Exception as error:
                failed_models.append({
                    "Model": model_name,
                    "Error": str(error)
                })

            progress.progress((index + 1) / len(forecast_model_list))

        if results:
            results_df = pd.DataFrame(results)
            results_df.sort_values(
                "RMSE",
                ascending=True,
                inplace=True
            )
            results_df.reset_index(drop=True, inplace=True)

            st.session_state.forecast_results = results_df
            st.session_state.evaluated_models = fitted_models
            st.session_state.saved_training_config = current_training_config

            st.success("Forecast model comparison completed!")

        if failed_models:
            st.warning("Some models could not be trained.")
            st.dataframe(pd.DataFrame(failed_models), use_container_width=True)

        status.empty()

    if "forecast_results" in st.session_state:
        results_df = st.session_state.forecast_results

        st.subheader("Forecast Model Comparison")
        st.dataframe(results_df, use_container_width=True)

        st.subheader("RMSE Comparison - Lower is Better")
        chart = px.bar(
            results_df,
            x="Model",
            y="RMSE",
            title="Forecasting Model RMSE Comparison",
            text_auto=".3f"
        )
        st.plotly_chart(chart, use_container_width=True)

        st.subheader("Actual vs Test Forecast")

        comparison_chart = go.Figure()
        comparison_chart.add_trace(
            go.Scatter(
                x=test_series.index,
                y=test_series.values,
                mode="lines+markers",
                name="Actual"
            )
        )

        for model_name in results_df["Model"]:
            fitted_model = st.session_state.evaluated_models[model_name]
            predictions = generate_forecast(
                model_name,
                fitted_model,
                len(test_series)
            )

            comparison_chart.add_trace(
                go.Scatter(
                    x=test_series.index,
                    y=predictions,
                    mode="lines",
                    name=model_name
                )
            )

        comparison_chart.update_layout(
            title="Actual vs Forecasted Test Temperature",
            xaxis_title="Date",
            yaxis_title="Temperature (°C)"
        )
        st.plotly_chart(comparison_chart, use_container_width=True)

        csv_data = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Forecast Model Comparison CSV",
            data=csv_data,
            file_name="temperature_forecast_model_comparison.csv",
            mime="text/csv"
        )

    else:
        st.info("Click the button to train and compare all forecasting models.")


# ---------------------------------------------------------
# Best Model
# ---------------------------------------------------------
elif active_section == "Best Model":
    st.header("Best Forecasting Model")

    if "forecast_results" not in st.session_state:
        st.info("First train the forecasting models.")
    else:
        results_df = st.session_state.forecast_results.copy()

        best_row = results_df.iloc[0]
        best_model_name = best_row["Model"]

        st.success(f"Best Model: {best_model_name}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("MAE", f"{best_row['MAE']:.4f}")
        col2.metric("MSE", f"{best_row['MSE']:.4f}")
        col3.metric("RMSE", f"{best_row['RMSE']:.4f}")
        col4.metric("MAPE", f"{best_row['MAPE']:.2f}%")

        st.subheader("All Model Results")
        st.dataframe(results_df, use_container_width=True)

        # Refit the selected best model using all available monthly data.
        if (
            "best_model_full" not in st.session_state
            or st.session_state.get("best_model_name") != best_model_name
            or st.session_state.get("best_model_config") != current_training_config
        ):
            with st.spinner("Refitting the selected best model on full data..."):
                full_model = fit_forecast_model(
                    best_model_name,
                    monthly_series
                )

            st.session_state.best_model_full = full_model
            st.session_state.best_model_name = best_model_name
            st.session_state.best_model_config = current_training_config

        st.success(
            "Best model has been refitted on the complete monthly time series "
            "for future forecasting."
        )

        st.caption(
            "Best model is selected using the lowest RMSE on the chronological "
            "holdout period. The selected method is then refitted on all available "
            "monthly observations for future forecasts."
        )


# ---------------------------------------------------------
# Future Forecast
# ---------------------------------------------------------
elif active_section == "Future Forecast":
    st.header("Future Temperature Forecast")

    if "best_model_full" not in st.session_state:
        st.warning(
            "Please train the forecasting models and open Best Model first."
        )
    else:
        best_model_name = st.session_state.best_model_name
        best_model_full = st.session_state.best_model_full

        st.info(f"Forecasting Model: {best_model_name}")

        future_values = generate_forecast(
            best_model_name,
            best_model_full,
            int(forecast_horizon)
        )

        future_dates = pd.date_range(
            start=monthly_series.index[-1] + pd.offsets.MonthBegin(1),
            periods=int(forecast_horizon),
            freq="MS"
        )

        forecast_df = pd.DataFrame({
            "Date": future_dates,
            "Forecast Temperature": future_values
        })

        st.subheader("Future Forecast Values")
        st.dataframe(forecast_df, use_container_width=True)

        chart = go.Figure()

        chart.add_trace(
            go.Scatter(
                x=monthly_series.index,
                y=monthly_series.values,
                mode="lines",
                name="Historical Temperature"
            )
        )

        chart.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=forecast_df["Forecast Temperature"],
                mode="lines+markers",
                name="Forecast"
            )
        )

        chart.update_layout(
            title="Historical and Future Monthly Temperature",
            xaxis_title="Date",
            yaxis_title="Temperature (°C)"
        )

        st.plotly_chart(chart, use_container_width=True)

        st.metric(
            "Average Forecast Temperature",
            f"{forecast_df['Forecast Temperature'].mean():.2f} °C"
        )

        csv_data = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Future Forecast CSV",
            data=csv_data,
            file_name="future_temperature_forecast.csv",
            mime="text/csv"
        )


# ---------------------------------------------------------
# Save / Download Model
# ---------------------------------------------------------
elif active_section == "Save Model":
    st.header("Save / Download Best Time Series Model")

    if "best_model_full" not in st.session_state:
        st.warning(
            "First train the forecasting models and select the Best Model."
        )
    else:
        best_model_name = st.session_state.best_model_name
        best_model_full = st.session_state.best_model_full

        st.success(f"Best Model Available: {best_model_name}")

        model_package = {
            "model": best_model_full,
            "model_name": best_model_name,
            "frequency": "MS",
            "seasonal_period": 12,
            "history": monthly_series,
            "forecast_method": best_model_name
        }

        model_bytes = pickle.dumps(model_package)

        st.download_button(
            "Download Best Time Series Model",
            data=model_bytes,
            file_name="best_temperature_forecast_model.pkl",
            mime="application/octet-stream"
        )

        st.write(
            "The file includes the fitted forecasting model, selected model name, "
            "monthly historical series, monthly frequency and seasonal period."
        )

        st.info(
            "The saved model can be loaded with pickle. Use its forecast() method "
            "for ARIMA/SARIMA/Holt-Winters, or the stored last value/season for "
            "Naive methods."
        )
