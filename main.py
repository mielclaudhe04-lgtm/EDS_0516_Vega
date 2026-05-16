
"""
AIM-05: Vibration Fatigue Limits
Manufacturing Accelerometer Analytics Pipeline
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import skew, zscore
from sklearn.cluster import OPTICS
from sklearn.preprocessing import StandardScaler
from matplotlib.animation import FuncAnimation

class ManufacturingVibrationAnalyticsPipeline:

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.df = None
        self.cleaned_df = None

    ####################################################################
    # DATA INGESTION MODULE
    ####################################################################

    def load_dataset(self):
        """
        Load manufacturing accelerometer dataset
        with robust exception handling.
        """
        try:
            self.df = pd.read_csv(self.dataset_path)
            print("\n[INFO] Dataset loaded successfully.")
            print(self.df.head())

        except FileNotFoundError:
            print("[ERROR] Dataset file not found.")

        except pd.errors.EmptyDataError:
            print("[ERROR] Dataset is empty.")

        except Exception as e:
            print(f"[ERROR] Unexpected issue: {e}")

    ####################################################################
    # CLEANING MODULE
    ####################################################################

    def clean_dataset(self):
        """
        Remove duplicates, handle null values,
        correct corrupted telemetry data,
        and enforce numerical consistency.
        """

        try:

            print("\n[INFO] Initial Shape:", self.df.shape)

            # Remove duplicates
            self.df.drop_duplicates(inplace=True)

            # Convert telemetry columns to numeric
            telemetry_columns = [
                "accel_x",
                "accel_y",
                "accel_z"
            ]

            for column in telemetry_columns:
                self.df[column] = pd.to_numeric(
                    self.df[column],
                    errors="coerce"
                )

            # Handle null values
            self.df.dropna(inplace=True)

            print("[INFO] Cleaned Shape:", self.df.shape)

        except Exception as e:
            print(f"[ERROR] Cleaning Failure: {e}")

    ####################################################################
    # UNIQUE FILTER LOGIC
    ####################################################################

    def apply_unique_filter(self):
        """
        Required mathematically unique filtering logic.
        """

        try:

            self.df["vibration_magnitude"] = np.sqrt(
                self.df["accel_x"]**2 +
                self.df["accel_y"]**2 +
                self.df["accel_z"]**2
            )

            magnitude_mean = np.mean(
                self.df["vibration_magnitude"]
            )

            self.cleaned_df = self.df[
                (self.df["accel_z"] > 5.0) &
                (self.df["vibration_magnitude"] > magnitude_mean)
            ].copy()

            print("\n[INFO] Unique Filter Applied")
            print("[INFO] Remaining Shape:", self.cleaned_df.shape)

        except Exception as e:
            print(f"[ERROR] Filtering Failure: {e}")

    ####################################################################
    # FEATURE ENGINEERING MODULE
    ####################################################################

    def feature_engineering(self):

        try:

            self.cleaned_df["fatigue_index"] = (
                self.cleaned_df["vibration_magnitude"] /
                self.cleaned_df["vibration_magnitude"].mean()
            )

            self.cleaned_df["axis_difference"] = (
                self.cleaned_df["accel_z"] -
                self.cleaned_df["accel_x"]
            )

            self.cleaned_df["energy_ratio"] = (
                self.cleaned_df["accel_z"] /
                (
                    self.cleaned_df["accel_x"] +
                    0.0001
                )
            )

            print("\n[INFO] Feature Engineering Complete")

        except Exception as e:
            print(f"[ERROR] Feature Engineering Failure: {e}")

    ####################################################################
    # OUTLIER DETECTION
    ####################################################################

    def remove_outliers(self):

        try:

            z_scores = np.abs(
                zscore(
                    self.cleaned_df["vibration_magnitude"]
                )
            )

            self.cleaned_df = self.cleaned_df[
                z_scores < 3
            ]

            print("\n[INFO] Outliers Removed")

        except Exception as e:
            print(f"[ERROR] Outlier Removal Failure: {e}")

    ####################################################################
    # DESCRIPTIVE STATISTICS
    ####################################################################

    def compute_statistics(self):

        try:

            vibration = self.cleaned_df[
                "vibration_magnitude"
            ]

            print("\n==============================")
            print("DESCRIPTIVE STATISTICS")
            print("==============================")

            print("Mean:", np.mean(vibration))
            print("Median:", np.median(vibration))
            print("Standard Deviation:", np.std(vibration))
            print("Variance:", np.var(vibration))
            print("Skewness:", skew(vibration))

        except Exception as e:
            print(f"[ERROR] Statistics Failure: {e}")

    ####################################################################
    # CORRELATION ANALYSIS
    ####################################################################

    def correlation_analysis(self):

        try:

            corr = self.cleaned_df[
                [
                    "accel_x",
                    "accel_y",
                    "accel_z",
                    "vibration_magnitude",
                    "fatigue_index"
                ]
            ].corr()

            print("\nCORRELATION MATRIX")
            print(corr)

            return corr

        except Exception as e:
            print(f"[ERROR] Correlation Failure: {e}")

    ####################################################################
    # CLUSTERING MODULE
    ####################################################################

    def optics_clustering(self):

        try:

            feature_matrix = self.cleaned_df[
                [
                    "accel_x",
                    "accel_y",
                    "accel_z",
                    "vibration_magnitude",
                    "fatigue_index"
                ]
            ]

            scaler = StandardScaler()

            scaled_features = scaler.fit_transform(
                feature_matrix
            )

            optics_model = OPTICS(
                min_samples=15,
                xi=0.05,
                min_cluster_size=0.05
            )

            cluster_labels = optics_model.fit_predict(
                scaled_features
            )

            self.cleaned_df["cluster"] = cluster_labels

            print("\n[INFO] OPTICS Clustering Complete")

        except Exception as e:
            print(f"[ERROR] Clustering Failure: {e}")

    ####################################################################
    # STATIC VISUALIZATIONS
    ####################################################################

    def generate_visualizations(self):

        os.makedirs("outputs", exist_ok=True)

        try:

            # Scatter Plot
            plt.figure(figsize=(8, 6))

            plt.scatter(
                self.cleaned_df["accel_x"],
                self.cleaned_df["accel_z"],
                c=self.cleaned_df["cluster"]
            )

            plt.title(
                "OPTICS Manufacturing Vibration Clustering"
            )

            plt.xlabel("Accel X")
            plt.ylabel("Accel Z")

            plt.savefig(
                "outputs/optics_scatter.png"
            )

            plt.close()

            # Histogram
            plt.figure(figsize=(8, 6))

            plt.hist(
                self.cleaned_df[
                    "vibration_magnitude"
                ],
                bins=30
            )

            plt.title(
                "Vibration Magnitude Distribution"
            )

            plt.savefig(
                "outputs/vibration_distribution.png"
            )

            plt.close()

            # Boxplot
            plt.figure(figsize=(8, 6))

            plt.boxplot(
                self.cleaned_df[
                    "vibration_magnitude"
                ]
            )

            plt.title(
                "Vibration Magnitude Boxplot"
            )

            plt.savefig(
                "outputs/vibration_boxplot.png"
            )

            plt.close()

            # Heatmap
            correlation_matrix = self.correlation_analysis()

            plt.figure(figsize=(8, 6))

            plt.imshow(
                correlation_matrix,
                aspect="auto"
            )

            plt.xticks(
                range(len(correlation_matrix.columns)),
                correlation_matrix.columns,
                rotation=45
            )

            plt.yticks(
                range(len(correlation_matrix.columns)),
                correlation_matrix.columns
            )

            plt.colorbar()

            plt.title(
                "Correlation Heatmap"
            )

            plt.tight_layout()

            plt.savefig(
                "outputs/correlation_heatmap.png"
            )

            plt.close()

                        ################################################################
            # ANIMATED VIBRATION TREND
            ################################################################

            from matplotlib.animation import FuncAnimation, PillowWriter

            vibration_values = self.cleaned_df[
                "vibration_magnitude"
            ].values[:300]

            fig, ax = plt.subplots(figsize=(8, 6))

            ax.set_xlim(
                0,
                len(vibration_values)
            )

            ax.set_ylim(
                vibration_values.min() - 0.5,
                vibration_values.max() + 0.5
            )

            ax.set_title(
                "Animated Manufacturing Vibration Trend"
            )

            ax.set_xlabel(
                "Telemetry Observation"
            )

            ax.set_ylabel(
                "Vibration Magnitude"
            )

            line, = ax.plot(
                [],
                [],
                linewidth=2
            )

            x_data = []
            y_data = []

            def update_trend(frame):

                x_data.append(frame)

                y_data.append(
                    vibration_values[frame]
                )

                line.set_data(
                    x_data,
                    y_data
                )

                return line,

            trend_animation = FuncAnimation(
                fig,
                update_trend,
                frames=len(vibration_values),
                interval=30,
                blit=True
            )

            trend_animation.save(
                "outputs/animated_vibration_trend.gif",
                writer=PillowWriter(fps=20)
            )

            plt.close()

            ################################################################
            # ANIMATED DISTRIBUTION ANALYSIS
            ################################################################

            fig2, ax2 = plt.subplots(figsize=(8, 6))

            def update_distribution(frame):

                ax2.clear()

                current_values = vibration_values[
                    :frame + 10
                ]

                ax2.hist(
                    current_values,
                    bins=20
                )

                ax2.set_title(
                    "Animated Vibration Distribution Analysis"
                )

                ax2.set_xlabel(
                    "Vibration Magnitude"
                )

                ax2.set_ylabel(
                    "Frequency"
                )

                ax2.set_xlim(
                    vibration_values.min() - 0.5,
                    vibration_values.max() + 0.5
                )

            distribution_animation = FuncAnimation(
                fig2,
                update_distribution,
                frames=120,
                interval=60
            )

            distribution_animation.save(
                "outputs/animated_distribution_analysis.gif",
                writer=PillowWriter(fps=15)
            )

            plt.close()
            
            print("\n[INFO] Visualizations Generated")

        except Exception as e:
            print(f"[ERROR] Visualization Failure: {e}")

    ####################################################################
    # SAVE CLEAN DATASET
    ####################################################################

    def export_clean_dataset(self):

        try:

            os.makedirs("data", exist_ok=True)

            self.cleaned_df.to_csv(
                "data/dataset_cleaned.csv",
                index=False
            )

            print("\n[INFO] Clean Dataset Exported")

        except Exception as e:
            print(f"[ERROR] Export Failure: {e}")

####################################################################
# MAIN EXECUTION
####################################################################

if __name__ == "__main__":

    pipeline = ManufacturingVibrationAnalyticsPipeline(
        "data/dataset_original.csv"
    )

    pipeline.load_dataset()

    pipeline.clean_dataset()

    pipeline.apply_unique_filter()

    pipeline.feature_engineering()

    pipeline.remove_outliers()

    pipeline.compute_statistics()

    pipeline.optics_clustering()

    pipeline.generate_visualizations()

    pipeline.export_clean_dataset()

    print("\n[SYSTEM] Analytics Pipeline Completed")
