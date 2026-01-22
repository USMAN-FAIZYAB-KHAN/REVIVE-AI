import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the processed files
imu_data = np.load('imu_filtered_extension.npy')
labels = np.load('labels_filtered_extension.npy')
subjects = np.load('subjects_filtered_extension.npy')

# 2. Define label mapping
label_map = {
    3: "Extension Correct",
    4: "Extension No Full Range",
    5: "Extension Lifted Limb"
}

# 3. Define channel mapping (2 sensors * 6 channels)
# Based on the row selection logic: 0-5 = Rectus Femoris, 6-11 = Tibialis Anterior
channel_names = [
    'RF_AccX', 'RF_AccY', 'RF_AccZ', 'RF_GyrX', 'RF_GyrY', 'RF_GyrZ',
    'TA_AccX', 'TA_AccY', 'TA_AccZ', 'TA_GyrX', 'TA_GyrY', 'TA_GyrZ'
]

# 4. Create a Summary DataFrame (Feature Extraction)
rows = []
for i in range(len(imu_data)):
    segment_info = {
        'Segment_ID': i,
        'Subject_ID': subjects[i],
        'Label_ID': labels[i],
        'Label_Name': label_map[labels[i]]
    }
    
    # Calculate mean and std for each channel to make the data "viewable"
    for ch_idx, ch_name in enumerate(channel_names):
        segment_info[f'{ch_name}_Mean'] = np.mean(imu_data[i, ch_idx, :])
        segment_info[f'{ch_name}_Max'] = np.max(imu_data[i, ch_idx, :])
        
    rows.append(segment_info)

df_summary = pd.DataFrame(rows)

# Save to CSV for external viewing
df_summary.to_csv('extension_dataset_summary.csv', index=False)
print("Summary CSV saved as 'extension_dataset_summary.csv'")

# Display first few rows
print(df_summary.head())

import numpy as np
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt

def plot_full_sensor_comparison(imu_data, labels, label_map):
    # Create a 2x2 grid of plots
    fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharex=True)
    ((ax1, ax2), (ax3, ax4)) = axes
    
    colors = {3: '#2ca02c', 4: '#ff7f0e', 5: '#d62728'} # Green, Orange, Red
    
    for class_id in [3, 4, 5]:
        idx = np.where(labels == class_id)[0][0]
        
        # --- THIGH (Rectus Femoris) ---
        # Accel Y (Index 1)
        ax1.plot(imu_data[idx, 1, :], color=colors[class_id], label=label_map[class_id])
        # Gyro Z (Index 5) - The rotational velocity of the thigh
        ax2.plot(imu_data[idx, 5, :], color=colors[class_id])

        # --- SHIN (Tibialis Anterior) ---
        # Accel Y (Index 7)
        ax3.plot(imu_data[idx, 7, :], color=colors[class_id])
        # Gyro Z (Index 11) - The rotational velocity of the shin
        ax4.plot(imu_data[idx, 11, :], color=colors[class_id])

    # Titles and Formatting
    ax1.set_title("Thigh: Accelerometer Y (Linear Lift)", fontweight='bold')
    ax2.set_title("Thigh: Gyroscope Z (Rotational Velocity)", fontweight='bold')
    ax3.set_title("Shin: Accelerometer Y (Linear Lift)", fontweight='bold')
    ax4.set_title("Shin: Gyroscope Z (Rotational Velocity)", fontweight='bold')

    # Units
    for ax in [ax1, ax3]: ax.set_ylabel("Acceleration (g)")
    for ax in [ax2, ax4]: ax.set_ylabel("Angular Velocity (deg/s)")
    for ax in [ax3, ax4]: ax.set_xlabel("Time Samples (148 Hz)")

    # Add legend only to the first plot
    ax1.legend(loc='upper right')
    
    for ax in axes.flat: ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('accel_gyro_comparison.png', dpi=300)
    plt.show()

# Run the plot
label_map = {3: "Correct", 4: "No Full Range", 5: "Lifted Limb"}
plot_full_sensor_comparison(imu_data, labels, label_map)