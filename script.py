import numpy as np
import os

path = 'dataset/'
window = 4  # seconds
imu_sr = 148.14814814814815  # Hz
channels_per_sensor = 6 
win_len = int(np.round(window * imu_sr))

# Map of Subject ID -> Injured Leg (from Table 1 of PMC11992047)
injured_leg_map = {
    1: 'left',  2: 'left',  3: 'left',  4: 'right', 5: 'right',
    6: 'left',  7: 'right', 8: 'right', 9: 'right', 10: 'right',
    11: 'right', 12: 'right', 13: 'right', 14: 'right', 15: 'right',
    16: 'left', 17: 'left', 18: 'left', 19: 'right', 20: 'left',
    21: 'right', 22: 'right', 23: 'right', 24: 'left', 25: 'right',
    26: 'right', 27: 'left', 28: 'right', 29: 'right', 30: 'left',
    31: 'right'
}

target_classes = [3, 4, 5] 
output_channels = 12 # 2 sensors * 6 channels each

def get_target_rows(leg):
    """Returns the specific row indices for IDs (1 & 3) or (5 & 7)"""
    if leg == 'right':
        # Sensor 1: rows 0-5, Sensor 3: rows 12-17
        return list(range(0, 6)) + list(range(12, 18))
    else:
        # Sensor 5: rows 24-29, Sensor 7: rows 36-41
        return list(range(24, 30)) + list(range(36, 42))

# --- PHASE 1: Calculate total segments ---
counter = 0
for sub in os.listdir(path):
    sub_path = os.path.join(path, sub)
    if not os.path.isdir(sub_path): continue
    for act in os.listdir(sub_path):
        if int(act) not in target_classes: continue
        step_size = int(imu_sr * 0.25)
        act_path = os.path.join(sub_path, act)
        for tr in os.listdir(act_path):
            imu_path = os.path.join(act_path, tr, 'imu.npy')
            if not os.path.exists(imu_path): continue
            n_samples = np.load(imu_path).shape[1]
            if n_samples <= 0: continue
            elif n_samples < win_len: counter += 1
            else: counter += (n_samples - win_len) // step_size + 1

print(f"Total segments (2 specific sensors, classes 3,4,5): {counter}")

# --- PHASE 2: Process and Extract ---
global_imu_segments = np.zeros((counter, output_channels, win_len))
subjects, labels, sessions = [], [], []
current_seg_id = 0

for sub in os.listdir(path):
    sub_path = os.path.join(path, sub)
    if not os.path.isdir(sub_path): continue
    
    s_id = int(''.join(filter(str.isdigit, sub)))
    leg = injured_leg_map.get(s_id)
    target_rows = get_target_rows(leg)
    
    print(f"Processing Subject {s_id} ({leg} leg)...")
    
    for act in os.listdir(sub_path):
        act_id = int(act)
        if act_id not in target_classes: continue
        
        step_size = int(imu_sr * 0.25)
        act_path = os.path.join(sub_path, act)
        
        for tr in os.listdir(act_path):
            imu_path = os.path.join(act_path, tr, 'imu.npy')
            if not os.path.exists(imu_path): continue
            
            imu_full = np.load(imu_path)
            # Extract only the 12 specific rows
            imu_filtered = imu_full[target_rows, :]
            
            n_samples = imu_filtered.shape[1]
            
            if n_samples < win_len:
                seg = np.ones((1, output_channels, win_len))
                seg = seg * np.expand_dims(imu_filtered[:, -1], -1) 
                seg[0, :, :n_samples] = imu_filtered
                imu_segments = seg
            else:
                n_windows = (n_samples - win_len) // step_size + 1
                imu_segments = np.array([
                    imu_filtered[:, i*step_size : i*step_size + win_len] 
                    for i in range(n_windows)
                ])

            num_new = len(imu_segments)
            end_id = current_seg_id + num_new
            global_imu_segments[current_seg_id:end_id] = imu_segments
            subjects.extend([s_id] * num_new)
            labels.extend([act_id] * num_new)
            sessions.extend([os.path.join(act_path, tr)] * num_new)
            current_seg_id = end_id

# Save results
np.save('imu_filtered_extension.npy', global_imu_segments)
np.save('labels_filtered_extension.npy', np.array(labels))
np.save('subjects_filtered_extension.npy', np.array(subjects))

print(f"Success! Output file saved with shape: {global_imu_segments.shape}")