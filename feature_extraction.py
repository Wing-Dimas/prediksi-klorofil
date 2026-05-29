import os
import cv2
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "V_std",
    "H_min",
    "R_std",
    "G_std",
    "NDI_mean",
    "G_mean",
    "H_max",
    "V_mean",
    "S_mean",
    "G_min",
    "H_std",
    "V_min",
    "B_std",
    "NDI_min",
    "S_std",
    "S_min",
    "B_max",
    "NDI_std",
    "R_min",
    "G_max",
    "R_mean",
    "B_mean",
    "S_max",
    "R_max",
    "V_max",
    "NDI_max",
    "B_min",
    "H_mean",
]


def channel_stats(prefix, values):
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


def extract_features(image_path):
    """
    Extracts the selected RGB, HSV, and NDI statistics from a masked leaf image,
    ignoring background pixels (black / near-black).
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Could not read image {image_path}")
        return None
    
    # Convert BGR (OpenCV default) to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert to HSV color space
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Convert to grayscale to create a mask of non-black pixels
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Use a small threshold (5) to ignore black background noise
    mask = gray > 5
    
    # If no foreground pixels found, return None
    if np.sum(mask) == 0:
        print(f"Warning: No leaf pixels detected in {image_path}")
        return None
    
    # Extract channel values for masked foreground pixels
    r = img_rgb[:, :, 0][mask]
    g = img_rgb[:, :, 1][mask]
    b = img_rgb[:, :, 2][mask]
    
    h = img_hsv[:, :, 0][mask]
    s = img_hsv[:, :, 1][mask]
    v = img_hsv[:, :, 2][mask]
    
    # Cast to float to avoid overflow/underflow when calculating indices
    r_f = r.astype(float)
    g_f = g.astype(float)

    # Calculate Normalized Difference Index
    ndi = (g_f - r_f) / (g_f + r_f + 1e-5)

    all_stats = {}
    for prefix, values in {
        "R": r,
        "G": g,
        "B": b,
        "H": h,
        "S": s,
        "V": v,
        "NDI": ndi,
    }.items():
        all_stats.update(channel_stats(prefix, values))

    return {feature: all_stats[feature] for feature in FEATURE_COLUMNS}

def process_dataset(csv_path, images_dir, output_csv_path):
    print(f"\nProcessing CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Strip spaces from column names
    df.columns = df.columns.str.strip()
    
    extracted_data = []
    total = len(df)
    
    for idx, row in df.iterrows():
        if (idx + 1) % 25 == 0 or idx == 0 or idx == total - 1:
            print(f"Extracting features: {idx + 1}/{total} rows processed...")
            
        img_filename = row['gambar'].replace('.tif', '.png')
        img_path = os.path.join(images_dir, img_filename)
        
        features = extract_features(img_path)
        if features is not None:
            # Combine CSV metadata and labels with extracted features
            combined = row.to_dict()
            combined.update(features)
            extracted_data.append(combined)
        else:
            print(f"Skipping row {idx} due to missing image features: {img_filename}")
            
    features_df = pd.DataFrame(extracted_data)
    features_df.to_csv(output_csv_path, index=False)
    print(f"Saved extracted features to {output_csv_path} (Shape: {features_df.shape})")

if __name__ == "__main__":
    # Process wet (basah) dataset
    process_dataset(
        csv_path='images_masked/basah/dataset_daun_basah.csv',
        images_dir='images_masked/basah',
        output_csv_path='images_masked/basah/extracted_features_basah.csv'
    )
    
    # Process dry (kering) dataset
    process_dataset(
        csv_path='images_masked/kering/dataset_daun_kering.csv',
        images_dir='images_masked/kering',
        output_csv_path='images_masked/kering/extracted_features_kering.csv'
    )
