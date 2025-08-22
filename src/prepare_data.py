import os
import shutil
import pandas as pd
from PIL import Image, ImageDraw

RAW = 'data/raw'
PREP = 'data/prepared'
classes = ['spiral', 'elliptical', 'irregular']

os.makedirs(PREP, exist_ok=True)
for c in classes:
    os.makedirs(os.path.join(PREP, c), exist_ok=True)

def synthetic():
    for i in range(60):
        for c in classes:
            img = Image.new('L', (64, 64), color=0)
            d = ImageDraw.Draw(img)
            if c == 'spiral':
                d.arc((10,10,54,54), 0, 270, fill=255, width=3)
            elif c == 'elliptical':
                d.ellipse((16,24,48,40), outline=255, width=3)
            else:
                d.polygon([(8,8),(56,10),(40,56)], outline=255)
            img.save(os.path.join(PREP, c, f'{c}_{i}.png'))
    print('Created synthetic dataset in', PREP)

# Check presence of Galaxy Zoo data
kaggle_csv = os.path.exists(os.path.join(RAW, 'training_solutions_rev1.csv'))
gz2_csv = os.path.exists(os.path.join(RAW, 'gz2_hart16.csv')) and os.path.exists(os.path.join(RAW, 'gz2_filename_mapping.csv'))

if not os.listdir(RAW):
    print('No raw images found; creating synthetic dataset.')
    synthetic()
elif kaggle_csv:
    print('Kaggle Galaxy Zoo data detected; preparing real dataset.')
    labels = pd.read_csv(os.path.join(RAW, 'training_solutions_rev1.csv'))
    for _, row in labels.iterrows():
        gid = int(row['GalaxyID'])
        src = os.path.join(RAW, 'images_training_rev1', f'{gid}.jpg')
        if not os.path.exists(src):
            continue
        # Define label rule: Adjust as needed
        spiral_prob = row['Class4.1']  # spiral galaxy
        elliptical_prob = row['Class1.1']  # smooth/elliptical galaxy
        if spiral_prob > 0.5:
            label = 'spiral'
        elif elliptical_prob > 0.5:
            label = 'elliptical'
        else:
            label = 'irregular'
        if label in classes:
            dst = os.path.join(PREP, label, f'{gid}.jpg')
            shutil.copy(src, dst)
elif gz2_csv:
    print('Galaxy Zoo 2 data detected; preparing real dataset.')
    mapping = pd.read_csv(os.path.join(RAW, 'gz2_filename_mapping.csv'))
    labels = pd.read_csv(os.path.join(RAW, 'gz2_hart16.csv'))
    merged = mapping.merge(labels, left_on='objid', right_on='GalaxyID')
    for _, row in merged.iterrows():
        if row['sample'] != 'original':
            continue
        imgfile = os.path.join(RAW, 'images_gz2', f"{row['asset_id']}.jpg")
        if not os.path.exists(imgfile):
            continue
        cls = 'spiral' if 'Sc' in row['morphology'] else (
              'elliptical' if 'E' in row['morphology'] else 'irregular')
        if cls in classes:
            shutil.copy(imgfile, os.path.join(PREP, cls, f"{row['asset_id']}.jpg"))
else:
    print('No recognized Galaxy Zoo files found; creating synthetic dataset.')
    synthetic()

print('Prepared data available in', PREP)
