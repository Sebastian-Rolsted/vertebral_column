import pandas as pd
from pathlib import Path

data_dir = Path('/Users/Sebastian_Keller_Rolsted/ML_projekts/vertebral_column/data')

data = pd.read_csv(data_dir/'column_3C.dat', sep=' ', header=None, names=['pelvic_incidence', 'pelvic_tilt', 'lumbar_lordosis_angle', 'sacral_slope', 'pelvic_radius', 'degree_spondylolisthesis', 'class'])
data = data[data.degree_spondylolisthesis < 250]
data.to_csv(data_dir/'data.csv', index=False)
