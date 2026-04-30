import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import run_preprocessing
from preprocessing.config import PreprocessingConfig
from preprocessing.evaluate import evaluate_normals

file_path = r"C:\Users\dober\Desktop\emit-it_appartement-variations_2025-12-08_1542\office\office_bill_clearer_version.lcc"

from preprocessing.config import PreprocessingConfig

config = PreprocessingConfig.gaussian_defaults()  # .lcc file → gaussian_defaults
config.outlier_method = "mad"
config.mad_multiplier = 3.0 

print(f"Starting preprocessing on: {file_path}")
preprocessed_path = run_preprocessing(file_path, config=config)

if preprocessed_path is None:
    print("Exiting.")
else:
    print(f"\nPreprocessing finished.")
    print(f"Output ready for RANSAC: {preprocessed_path}")
    evaluate_normals(preprocessed_path, source_path=file_path)