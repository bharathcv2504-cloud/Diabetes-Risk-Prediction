import os

# 1. Get the path of THIS script (src/setup_folders.py)
script_location = os.path.dirname(os.path.abspath(__file__))

# 2. Go up one level to find the Project Root (Diabetes_Prediction_Project)
project_root = os.path.dirname(script_location)

# 3. Define the paths for the new folders
models_path = os.path.join(project_root, 'models')
results_path = os.path.join(project_root, 'results')

# 4. Create them! (exist_ok=True means "don't crash if they already exist")
os.makedirs(models_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)

print("✅ Success!")
print(f"Created 'models' folder at: {models_path}")
print(f"Created 'results' folder at: {results_path}")