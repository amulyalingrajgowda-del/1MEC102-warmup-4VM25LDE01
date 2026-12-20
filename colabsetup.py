import importlib

packages = [
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "cv2",
    "sklearn",
    "tensorflow",
    "torch",
]

for package in packages:
    try:
        module = importlib.import_module(package)
        version = getattr(module, "__version__", "installed")
        print(f"{package}: {version}")
    except ImportError:
        print(f"{package}: not installed")