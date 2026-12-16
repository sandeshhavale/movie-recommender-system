
import os
import ssl
import shutil
import urllib.request
import zipfile
import certifi

# Dataset URL
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

# Data directory
DATA_DIR = "data"

os.makedirs(DATA_DIR, exist_ok=True)

ZIP_PATH = os.path.join(DATA_DIR, "movielens.zip")

# Use certifi's trusted CA certificates
ssl_context = ssl.create_default_context(
    cafile=certifi.where()
)

# Create HTTPS opener
opener = urllib.request.build_opener(
    urllib.request.HTTPSHandler(context=ssl_context)
)

print("Downloading MovieLens dataset...")

try:
    with opener.open(URL, timeout=60) as response:
        with open(ZIP_PATH, "wb") as file:
            shutil.copyfileobj(response, file)

    print("Download completed!")

    print("Extracting dataset...")

    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)

    extracted_dir = os.path.join(
        DATA_DIR, "ml-latest-small"
    )

    for filename in ["movies.csv", "ratings.csv"]:

        source = os.path.join(extracted_dir, filename)
        destination = os.path.join(DATA_DIR, filename)

        os.replace(source, destination)

    os.remove(ZIP_PATH)
    shutil.rmtree(extracted_dir)

    print("Dataset ready successfully!")

except Exception as error:
    print("Download failed!")
    print("Error:", error)
