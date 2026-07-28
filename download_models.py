"""Download pre-trained MobileNet-SSD weights used by OpenCV's DNN module."""

from pathlib import Path
import urllib.request

MODELS_DIR = Path(__file__).parent / "models"

FILES = {
    "MobileNetSSD_deploy.prototxt": (
        "https://raw.githubusercontent.com/djmv/MobilNet_SSD_opencv/master/MobileNetSSD_deploy.prototxt"
    ),
    "MobileNetSSD_deploy.caffemodel": (
        "https://raw.githubusercontent.com/djmv/MobilNet_SSD_opencv/master/MobileNetSSD_deploy.caffemodel"
    ),
}


def download() -> None:
    MODELS_DIR.mkdir(exist_ok=True)

    for filename, url in FILES.items():
        dest = MODELS_DIR / filename
        if dest.exists():
            print(f"already exists: {dest}")
            continue

        print(f"downloading {filename} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"saved to {dest}")


if __name__ == "__main__":
    download()
