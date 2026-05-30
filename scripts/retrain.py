from src.data_ingestion import download_all_series
from src.train import train

if __name__ == "__main__":
    download_all_series()
    train(horizon=1)
