
from src.data_generator import generate_data

def test_data():
    df = generate_data(100)
    assert len(df) == 100
    assert "is_fraud" in df.columns
