from src.shared import db


def test_ensure_db_creates_file_and_tables():
    path = db.ensure_db()
    assert path.exists()
    tables = db.list_tables()
    assert "Products" in tables or "products" in tables
    assert "Customers" in tables or "customers" in tables
