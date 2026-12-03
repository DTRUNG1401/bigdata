"""Kết nối MongoDB."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from src.config import DB_NAME, MONGO_URI

THOI_GIAN_CHO_MS = 5000


class MongoConnectionError(RuntimeError):
    """Không kết nối được tới MongoDB."""


def get_client(uri=None, timeout_ms=THOI_GIAN_CHO_MS):
    """Tạo MongoClient và kiểm tra kết nối bằng lệnh ping."""
    uri = uri or MONGO_URI
    client = MongoClient(uri, serverSelectionTimeoutMS=timeout_ms)
    try:
        client.admin.command("ping")
    except PyMongoError as loi:
        client.close()
        chi_tiet = str(loi)
        if len(chi_tiet) > 150:
            chi_tiet = chi_tiet[:150] + "..."
        raise MongoConnectionError(
            f"Không kết nối được MongoDB tại '{uri}'. "
            f"Chi tiết: {loi.__class__.__name__}: {chi_tiet}"
        ) from None
    return client


def get_db(uri=None, db_name=None):
    """Trả về database của dự án sau khi đã kiểm tra kết nối."""
    return get_client(uri)[db_name or DB_NAME]


def get_db_hoac_thoat():
    """Giống get_db nhưng in lỗi và thoát chương trình nếu thất bại."""
    try:
        return get_db()
    except MongoConnectionError as loi:
        print(f"LỖI: {loi}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    # Kiểm tra nhanh: python src/db.py
    ket_noi = get_db_hoac_thoat()
    print(f"Kết nối thành công tới database '{ket_noi.name}'.")
    cac_collection = ket_noi.list_collection_names()
    print("Các collection hiện có:", cac_collection or "(chưa có)")
