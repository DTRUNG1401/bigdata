# Phân tích dữ liệu thương mại điện tử và hệ thống gợi ý sản phẩm

Nạp dữ liệu hành vi mua sắm vào MongoDB, phân tích bằng aggregation pipeline,
huấn luyện mô hình gợi ý ALS và xem kết quả trên dashboard Streamlit.

## Công nghệ

- Python 3.11+, PyCharm
- MongoDB 8.0 (cài trực tiếp trên máy)
- pymongo, pandas, numpy, scipy, implicit, streamlit, plotly

## Cấu trúc thư mục

```
├── requirements.txt
├── .env.example          # mẫu cấu hình
├── src/
│   ├── config.py         # đọc cấu hình từ .env
│   ├── db.py             # kết nối MongoDB
│   ├── import_data.py    # bước 1: nạp dữ liệu
│   ├── analysis.py       # bước 2: phân tích
│   ├── build_interactions.py   # bước 3: ma trận tương tác
│   ├── train_model.py    # bước 4: huấn luyện, sinh gợi ý
│   └── run_pipeline.py   # chạy tuần tự bước 1 đến 4
├── app/app.py            # bước 5: dashboard
└── scripts/generate_sample.py   # sinh dữ liệu mẫu để chạy thử
```

## Cài đặt trên PyCharm

1. Cài MongoDB Community Server (chọn chạy như một dịch vụ Windows).
2. Mở thư mục dự án bằng PyCharm, tạo môi trường ảo (Virtualenv, Python 3.11).
3. Cài thư viện trong Terminal của PyCharm:

   ```
   pip install -r requirements.txt
   ```

4. Tạo file `.env` từ `.env.example`:

   ```
   copy .env.example .env
   ```

5. Đặt file `2019-Oct.csv` (Kaggle: eCommerce behavior data from multi category
   store) vào `data/raw/`. Chưa có dữ liệu thì sinh dữ liệu mẫu:

   ```
   python scripts/generate_sample.py
   ```

## Chạy

Chạy toàn bộ bước 1 đến 4 (thêm `--csv data/raw/sample_events.csv` nếu dùng
dữ liệu mẫu):

```
python src/run_pipeline.py --drop
```

Mở dashboard tại http://localhost:8501:

```
streamlit run app/app.py
```

Trong PyCharm có thể tạo cấu hình Run: Script path `src/run_pipeline.py`,
Parameters `--drop`. Với dashboard chọn Module name `streamlit`, Parameters
`run app/app.py`.

## Cấu hình

| Biến | Ý nghĩa |
|---|---|
| `MONGO_URI` | địa chỉ MongoDB |
| `DB_NAME` | tên database |
| `CSV_PATH` | đường dẫn file CSV |
| `SAMPLE_PERCENT` | phần trăm người dùng được nạp (1 đến 100) |
| `CHUNK_SIZE` | số dòng đọc mỗi lượt |
| `MIN_USER_INTERACTIONS` | số tương tác tối thiểu của một người dùng |
