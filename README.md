# Dự Án Thuật Toán Ứng Dụng (`ttud-group`)

![Python Version](https://img.shields.io/badge/Python-3.14%2B-blue?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-success)
![Course](https://img.shields.io/badge/Subject-Thu%E1%BA%ADt%20To%C3%A1n%20%E1%BB%A8ng%20D%E1%BB%A5ng-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)


---

## Mục Lục

1. [Tổng quan dự án](#1-tổng-quan-dự-án)
2. [Tính năng nổi bật](#2-tính-năng-nổi-bật)
3. [Kiến trúc hệ thống](#3-kiến-trúc-hệ-thống)
4. [Cấu trúc thư mục](#4-cấu-trúc-thư-mục)
5. [Yêu cầu hệ thống & Cài đặt](#5-yêu-cầu-hệ-thống--cài-đặt)
6. [Hướng dẫn sử dụng](#6-hướng-dẫn-sử-dụng)
7. [Chi tiết các mô-đun & Thuật toán](#7-chi-tiết-các-mô-đun--thuật-toán)

---

## 1. Tổng quan dự án

Dự án được tổ chức theo kiến trúc phân lớp rõ ràng, tách biệt hoàn toàn giữa:
- **Tầng lõi thuật toán (`thuattoan.py`):** Đảm bảo tính độc lập, dễ kiểm thử và tái sử dụng.
- **Tầng tiện ích & xử lý dữ liệu (`tienich.py`):** Chuẩn hóa dữ liệu đầu vào/đầu ra và các hàm hỗ trợ.
- **Tầng giao diện & điều phối (`app.py` và `main.py`):** Cung cấp điểm khởi chạy ứng dụng cho người dùng cuối.

---

## 2. Tính năng nổi bật

- **Cài đặt thuật toán tối ưu:** Triển khai các giải thuật cốt lõi trong `thuattoan.py` với cấu trúc dữ liệu phù hợp nhằm giảm thiểu thời gian thực thi và bộ nhớ tiêu thụ.
- **Xử lý dữ liệu linh hoạt:** Hỗ trợ đọc/ghi dữ liệu, kiểm tra tính hợp lệ (validation) và định dạng kết quả thông qua `tienich.py`.
- **Đa dạng phương thức chạy ứng dụng:**
  - Chạy qua giao diện ứng dụng chính (`app.py`).
  - Chạy qua trình điều khiển dòng lệnh hoặc giao diện phụ trợ (`main.py`).
- **Đo lường hiệu năng:** Hỗ trợ theo dõi thời gian chạy và so sánh kết quả giữa các phương pháp giải khác nhau.

---

## 3. Kiến trúc hệ thống

Hệ thống được thiết kế theo mô hình **3 lớp (3-Tier Modular Architecture)** giúp giảm sự phụ thuộc chéo (loose coupling) giữa giao diện người dùng và logic xử lý thuật toán.

### Sơ đồ kiến trúc tổng thể

![Sơ đồ kiến trúc tổng thể](images/anh_tsp.png)

### Luồng xử lý dữ liệu (Data Flow)

1. **Tiếp nhận đầu vào (Input):** Người dùng nhập dữ liệu trực tiếp trên giao diện (`app.py` / `main.py`) hoặc tải từ tệp dữ liệu mẫu.
2. **Tiền xử lý (Preprocessing):** Mô-đun `tienich.py` kiểm tra tính hợp lệ, làm sạch và chuyển đổi dữ liệu sang cấu trúc đầu vào chuẩn (mảng, đồ thị, ma trận, v.v.).
3. **Thực thi thuật toán (Execution):** Mô-đun `thuattoan.py` tiếp nhận dữ liệu đã chuẩn hóa, chạy giải thuật và ghi nhận kết quả cùng các thông số hiệu năng (thời gian chạy, số bước lặp).
4. **Hiển thị kết quả (Output):** Kết quả được định dạng lại qua `tienich.py` và trả về giao diện (`app.py` / `main.py`) để hiển thị trực quan cho người dùng.

---

## 4. Cấu trúc thư mục

Cấu trúc thực tế của kho lưu trữ `ttud-group/main`:

```text
ttud-group/
├── app.py              # (~14.9 KB) Điểm khởi chạy giao diện ứng dụng chính (Web/GUI)
├── main.py             # (~15.0 KB) Điểm khởi chạy chương trình chính / kịch bản kiểm thử
├── thuattoan.py        # (~3.8 KB)  Mô-đun cài đặt các thuật toán cốt lõi
├── tienich.py          # (~1.5 KB)  Mô-đun hàm tiện ích, đọc/ghi và xử lý dữ liệu
├── __pycache__/        # Thư mục bytecode biên dịch tự động của Python 3.14
└── README.md           # Tài liệu hướng dẫn và mô tả kiến trúc hệ thống
```

---

## 5. Yêu cầu hệ thống & Cài đặt

### Yêu cầu môi trường
- **Ngôn ngữ:** Python `3.14` trở lên (tương thích với bytecode `cpython-314` của dự án; có thể chạy trên Python `3.10+` nếu không dùng cú pháp đặc thù của 3.14).
- **Công cụ quản lý gói:** `pip` và `venv`.
- **Hệ điều hành:** Windows, macOS hoặc Linux.

### Các bước cài đặt

**Bước 1: Sao chép (Clone) kho lưu trữ về máy**
```bash
git clone https://github.com/<ten-tai-khoan-hoac-to-chuc>/ttud-group.git
cd ttud-group
```

**Bước 2: Tạo và kích hoạt môi trường ảo (Khuyến nghị)**
```bash
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt trên Windows (PowerShell / CMD)
.venv\Scripts\activate

# Kích hoạt trên macOS / Linux
source .venv/bin/activate
```

**Bước 3: Cài đặt các thư viện phụ thuộc**
Nếu dự án có sử dụng thư viện bên thứ ba (ví dụ: `streamlit`, `flask`, `numpy`, `matplotlib`, `networkx`, `customtkinter`, v.v.), hãy cài đặt bằng lệnh:
```bash
# Nếu đã có tệp requirements.txt:
pip install -r requirements.txt

# Hoặc cài đặt thủ công các thư viện dự án sử dụng:
pip install [ten_thu_vien_1] [ten_thu_vien_2]
```

---

## 6. Hướng dẫn sử dụng

### Cách 1: Chạy ứng dụng qua `app.py`
*(Dành cho chế độ giao diện ứng dụng / Web App)*
```bash
# Nếu app.py dùng Python thuần / Tkinter / Flask:
python app.py

# Nếu app.py dùng Streamlit:
streamlit run app.py
```

### Cách 2: Chạy chương trình qua `main.py`
*(Dành cho chế độ thực thi chính / CLI / Desktop GUI)*
```bash
python main.py
```

## 7. Chi tiết các mô-đun & Thuật toán

### 7.1. Mô-đun `thuattoan.py` (~3.8 KB)
Chứa toàn bộ phần cài đặt logic giải thuật.

### 7.2. Mô-đun `tienich.py` (~1.5 KB)
Cung cấp các hàm phụ trợ giúp tách biệt phần xử lý I/O khỏi lõi thuật toán.
- **Chức năng chính:**
  - Đọc và phân tích cú pháp (parse) dữ liệu đầu vào.
  - Kiểm tra ràng buộc dữ liệu (input validation).
  - Đo thời gian thực thi hoặc định dạng chuỗi kết quả.

### 7.3. Mô-đun `app.py` (~14.9 KB) & `main.py` (~15.0 KB)
- **`app.py`:** Quản lý luồng tương tác người dùng, nhận tham số cấu hình, gọi hàm từ `thuattoan.py` và hiển thị kết quả trực quan.
- **`main.py`:** Điều phối luồng chạy chính của chương trình, xử lý sự kiện giao diện hoặc chạy bộ kịch bản kiểm thử tự động.


