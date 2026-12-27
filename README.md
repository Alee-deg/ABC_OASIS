# Đồ án cuối kỳ: So sánh hiệu năng giữa `ABC_Rejection` và `ABC_OASIS`

- **Học phần**: Phương pháp số cho Khoa học Dữ liệu — Khoa Toán – Tin học, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM
- **Đề tài**: Ước lượng phân phối hậu nghiệm không cần hàm hợp lý — Đối sánh thuật toán **`ABC_Rejection` (`REJ-ABC`)** và **`ABC_OASIS` hai giai đoạn** trên 10 bài toán chuẩn (1D đến 10D)
- **Sinh viên thực hiện**: **Lê Hoài Hậu** — MSSV: **24110158** (Nhóm 1 thành viên)

---

## 1. Thành viên thực hiện và phương án phụ trách

Chi tiết xem tại [`report/phan_cong.md`](report/phan_cong.md) (đồng bộ với `owners` trong [`config.yaml`](config.yaml) và trường `phu_trach=Le_Hoai_Hau_24110158` trong [`results/ket_qua.csv`](results/ket_qua.csv)):

| Họ và tên | MSSV | Tỷ lệ | Phương án số học & Thành phần phụ trách |
| :--- | :---: | :---: | :--- |
| **Lê Hoài Hậu** | **24110158** | 100% | Phụ trách toàn bộ **`REJ-ABC`** và **`ABC-OASIS` hai giai đoạn** (`src/oasis/`, `src/abc_si/`), 10 bài toán chuẩn (`experiments/`), `scripts/run_all.py`, kiểm thử `tests/`, sổ tay `NhomX_DoAn.ipynb` và báo cáo `report/NhomX_BaoCao.pdf` |

---

## 2. Cấu trúc kho mã nguồn (Tuân thủ Mục 4)

```text
ABC_Set_Inversion/
├── README.md                           # Hướng dẫn cài đặt, phiên bản thư viện, thời gian đo & kết quả chính
├── requirements.txt                    # Mọi gói kèm phiên bản kiểm chứng
├── config.yaml                         # Toàn bộ tham số thực nghiệm & hạt giống ngẫu nhiên (seed = 2026)
├── NhomX_DoAn.ipynb                    # Sổ tay Jupyter chạy lại từ đầu đến cuối (< 15 phút), chỉ gọi hàm từ src/
├── data/
│   └── README.md                       # Nguồn gốc, trích dẫn và giấy phép 10 mô hình sinh dữ liệu tổng hợp
├── src/
│   ├── oasis/                          # Thuật toán OASIS lõi (SVM RBF + tối ưu biên SLSQP)
│   └── abc_si/                         # base, algorithms, metrics, runner, plotting, analysis, registry, config_loader
├── experiments/                        # 10 bài toán chuẩn chia nhóm (mỗi bài có Functions/problem.py)
├── scripts/
│   └── run_all.py                      # Điểm vào duy nhất sinh lại toàn bộ thư mục results/
├── results/                            # Sinh lại hoàn toàn bằng scripts/run_all.py (không sửa tay)
│   ├── ket_qua.csv                     # Bảng kết quả chính 7 cột bắt buộc (400 dòng đo, Mục 5.3)
│   ├── main_result.png                 # ĐỒ THỊ KẾT QUẢ CHÍNH CỦA NHÓM
│   ├── complexity_scaling.png          # Độ dốc hồi quy log-log trên 4 kích cỡ ngân sách
│   ├── phan_tich_sai_so_va_ci.csv      # Tách nguồn sai số & khoảng tin cậy 95% Bootstrap
│   ├── do_phuc_tap.csv                 # Bậc độ phức tạp thời gian & bộ nhớ đỉnh đo được
│   ├── summary.csv, SUMMARY.txt, run_log.txt
│   └── figures/                        # Biểu đồ posterior & hội tụ của cả 10 bài toán
├── tests/
│   └── test_pipeline.py                # 4 kiểm thử tự động (dữ liệu, sai số tính tay, bất biến, bắt lỗi cố ý)
└── report/
    ├── NhomX_BaoCao.tex / .pdf         # Báo cáo cuối kỳ 8 mục bắt buộc (<= 10 trang)
    ├── du_doan.md                      # Dự đoán trước khi chạy thí nghiệm (Mục 6.7)
    ├── phan_cong.md                    # Tuyên bố phân công (Mục 3.4)
    ├── ABC_OASIS_Benchmark_Problems.tex / .pdf
    └── ABC_OASIS_Presentation.tex / .pdf
```

---

## 3. Thư viện & Phiên bản sử dụng cho phần thuật toán

Môi trường đã đo trong [`results/run_log.txt`](results/run_log.txt) (không truy cập mạng khi chạy):
- **Python**: `3.12.14`
- **NumPy**: `2.5.3` (tương thích `>=2.0`) — tính toán mảng vector hóa & bộ sinh ngẫu nhiên `np.random.default_rng`
- **SciPy**: `1.18.1` — tối ưu ràng buộc `scipy.optimize.minimize(method="SLSQP")`, `scipy.stats.{qmc, truncnorm, beta, t}`
- **scikit-learn**: `1.9.1` — `sklearn.svm.SVC(kernel="rbf")` trong OASIS; `MLPClassifier` 5-fold CV cho `C2ST`
- **Matplotlib**: `3.11.2` — xuất đồ thị kết quả
- **PyYAML**: `6.0.3` (kèm bộ đọc YAML dự phòng trong `src/abc_si/config_loader.py`)
- **Pytest**: `9.2.0` — chạy bộ kiểm thử tự động

---

## 4. Cách cài đặt & Cách chạy lại toàn bộ (1 lệnh duy nhất)

Từ thư mục gốc dự án:

```bash
pip install -r requirements.txt
python scripts/run_all.py --config config.yaml
pytest -q
```

### Thời gian chạy đã đo thực tế (trên CPU, `jobs = 5`, 10 bài × 4 ngân sách `[500, 1000, 3000, 10000]` × 5 quan sát)
- **`python scripts/run_all.py --config config.yaml`**: **399.66 giây (~6 phút 40 giây)** theo `results/run_log.txt` (dưới xa giới hạn 15 phút).
- **`pytest -q`**: **2.26 giây** (4/4 kiểm thử đạt, dưới xa giới hạn 3 phút).
- **Tính xác định**: Mọi hạt giống đọc từ `config.yaml` (`seed: 2026`); hai lần chạy cùng cấu hình cho `results/ket_qua.csv` giống hệt từng chữ số ở mọi cột ngoài `thoi_gian_s` và `bo_nho_byte`.

---

## 5. Kết quả chính & Hạn chế đã biết

- **Đồ thị kết quả chính**: [`results/main_result.png`](results/main_result.png) (trích xuất từ [`results/ket_qua.csv`](results/ket_qua.csv) và [`results/phan_tich_sai_so_va_ci.csv`](results/phan_tich_sai_so_va_ci.csv) tại $B = 10{,}000$).
- **Phát hiện chính**: `ABC-OASIS` tăng số mẫu hậu nghiệm hợp lệ trên **9/10 bài toán** tại $B = 10{,}000$, đạt hệ số tăng tốc cao nhất trên các bài toán 2D hậu nghiệm cô đặc (`P07_Two_Moons`: **6.072×**, `C2ST` giảm từ `0.8887` xuống `0.8650`; `P14_Lotka_Volterra`: **5.787×**; `P06_Gaussian_Mixture`: **5.269×**; `P03`: **3.959×**) và hộp đều 10D (`P05`: **2.957×**).
- **Hạn chế đã biết**: (1) **Truncation Bias** khi biên cứng SVM $\psi_N(\theta) \ge 0$ cắt mất một phần mode hoặc đuôi hậu nghiệm (lộ rõ trên thí nghiệm nghịch `P10_SLCP` 5D với `truncation_loss = 0.4598`); (2) không nén được thể tích khi khởi tạo LHS trên hộp 10D cho tiên nghiệm Gaussian không bị chặn (`P04`, `region_frac = 0.9118`); (3) overhead huấn luyện SVM + `SLSQP` vài giây chỉ kinh tế khi simulator thật tốn chi phí tính toán đáng kể.
