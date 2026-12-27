# Dự đoán trước khi chạy thí nghiệm (`report/du_doan.md`)

> Tệp này ghi nhận các giả thuyết số học của nhóm **trước khi tiến hành đo đạc đầy đủ** trên hệ thống 10 bài toán chuẩn (Bước 2 trong khung 6 bước bắt buộc), làm mốc đối chiếu trung thực cho Mục 8 của báo cáo.

---

## 1. Dự đoán tổng quát về cơ chế số học

1. **Khi hậu nghiệm cô đặc trong không gian chiều thấp ($d = 2$): `ABC-OASIS` thắng rõ rệt `REJ-ABC`.**
   - *Bài toán dự đoán*: `P03_Gaussian_Mean_Variance`, `P06_Gaussian_Mixture`, `P07_Two_Moons`, `P14_Lotka_Volterra`.
   - *Lý do số học*: Hậu nghiệm chỉ chiếm một phần nhỏ ($< 25\%$) diện tích hộp tiên nghiệm $\Omega$. Khi Giai đoạn 1 dùng $\alpha_1 \le 40\%$ ngân sách để học biên SVM $\psi_N(\theta) = 0$, Giai đoạn 2 loại bỏ miễn phí phần lớn miền tiên nghiệm vô ích nên hệ số tăng số mẫu chấp nhận xấp xỉ:
     $$G \approx \frac{(1 - \alpha_1)\,\text{region\_mass}}{\text{region\_frac}} \gg 1.$$
   - *Kỳ vọng định lượng*: Số mẫu chấp nhận `n_acc` tăng gấp **3× đến 6×**, giúp giảm phương sai Monte Carlo và cải thiện `C2ST` trên các bài toán 2D.

2. **Khi hậu nghiệm trải rộng trong 1D ($d = 1$): chênh lệch `C2ST` rất nhỏ.**
   - *Bài toán dự đoán*: `P01_Bernoulli_Beta`, `P02_Gaussian_Mean`, `P09_HMM`.
   - *Lý do số học*: Tỷ lệ chấp nhận tự nhiên của `REJ-ABC` ở 1D vốn đã cao và chi phí nén thể tích thấp (`region_frac ≈ 0.4–0.6`), trong khi chi phí huấn luyện SVM + giải `SLSQP` sẽ làm thời gian chạy tường (wall-clock time) của `ABC-OASIS` lớn hơn nhiều lần so với `REJ-ABC` trên simulator nhẹ.
   - Riêng với `P09_HMM`, vì thống kê số lần chuyển trạng thái $S(x)$ **không phải thống kê đủ**, dự đoán cả hai thuật toán sẽ bão hòa ở cùng một ngưỡng `C2ST > 0.60` dù tăng $B$ lên $10{,}000$.

3. **Dự đoán về thí nghiệm nghịch (trường hợp `ABC-OASIS` THUA `REJ-ABC`):**
   - **Thí nghiệm nghịch 1 — Tiên nghiệm Gaussian không bị chặn trong không gian 10D (`P04_Gaussian_Linear`)**:
     - *Dự đoán*: `ABC-OASIS` sẽ có `n_acc` **ít hơn** `REJ-ABC` ($G < 1$) và `C2ST` kém hơn hoặc tương đương.
     - *Nguyên nhân số học*: Khi lấy mẫu khởi tạo LHS trên siêu lập phương $[-3.5\sigma, 3.5\sigma]^{10}$, phần lớn điểm LHS rơi vào vùng góc xa ($\|\theta\| \approx 6.4\sigma$), trong khi khối lượng tiên nghiệm Gaussian tập trung gần tâm ($\|\theta\| \approx 3.16\sigma$). Ngưỡng phân vị $\delta$ vì vậy quá rộng (`region_frac > 0.80`), không nén được thể tích tiên nghiệm nhưng vẫn mất 20%–40% ngân sách cho Giai đoạn 1.
   - **Thí nghiệm nghịch 2 — Hậu nghiệm đa mode tách rời trong không gian 5D (`P10_SLCP`)**:
     - *Dự đoán*: `ABC-OASIS` sẽ có `C2ST` **kém hơn** `REJ-ABC` dù có thể thu nhiều mẫu hơn.
     - *Nguyên nhân số học*: Do 4 mode đối xứng $(\pm \theta_3, \pm \theta_4)$ tách rời trong $[-3, 3]^5$, ngân sách 50–250 điểm học chủ động bám biên không đủ bao phủ toàn cục cả 4 hốc nghiệm (`region_mass << 1`), gây ra **sai lệch cắt cụt (Truncation Bias)** vĩnh viễn ở Giai đoạn 2.

4. **Dự đoán về bậc độ phức tạp thực nghiệm (Tiêu chí T4):**
   - Với `REJ-ABC`: thời gian chạy trên 1 lần mô phỏng là hằng số nên độ dốc hồi quy log-log của thời gian theo ngân sách $B$ sẽ xấp xỉ **$\alpha \approx 1.0$** ($\mathcal{O}(B)$).
   - Với `ABC-OASIS`: thời gian Giai đoạn 1 bị chi phối bởi vòng lặp huấn luyện SVM ($\mathcal{O}(N_1^3)$ mỗi bước, tổng $\mathcal{O}(N_1^4)$ khi $N_1 = \min(N_{\max}, 0.4 B / K)$ chưa chạm trần) nên ở ngân sách nhỏ độ dốc thời gian sẽ **lớn hơn $1$**, sau đó chững lại khi $N_1$ chạm trần `max_total`.
