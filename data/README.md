# Nguồn gốc dữ liệu & Mô hình đầu vào (`data/`)

Đồ án sử dụng **10 mô hình sinh dữ liệu tổng hợp chuẩn (Synthetic Simulation-Based Inference Benchmarks)** — không chứa tệp nhị phân lớn và **không truy cập mạng khi chạy**. Mọi mẫu quan sát $(\theta_{\text{true}}, x_{\text{obs}})$ và hậu nghiệm đối chứng đều được sinh **hoàn toàn xác định (deterministic)** từ hạt giống `project.seed` trong [`config.yaml`](../config.yaml).

## Nguồn gốc và giấy phép của các bài toán chuẩn

1. **Nhóm bài toán `sbibm`** (`P04_Gaussian_Linear`, `P05_Gaussian_Linear_Uniform`, `P06_Gaussian_Mixture`, `P07_Two_Moons`, `P10_SLCP`):
   - **Nguồn gốc**: Lueckmann, J.-M., Boelts, J., Greenberg, D. S., Gonçalves, P. J., & Macke, J. H. (2021). *Benchmarking Simulation-Based Inference*. AISTATS 2021 (arXiv:2101.04653).
   - **Giấy phép gốc**: MIT License (`sbi-benchmark/sbibm`). Các phương trình mô phỏng và bộ sinh hậu nghiệm đối chứng trong dự án được cài đặt trực tiếp bằng NumPy/SciPy từ đặc tả toán học của bài báo.

2. **Mô hình hệ động lực Lotka–Volterra** (`P14_Lotka_Volterra`):
   - **Nguồn gốc**: Toni, T., Welch, D., Strelkowa, N., Ipsen, A., & Stumpf, M. P. H. (2009). *Approximate Bayesian computation scheme for parameter inference and model selection in dynamical systems*. Journal of the Royal Society Interface, 6(31), 187–202.
   - **Giấy phép**: Đặc tả hệ phương trình vi phân chuẩn mở trong tài liệu học thuật; cài đặt bằng bộ tích phân RK4 vector hóa trong `experiments/Group4_Latent_Dynamical/P14_Lotka_Volterra/Functions/problem.py`.

3. **Mô hình Markov ẩn lưỡng ổn định** (`P09_HMM`):
   - **Nguồn gốc**: Sunnåker, M., Busetto, A. G., Numminen, E., Corander, J., Foll, M., & Dessimoz, C. (2013). *Approximate Bayesian Computation*. PLoS Computational Biology, 9(1), e1002803 (CC-BY 4.0).

4. **Các mô hình giải tích cơ sở** (`P01_Bernoulli_Beta`, `P02_Gaussian_Mean`, `P03_Gaussian_Mean_Variance`):
   - **Nguồn gốc**: Các bài toán kiểm chứng giải tích kinh điển trong suy luận Bayes (liên hợp Beta–Binomial, Gaussian–Gaussian và Gaussian 2 tham số trong tài liệu gói R `abc`).

5. **Thuật toán OASIS lõi** (`src/oasis/`):
   - **Nguồn gốc**: Nguyen, M. D., et al. (2021). *OASIS: Optimization-based Active learning for Set Inversion with Support vector machine* (arXiv:2105.15024).
