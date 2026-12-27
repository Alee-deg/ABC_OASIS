"""Configuration dataclasses for the OASIS framework.

Responsibility:
    Centralizes all hyperparameters and runtime settings for:
    - Kernel & SVM empirical error calibration (Equation 3 & 4, Lemma 2.1)
    - Sequential Quadratic Programming manifold projection (Equation 5)
    - Active learning loop orchestration (Algorithm 2.1)
"""

from __future__ import annotations
# Bật chế độ trì hoãn đánh giá type annotations (cho phép dùng kiểu dữ liệu chuỗi/tự tham chiếu linh hoạt hơn)

from dataclasses import dataclass, field
# Nhập decorator @dataclass để tự sinh __init__, __repr__, __eq__ và field() để khai báo giá trị mặc định dạng factory cho đối tượng khả biến
from typing import Any, Callable, Literal, Optional, Sequence
# Nhập các kiểu gợi ý (type hints): Any (bất kỳ kiểu nào), Callable (hàm callback), Literal (tập hằng số cố định), Optional (có thể None), Sequence (list/tuple/...)

SamplingStrategy = Literal["uniform", "lhs", "sobol"]  # => SamplingStrategy nhận định nghĩa kiểu chỉ cho phép 1 trong 3 chuỗi: "uniform", "lhs", "sobol"
# Khai báo bí danh kiểu cho chiến lược lấy mẫu trên miền Omega; ví dụ giá trị hợp lệ: "uniform" (đều ngẫu nhiên), "lhs" (Latin Hypercube), "sobol" (chuỗi giả ngẫu nhiên Sobol phủ đều)
KernelType = Literal["grbf", "poly", "matern32", "matern52", "laplacian", "custom"]  # => KernelType nhận định nghĩa kiểu gồm 6 tên kernel hợp lệ
# Khai báo bí danh kiểu cho loại hàm nhân SVM; ví dụ giá trị hợp lệ: "grbf" (Gaussian RBF mặc định), "poly" (đa thức), "matern32", "matern52", "laplacian", hoặc "custom" (tự định nghĩa)


@dataclass
# Decorator tự động sinh hàm khởi tạo __init__ với các tham số tương ứng các trường bên dưới và tự gọi __post_init__ ngay sau khi khởi tạo
class KernelConfig:
    # Khai báo lớp cấu hình cho hàm nhân (kernel) và quá trình hiệu chuẩn tham số gamma của SVM (Phương trình 3, 4 và Bổ đề 2.1)
    """Configuration for SVM kernel and adaptive parameter calibration.

    Note on GRBF parameterization:
        In Equation (4) of Nguyen et al. (2021), the Gaussian RBF kernel is written
        with variance parameter sigma^2: K(x, y) = exp(-||x - y||^2 / (2 * sigma^2)).
        In Section 2.2 (page 5) and scikit-learn's SVC, the inverse-width rate
        `gamma = 1 / (2 * sigma^2)` is calibrated by starting from a small value
        (wide, smooth Gaussian) and increasing `gamma` until the empirical
        classification error on the current sample set drops to zero (guaranteed
        for disjoint finite sets by Steinwart's universality result, Lemma 2.1).
    """

    kernel_type: KernelType = "grbf"  # => kernel_type nhận mặc định: "grbf"
    # Khai báo loại hàm nhân dùng cho SVM; ví dụ có thể nhận: "grbf" (Gaussian RBF mượt, phổ biến nhất), "matern52", "poly", "custom"
    gamma_min: float = 0.5  # => gamma_min nhận mặc định: 0.5
    # Khai báo giá trị khởi đầu nhỏ nhất của gamma (= 1 / (2*sigma^2)) khi hiệu chuẩn; gamma nhỏ tạo biên mượt rộng; ví dụ có thể nhận: 0.1, 0.5, 1.0
    gamma_max: float = 25.0  # => gamma_max nhận mặc định: 25.0
    # Khai báo ngưỡng trên lớn nhất của gamma khi tăng dần để ép sai số thực nghiệm về 0; ví dụ có thể nhận: 10.0, 25.0, 100.0
    gamma_multiplier: float = 1.5  # => gamma_multiplier nhận mặc định: 1.5
    # Khai báo hệ số nhân bước nhảy khi quét gamma theo cấp số nhân (g -> g * multiplier, ví dụ 0.5 -> 0.75 -> 1.125 ...); ví dụ có thể nhận: 1.25, 1.5, 2.0
    gamma_candidates: Optional[Sequence[float]] = None  # => gamma_candidates nhận mặc định: None
    # Khai báo danh sách các giá trị gamma ứng viên cố định do người dùng tự chỉ định (nếu khác None sẽ bỏ qua gamma_min/max/multiplier); ví dụ có thể nhận: None hoặc [0.5, 1.0, 2.0, 5.0, 10.0]
    refine_gamma: bool = False  # => refine_gamma nhận mặc định: False
    # Khai báo cờ bật/tắt tinh chỉnh mịn gamma bằng tìm kiếm nhị phân giữa hai mốc liên tiếp sau khi tìm thấy gamma đầu tiên có sai số = 0; ví dụ có thể nhận: False hoặc True
    refine_steps: int = 5  # => refine_steps nhận mặc định: 5
    # Khai báo số bước chia đôi khi tinh chỉnh mịn gamma (chỉ có tác dụng khi refine_gamma=True); ví dụ có thể nhận: 3, 5, 10
    warm_start_gamma: bool = False  # => warm_start_gamma nhận mặc định: False
    # Khai báo cờ dùng lại gamma từ vòng lặp trước làm điểm bắt đầu để tiết kiệm thời gian hiệu chuẩn (nhưng có thể làm biên bớt mượt); ví dụ có thể nhận: False hoặc True
    C: float = 1e5  # => C nhận mặc định: 100000.0 (1e5)
    # Khai báo hệ số phạt vi phạm lề của SVM (tương ứng hằng số L lớn trong Phương trình 3 để ép hard-margin gần như không có lỗi phân loại); ví dụ có thể nhận: 1e3, 1e5, 1e6
    svm_max_iter: int = 20000  # => svm_max_iter nhận mặc định: 20000
    # Khai báo số vòng lặp tối đa cho bộ giải SMO bên trong scikit-learn SVC; ví dụ có thể nhận: 10000, 20000, -1 (không giới hạn)
    tol_empirical_error: float = 0.0  # => tol_empirical_error nhận mặc định: 0.0
    # Khai báo ngưỡng sai số thực nghiệm chấp nhận được khi dừng tăng gamma (0.0 nghĩa là yêu cầu phân loại đúng 100% tập mẫu hiện tại); ví dụ có thể nhận: 0.0, 0.005, 0.01
    # Optional parameters for non-GRBF kernels
    degree: int = 3  # => degree nhận mặc định: 3
    # Khai báo bậc đa thức d cho kernel đa thức (chỉ dùng khi kernel_type="poly"); ví dụ có thể nhận: 2, 3, 4
    coef0: float = 1.0  # => coef0 nhận mặc định: 1.0
    # Khai báo hằng số tự do c_0 trong kernel đa thức (gamma * <x, y> + coef0)^degree; ví dụ có thể nhận: 0.0, 1.0, 2.5
    custom_kernel: Optional[Any] = None  # => custom_kernel nhận mặc định: None
    # Khai báo đối tượng hàm nhân tùy biến kế thừa BaseKernel (bắt buộc cung cấp khi kernel_type="custom"); ví dụ có thể nhận: None hoặc CustomKernel(fn, grad_fn)

    def __post_init__(self) -> None:
        # Khai báo hàm kiểm tra tính hợp lệ của các tham số ngay sau khi KernelConfig(...) được khởi tạo.
        # Ví dụ truyền vào: self = KernelConfig(gamma_min=0.5, gamma_max=25.0, gamma_multiplier=1.5, C=1e5) -> hợp lệ, trả về None
        # Ví dụ lỗi: KernelConfig(gamma_min=-1.0) -> ném ValueError("gamma_min must be strictly positive.")
        if self.gamma_min <= 0:
            # Kiểm tra gamma_min phải dương nghiêm ngặt (> 0) vì gamma = 1/(2*sigma^2) > 0
            raise ValueError("gamma_min must be strictly positive.")
            # Ném ngoại lệ ValueError nếu gamma_min <= 0
        if self.gamma_max < self.gamma_min:
            # Kiểm tra cận trên gamma_max không được nhỏ hơn cận dưới gamma_min
            raise ValueError("gamma_max must be >= gamma_min.")
            # Ném ngoại lệ ValueError nếu khoảng [gamma_min, gamma_max] bị ngược
        if self.gamma_multiplier <= 1.0 and self.gamma_candidates is None:
            # Kiểm tra nếu không truyền danh sách gamma_candidates thì hệ số nhân phải > 1.0 để vòng lặp quét gamma có thể tăng tiến và kết thúc
            raise ValueError("gamma_multiplier must be > 1.0 when gamma_candidates is None.")
            # Ném ngoại lệ ValueError tránh vòng lặp vô hạn khi gamma không tăng
        if self.C <= 0:
            # Kiểm tra hệ số phạt C của SVM phải là số dương
            raise ValueError("SVM regularization bound C (L in Eq. 3) must be positive.")
            # Ném ngoại lệ ValueError nếu C <= 0


@dataclass
# Decorator tự động sinh hàm khởi tạo và gọi __post_init__ kiểm tra cấu hình cho bộ tối ưu chiếu đa tạp
class OptimizerConfig:
    # Khai báo lớp cấu hình cho bài toán con chiếu điểm lên biên đa tạp psi_n(x) = 0 (Phương trình 5) bằng SQP / SLSQP
    """Configuration for solving the manifold projection subproblem (Equation 5):
        minimize ||x - x_0||_2   subject to   psi_n(x) = 0,  x in Omega
    via Sequential Quadratic Programming (SQP / SLSQP).
    """

    method: str = "SLSQP"  # => method nhận mặc định: "SLSQP"
    # Khai báo tên thuật toán tối ưu có ràng buộc truyền vào scipy.optimize.minimize; ví dụ có thể nhận: "SLSQP", "trust-constr"
    ftol: float = 1e-9  # => ftol nhận mặc định: 1e-9
    # Khai báo ngưỡng hội tụ sai số hàm mục tiêu cho bộ giải SLSQP (càng nhỏ càng chính xác); ví dụ có thể nhận: 1e-6, 1e-9, 1e-12
    maxiter: int = 200  # => maxiter nhận mặc định: 200
    # Khai báo số vòng lặp tối đa cho mỗi lần chạy tối ưu SQP; ví dụ có thể nhận: 100, 200, 500
    manifold_tol: float = 1e-4  # => manifold_tol nhận mặc định: 1e-4
    # Khai báo sai số tối đa cho phép của |psi_n(x^*)| để coi điểm chiếu x^* thực sự nằm trên biên đa tạp psi_n(x) = 0; ví dụ có thể nhận: 1e-3, 1e-4, 1e-5
    min_sample_distance: float = 5e-4  # => min_sample_distance nhận mặc định: 5e-4 (0.0005)
    # Khai báo khoảng cách tối thiểu giữa điểm truy vấn mới với mọi điểm đã có để tránh lấy trùng điểm (trong tọa độ làm việc); ví dụ có thể nhận: 1e-4, 5e-4, 1e-2
    max_retries: int = 12  # => max_retries nhận mặc định: 12
    # Khai báo số lần thử lại tối đa với các điểm neo x_0 mới nếu SQP không hội tụ hoặc điểm chiếu bị trùng lặp; ví dụ có thể nhận: 5, 12, 25
    use_bisection_warmstart: bool = True  # => use_bisection_warmstart nhận mặc định: True
    # Khai báo cờ bật/tắt khởi tạo ấm bằng chia đôi dây cung giữa hai điểm trái dấu khi điểm neo x_0 rơi vào vùng gradient triệt tiêu của kernel RBF; ví dụ có thể nhận: True hoặc False
    bisection_steps: int = 25  # => bisection_steps nhận mặc định: 25
    # Khai báo số bước chia đôi đoạn thẳng khi tìm điểm khởi tạo xấp xỉ trên biên psi_n(z) ~ 0 (25 bước cho độ chính xác ~2^-25); ví dụ có thể nhận: 15, 25, 40

    def __post_init__(self) -> None:
        # Khai báo hàm kiểm tra tính hợp lệ của các tham số ngay sau khi khởi tạo OptimizerConfig(...).
        # Ví dụ truyền vào: self = OptimizerConfig(maxiter=200, manifold_tol=1e-4, max_retries=12) -> hợp lệ, trả về None
        # Ví dụ lỗi: OptimizerConfig(maxiter=0) -> ném ValueError("maxiter must be >= 1.")
        if self.maxiter < 1:
            # Kiểm tra số vòng lặp tối đa của bộ tối ưu phải ít nhất bằng 1
            raise ValueError("maxiter must be >= 1.")
            # Ném ngoại lệ ValueError nếu maxiter < 1
        if self.manifold_tol <= 0:
            # Kiểm tra sai số ràng buộc biên manifold_tol phải lớn hơn 0
            raise ValueError("manifold_tol must be > 0.")
            # Ném ngoại lệ ValueError nếu manifold_tol <= 0
        if self.max_retries < 1:
            # Kiểm tra số lần thử lại phải ít nhất là 1 để thuật toán có thể chạy tối thiểu 1 lần chiếu
            raise ValueError("max_retries must be >= 1.")
            # Ném ngoại lệ ValueError nếu max_retries < 1


@dataclass
# Decorator tự động sinh hàm khởi tạo cho lớp cấu hình tổng thể OASISConfig và kích hoạt __post_init__ kiểm tra điều kiện
class OASISConfig:
    # Khai báo lớp cấu hình trung tâm cho toàn bộ Thuật toán 2.1 (OASIS), gom chung cài đặt vòng lặp học chủ động, kernel SVM và bộ tối ưu SQP
    """Master configuration for Algorithm 2.1 (OASIS).

    Attributes:
        n_initial: Number of initial passive samples `k`.
        n_total: Total sample budget `N` (`N - k` active samples will be queried).
        init_sampling: Strategy for generating the initial `k` points on `Omega`.
        query_sampling: Strategy for drawing random anchor points `x_0` on `Omega`.
        batch_size: Number of active samples queried per SVM fit (`1` matches exact
            sequential Algorithm 2.1; `>1` enables batch/parallel forward evaluations).
        exploration_rate: Probability in `[0, 1)` of drawing a pure exploratory sample
            instead of projecting onto `psi_n(x) = 0` (`0.0` = pure aggressive OASIS).
        normalize_domain: Whether to internally map the domain bounding box to `[-1, 1]^s`
            for coordinate scale invariance across physical dimensions.
        max_init_attempts: Maximum additional sampling rounds if all initial `k` samples
            fall into a single class (+1 or -1).
        random_state: Optional seed for reproducibility.
        verbose: Whether to print progress updates during active learning.
        log_interval: Iteration interval for progress logging when `verbose=True`.
        kernel: Kernel and SVM calibration settings.
        optimizer: SQP manifold projection settings.
    """

    n_initial: int = 100  # => n_initial nhận mặc định: 100
    # Khai báo số lượng mẫu thụ động ban đầu k được lấy trước khi bắt đầu vòng lặp học chủ động; ví dụ có thể nhận: 20, 100, 250
    n_total: int = 500  # => n_total nhận mặc định: 500
    # Khai báo tổng ngân sách mẫu N (số mẫu học chủ động thêm sẽ là N - k = 400); ví dụ có thể nhận: 200, 500, 1500
    init_sampling: SamplingStrategy = "uniform"  # => init_sampling nhận mặc định: "uniform"
    # Khai báo chiến lược lấy mẫu cho k điểm khởi tạo ban đầu trên Omega; ví dụ có thể nhận: "uniform", "lhs", "sobol"
    query_sampling: SamplingStrategy = "uniform"  # => query_sampling nhận mặc định: "uniform"
    # Khai báo chiến lược rút các điểm neo ngẫu nhiên x_0 trong mỗi bước học chủ động; ví dụ có thể nhận: "uniform", "lhs", "sobol"
    batch_size: int = 1  # => batch_size nhận mặc định: 1
    # Khai báo số điểm mới được truy vấn sau mỗi lần huấn luyện SVM (1 = đúng tuần tự Thuật toán 2.1; >1 = truy vấn theo lô tăng tốc đánh giá song song); ví dụ có thể nhận: 1, 4, 8
    exploration_rate: float = 0.0  # => exploration_rate nhận mặc định: 0.0
    # Khai báo xác suất trong [0, 1) chọn mẫu thăm dò ngẫu nhiên thay vì chiếu lên biên (0.0 = OASIS thuần túy, 0.05-0.1 = tránh bỏ sót thành phần rời rạc của P); ví dụ có thể nhận: 0.0, 0.05, 0.1
    normalize_domain: bool = True  # => normalize_domain nhận mặc định: True
    # Khai báo cờ tự động ánh xạ hình hộp bao của miền Omega về [-1, 1]^s giúp SVM và SQP bất biến với thang đo vật lý khác nhau giữa các chiều; ví dụ có thể nhận: True hoặc False
    max_init_attempts: int = 20  # => max_init_attempts nhận mặc định: 20
    # Khai báo số vòng lấy mẫu Sobol bổ sung tối đa nếu k mẫu ban đầu chỉ rơi vào duy nhất một lớp (+1 hoặc -1); ví dụ có thể nhận: 10, 20, 50
    random_state: Optional[int] = None  # => random_state nhận mặc định: None
    # Khai báo hạt giống ngẫu nhiên (seed) để tái lập kết quả giống hệt nhau giữa các lần chạy; ví dụ có thể nhận: None, 0, 42, 2026
    verbose: bool = False  # => verbose nhận mặc định: False
    # Khai báo cờ bật/tắt việc in thông tin tiến trình học chủ động ra màn hình console; ví dụ có thể nhận: False hoặc True
    log_interval: int = 50  # => log_interval nhận mặc định: 50
    # Khai báo chu kỳ số mẫu giữa hai lần in log khi verbose=True (ví dụ mỗi 50 mẫu in 1 lần: n=150, 200, ...); ví dụ có thể nhận: 10, 50, 100
    kernel: KernelConfig = field(default_factory=KernelConfig)  # => kernel nhận mặc định: đối tượng KernelConfig() mới (kernel_type="grbf", gamma_min=0.5, gamma_max=25.0, ...)
    # Khai báo cấu hình con cho SVM và kernel (dùng default_factory để mỗi OASISConfig có một bản KernelConfig độc lập); ví dụ có thể nhận: KernelConfig(gamma_max=50.0, refine_gamma=True)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)  # => optimizer nhận mặc định: đối tượng OptimizerConfig() mới (method="SLSQP", maxiter=200, ...)
    # Khai báo cấu hình con cho bộ chiếu tối ưu SQP (dùng default_factory tránh dùng chung đối tượng giữa các instance); ví dụ có thể nhận: OptimizerConfig(maxiter=300, max_retries=20)
    callback: Optional[Callable[[int, Any], None]] = None  # => callback nhận mặc định: None
    # Khai báo hàm gọi lại tùy chọn được gọi sau mỗi điểm mới với chữ ký callback(n_samples, iteration_record) để theo dõi hoặc dừng sớm; ví dụ có thể nhận: None hoặc lambda n, rec: print(n, rec.gamma)

    def __post_init__(self) -> None:
        # Khai báo hàm kiểm tra tính hợp lệ của toàn bộ tham số ngay sau khi khởi tạo OASISConfig(...).
        # Ví dụ truyền vào: self = OASISConfig(n_initial=100, n_total=500, batch_size=1, exploration_rate=0.0) -> hợp lệ, trả về None
        # Ví dụ lỗi: OASISConfig(n_initial=100, n_total=50) -> ném ValueError("n_total (N) must be >= n_initial (k).")
        if self.n_initial < 2:
            # Kiểm tra số mẫu khởi tạo k phải ít nhất bằng 2 (cần tối thiểu 1 mẫu +1 và 1 mẫu -1 mới huấn luyện được SVM)
            raise ValueError("n_initial (k) must be at least 2.")
            # Ném ngoại lệ ValueError nếu n_initial < 2
        if self.n_total < self.n_initial:
            # Kiểm tra tổng ngân sách mẫu N không được nhỏ hơn số mẫu khởi tạo k
            raise ValueError("n_total (N) must be >= n_initial (k).")
            # Ném ngoại lệ ValueError nếu n_total < n_initial
        if self.batch_size < 1:
            # Kiểm tra kích thước lô truy vấn phải là số nguyên dương (>= 1)
            raise ValueError("batch_size must be >= 1.")
            # Ném ngoại lệ ValueError nếu batch_size < 1
        if not (0.0 <= self.exploration_rate < 1.0):
            # Kiểm tra xác suất thăm dò phải nằm trong nửa khoảng [0.0, 1.0) (không được âm và không bằng 1.0 để vẫn thực hiện học chủ động)
            raise ValueError("exploration_rate must be in [0.0, 1.0).")
            # Ném ngoại lệ ValueError nếu exploration_rate nằm ngoài [0.0, 1.0)
