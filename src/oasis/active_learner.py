"""Core OASIS Active Learning Framework for Set Inversion (Algorithm 2.1).

Responsibility:
    Orchestrates the OASIS active learning loop:
    1. Initializes starting samples `{x_1, ..., x_k}` and labels `{y_1, ..., y_k}`
       (supporting user-provided seeds and automatic rare-class seeding).
    2. Iteratively calibrates `(gamma, beta_SVM)` for `psi_n(x) = 0` with zero
       empirical error, samples `x_0 in Omega`, projects onto `psi_n(x) = 0` via
       SQP (or explores with probability `exploration_rate`), queries the forward
       oracle `phi(x_{n+1})`, and updates the dataset until `n = N`.
    3. Exposes both an OOP estimator (`OASIS`) and a functional entry point
       (`solve_set_inversion`).
"""

from __future__ import annotations
# Bật tính năng trì hoãn đánh giá type annotations (giúp dùng kiểu dữ liệu chưa định nghĩa trước trong file)

import time
# Nhập module time chuẩn của Python để đo thời gian huấn luyện và đánh giá oracle
from dataclasses import dataclass, field
# Nhập decorator @dataclass để tạo lớp lưu dữ liệu tự động và field để cấu hình giá trị mặc định cho thuộc tính
from typing import Callable, List, Optional, Sequence, Tuple, Union
# Nhập các kiểu dữ liệu gợi ý (type hints) cho hàm, danh sách, giá trị tùy chọn, chuỗi, tuple và hợp kiểu

import numpy as np
# Nhập thư viện NumPy với bí danh np để xử lý mảng số học nhiều chiều

from .classifier import SVMManifoldClassifier
# Nhập lớp bộ phân loại SVM đa tạp (biểu diễn hàm quyết định psi_n(x) = 0) từ module classifier cùng gói
from .config import OASISConfig
# Nhập lớp cấu hình tổng thể OASISConfig chứa các siêu tham số của thuật toán OASIS
from .domain import BoxDomain, StateSpace
# Nhập lớp không gian trạng thái trừu tượng StateSpace và miền hình hộp BoxDomain
from .manifold_optimizer import ManifoldProjector
# Nhập lớp ManifoldProjector để chiếu điểm neo x_0 lên biên đa tạp psi_n(x) = 0 bằng tối ưu SQP
from .oracle import SetInversionOracle
# Nhập lớp oracle ánh xạ ngược phi(x) -> {-1, +1} từ module oracle
from .target_set import TargetSet
# Nhập lớp tập đích TargetSet (biểu diễn tập U trong bài toán P = F^{-1}(U))


@dataclass
# Decorator tự động sinh __init__, __repr__, __eq__ cho lớp lưu bản ghi thông số từng bước
class IterationRecord:
    # Khai báo lớp IterationRecord dùng để lưu nhật ký thông số tại mỗi bước học chủ động
    """Telemetry recorded at each active learning step."""

    step: int
    # Khai báo số thứ tự bước học chủ động; ví dụ có thể nhận: 1, 2, 50, 400
    n_samples: int
    # Khai báo tổng số mẫu hiện có sau bước này; ví dụ có thể nhận: 101, 102, 500
    gamma: float
    # Khai báo tham số độ rộng ngược gamma của kernel SVM tại bước này; ví dụ có thể nhận: 0.5, 1.125, 3.8
    empirical_error: float
    # Khai báo sai số thực nghiệm trên tập huấn luyện hiện tại; ví dụ có thể nhận: 0.0, 0.01
    n_support_vectors: int
    # Khai báo số lượng vector hỗ trợ (support vectors) của mô hình SVM; ví dụ có thể nhận: 24, 68, 120
    psi_at_query: float
    # Khai báo giá trị hàm quyết định psi_n(x) tại điểm truy vấn mới; ví dụ có thể nhận: 1.2e-6, -4.5e-5, 0.32
    projection_distance: float
    # Khai báo khoảng cách Euclid ||x^* - x_0||_2 từ điểm neo x_0 tới điểm chiếu x^*; ví dụ có thể nhận: 0.42, 1.15, 0.0
    converged: bool
    # Khai báo trạng thái hội tụ của bộ tối ưu chiếu SQP; ví dụ có thể nhận: True hoặc False
    used_warmstart: bool
    # Khai báo có sử dụng khởi tạo ấm bằng chia đôi dây cung (bisection warm-start) hay không; ví dụ có thể nhận: True hoặc False
    is_exploratory: bool
    # Khai báo điểm truy vấn là mẫu thăm dò ngẫu nhiên (True) hay mẫu chiếu lên biên (False); ví dụ có thể nhận: False hoặc True
    label: int
    # Khai báo nhãn oracle trả về cho điểm vừa truy vấn; ví dụ có thể nhận: +1 hoặc -1


@dataclass
# Decorator tự động sinh các phương thức khởi tạo/hiển thị cho lớp kết quả OASISResult
class OASISResult:
    # Khai báo lớp OASISResult đóng gói toàn bộ kết quả trả về sau khi chạy OASIS.fit()
    """Output returned by Algorithm 2.1 (`OASIS.fit`)."""

    X: np.ndarray
    # Khai báo mảng tọa độ tất cả N điểm mẫu shape (N, s); ví dụ có thể nhận: np.array([[0.1, -0.5], [0.8, 0.2], ...]) shape (500, 2)
    y: np.ndarray
    # Khai báo mảng nhãn nhị phân tương ứng của N điểm shape (N,); ví dụ có thể nhận: np.array([1, -1, 1, ...]) shape (500,)
    n_initial: int
    # Khai báo số lượng mẫu thụ động ban đầu k; ví dụ có thể nhận: 100
    classifier: SVMManifoldClassifier
    # Khai báo đối tượng bộ phân loại SVM cuối cùng psi_N đã huấn luyện; ví dụ có thể nhận: SVMManifoldClassifier(gamma_=2.53, ...)
    training_time: float
    # Khai báo tổng thời gian huấn luyện tính bằng giây; ví dụ có thể nhận: 3.452
    oracle_evaluations: int
    # Khai báo tổng số lần đã gọi hàm oracle để đánh giá nhãn; ví dụ có thể nhận: 500
    oracle_time: float
    # Khai báo tổng thời gian tiêu tốn cho việc đánh giá oracle (giây); ví dụ có thể nhận: 0.128
    history: List[IterationRecord] = field(default_factory=list)  # => history nhận mặc định: [] (list rỗng mới cho mỗi instance)
    # Khai báo danh sách các bản ghi IterationRecord qua từng bước; ví dụ có thể nhận: [IterationRecord(step=1, ...), IterationRecord(step=2, ...)]

    @property
    # Biến phương thức X_initial thành thuộc tính chỉ đọc (truy cập như result.X_initial)
    def X_initial(self) -> np.ndarray:
        # Khai báo thuộc tính trích xuất k mẫu khởi tạo ban đầu.
        # Ví dụ truyền vào: self (với self.X shape (500, 2), self.n_initial = 100)
        # Kết quả trả về: np.ndarray shape (100, 2), ví dụ np.array([[0.12, -0.45], ..., [1.30, 0.88]])
        """Initial passive samples `{x_1, ..., x_k}`."""
        return self.X[: self.n_initial]
        # Cắt và trả về n_initial hàng đầu tiên của ma trận self.X

    @property
    # Biến phương thức y_initial thành thuộc tính chỉ đọc (truy cập như result.y_initial)
    def y_initial(self) -> np.ndarray:
        # Khai báo thuộc tính trích xuất nhãn của k mẫu khởi tạo ban đầu.
        # Ví dụ truyền vào: self (với self.y shape (500,), self.n_initial = 100)
        # Kết quả trả về: np.ndarray shape (100,), ví dụ np.array([1, -1, -1, ..., 1])
        """Labels of initial passive samples `{y_1, ..., y_k}`."""
        return self.y[: self.n_initial]
        # Cắt và trả về n_initial phần tử nhãn đầu tiên của mảng self.y

    @property
    # Biến phương thức X_active thành thuộc tính chỉ đọc (truy cập như result.X_active)
    def X_active(self) -> np.ndarray:
        # Khai báo thuộc tính trích xuất (N - k) điểm mẫu được truy vấn chủ động trên biên.
        # Ví dụ truyền vào: self (với self.X shape (500, 2), self.n_initial = 100)
        # Kết quả trả về: np.ndarray shape (400, 2), ví dụ np.array([[0.99, 0.14], ..., [-0.71, 0.70]])
        """Actively queried boundary samples `{x_{k+1}, ..., x_N}`."""
        return self.X[self.n_initial :]
        # Cắt và trả về các hàng của self.X từ vị trí n_initial đến hết mảng

    @property
    # Biến phương thức y_active thành thuộc tính chỉ đọc (truy cập như result.y_active)
    def y_active(self) -> np.ndarray:
        # Khai báo thuộc tính trích xuất nhãn của các điểm mẫu truy vấn chủ động.
        # Ví dụ truyền vào: self (với self.y shape (500,), self.n_initial = 100)
        # Kết quả trả về: np.ndarray shape (400,), ví dụ np.array([1, -1, 1, ..., -1])
        """Labels of actively queried samples `{y_{k+1}, ..., y_N}`."""
        return self.y[self.n_initial :]
        # Cắt và trả về các phần tử nhãn của self.y từ vị trí n_initial đến hết

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        # Khai báo hàm dự đoán nhãn thuộc hay không thuộc tập nghịch ảnh P cho các điểm truy vấn.
        # Khai báo tham số X_query: mảng điểm cần dự đoán; ví dụ có thể nhận: np.array([[0.2, 0.3], [1.5, 1.5]])
        # Ví dụ truyền vào: X_query = np.array([[0.2, 0.3], [1.5, 1.5]])
        # Kết quả trả về: np.array([1, -1]) (nhãn +1 nếu thuộc P, -1 nếu ngoài P)
        """Predict pre-image labels `{-1, +1}` using the final classifier `psi_N`."""
        return self.classifier.predict(X_query)
        # Gọi phương thức predict của bộ phân loại SVM cuối cùng và trả về mảng nhãn {-1, +1}

    def decision_function(self, X_query: np.ndarray) -> np.ndarray:
        # Khai báo hàm tính giá trị hàm quyết định liên tục psi_N(x) tại các điểm truy vấn.
        # Khai báo tham số X_query: mảng điểm cần tính giá trị; ví dụ có thể nhận: np.array([[0.0, 0.0], [1.0, 0.0], [1.5, 1.5]])
        # Ví dụ truyền vào: X_query = np.array([[0.0, 0.0], [1.0, 0.0], [1.5, 1.5]])
        # Kết quả trả về: np.array([1.25, 0.01, -1.84]) (>0 trong P, ~0 trên biên, <0 ngoài P)
        """Evaluate `psi_N(x)` on `X_query`."""
        return self.classifier.decision_function(X_query)
        # Gọi hàm decision_function của bộ phân loại SVM và trả về giá trị psi_N(x)


class OASIS:
    # Khai báo lớp chính OASIS cài đặt thuật toán học chủ động tối ưu cho bài toán nghịch đảo tập hợp bằng SVM
    """Optimization-based Active learning for Set Inversion with Support vector machine."""

    def __init__(
        # Khai báo hàm khởi tạo (constructor) của đối tượng OASIS
        self,
        # Tham số self tham chiếu tới chính đối tượng OASIS đang được khởi tạo
        domain: StateSpace,
        # Khai báo tham số không gian trạng thái Omega; ví dụ có thể nhận: BoxDomain([[-2.0, 2.0], [-2.0, 2.0]])
        oracle: SetInversionOracle,
        # Khai báo tham số oracle đánh giá nhãn phi(x); ví dụ có thể nhận: SetInversionOracle(lambda x: x[0]**2 + x[1]**2, (0.0, 1.0))
        config: Optional[OASISConfig] = None,
        # Khai báo tham số cấu hình tùy chọn (mặc định None); ví dụ có thể nhận: OASISConfig(n_initial=100, n_total=500, random_state=42) hoặc None
    ) -> None:
        # Ví dụ truyền vào: domain=BoxDomain([[-2, 2], [-2, 2]]), oracle=SetInversionOracle(...), config=OASISConfig(n_initial=100, n_total=500, random_state=42)
        # Kết quả trả về: None (khởi tạo các thuộc tính domain, oracle, config, _rng, classifier, projector và trạng thái học trên self)
        self.domain = domain  # => self.domain nhận: BoxDomain([[-2.0, 2.0], [-2.0, 2.0]])
        # Lưu không gian miền đầu vào Omega vào thuộc tính self.domain
        self.oracle = oracle  # => self.oracle nhận: SetInversionOracle(forward_fn=<fn>, target_set=BoxTargetSet([(0.0, 1.0)]))
        # Lưu đối tượng oracle đánh giá nhãn vào thuộc tính self.oracle
        self.config = config or OASISConfig()  # => self.config nhận: config đã truyền (hoặc OASISConfig(n_initial=100, n_total=500, ...) nếu config là None)
        # Gán cấu hình người dùng truyền vào, nếu là None thì khởi tạo đối tượng OASISConfig mặc định
        self._rng = np.random.default_rng(self.config.random_state)  # => self._rng nhận: Generator(PCG64) khởi tạo với seed (ví dụ random_state=42)
        # Tạo bộ sinh số ngẫu nhiên NumPy riêng cho đối tượng để đảm bảo khả năng tái lập kết quả

        self.classifier = SVMManifoldClassifier(
            # Bắt đầu khởi tạo bộ phân loại SVM đa tạp để ước lượng biên psi_n(x) = 0
            config=self.config.kernel,
            # Truyền cấu hình kernel (ví dụ: KernelConfig(kernel_type='grbf', gamma_min=0.5, gamma_max=25.0))
            domain=self.domain,
            # Truyền miền trạng thái Omega để hỗ trợ ánh xạ chuẩn hóa tọa độ
            normalize_domain=self.config.normalize_domain,
            # Truyền cờ bật/tắt chuẩn hóa tọa độ về [-1, 1]^s (ví dụ: True)
        )  # => self.classifier nhận: SVMManifoldClassifier(config=KernelConfig(...), domain=BoxDomain(...), normalize_domain=True)
        # Hoàn tất tạo và gán bộ phân loại SVM đa tạp vào self.classifier
        self.projector = ManifoldProjector(
            # Bắt đầu khởi tạo bộ chiếu điểm lên biên đa tạp bằng tối ưu SQP
            config=self.config.optimizer,
            # Truyền cấu hình bộ tối ưu (ví dụ: OptimizerConfig(method='SLSQP', maxiter=200, manifold_tol=1e-4))
            normalize_domain=self.config.normalize_domain,
            # Truyền cờ chuẩn hóa miền đồng nhất với bộ phân loại (ví dụ: True)
        )  # => self.projector nhận: ManifoldProjector(config=OptimizerConfig(...), normalize_domain=True)
        # Hoàn tất tạo và gán bộ chiếu đa tạp vào self.projector

        self.X_: Optional[np.ndarray] = None  # => self.X_ nhận: None
        # Khai báo và khởi tạo mảng tọa độ các điểm mẫu đã học; sau khi fit có thể nhận: np.ndarray shape (500, 2)
        self.y_: Optional[np.ndarray] = None  # => self.y_ nhận: None
        # Khai báo và khởi tạo mảng nhãn tương ứng của các mẫu; sau khi fit có thể nhận: np.ndarray shape (500,) gồm {-1, +1}
        self.n_initial_: int = 0  # => self.n_initial_ nhận: 0
        # Khai báo và khởi tạo số lượng mẫu ban đầu k; sau khi fit có thể nhận: 100
        self.history_: List[IterationRecord] = []  # => self.history_ nhận: []
        # Khai báo và khởi tạo danh sách nhật ký từng bước; sau khi fit có thể nhận: [IterationRecord(step=1, ...), ...]
        self.training_time_: float = 0.0  # => self.training_time_ nhận: 0.0
        # Khai báo và khởi tạo tổng thời gian huấn luyện (giây); sau khi fit có thể nhận: 3.452

    def _ensure_both_classes(
        # Khai báo phương thức nội bộ đảm bảo tập mẫu khởi tạo có đủ cả hai nhãn +1 và -1
        self, X_init: np.ndarray, y_init: np.ndarray
        # Khai báo tham số: X_init (ví dụ: np.ndarray shape (100, 2)), y_init (ví dụ: np.full(100, -1) chỉ chứa nhãn -1)
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Ví dụ truyền vào: X_init = np.array([[1.8, 1.5], ..., [-1.7, 1.2]]) shape (100, 2), y_init = np.array([-1, -1, ..., -1]) shape (100,)
        # Kết quả trả về: (X_out, y_out) với X_out[-1] = np.array([0.0, 0.0]) và y_out[-1] = 1 (giữ nguyên kích thước 100, có đủ cả -1 và +1)
        """Ensure initial sample set contains at least one `+1` and one `-1` label.

        In high-dimensional spaces where `Vol(P) / Vol(Omega) << 1` (e.g. 8D sphere
        in Section 3.1.2 where ratio is ~0.06%), `k` uniform draws may all land in
        the majority class. This helper searches using space-filling Sobol batches
        (plus domain center check) to locate at least one minority-class point and
        substitutes it into the final slot of `X_init` so `|X_init| == k` is preserved.
        """
        if len(np.unique(y_init)) >= 2:
            # Kiểm tra xem mảng nhãn y_init đã chứa ít nhất 2 lớp khác nhau ({-1, +1}) chưa
            return X_init, y_init
            # Nếu đã đủ cả hai lớp, trả về nguyên vẹn bộ (X_init, y_init) mà không cần tìm thêm

        majority_label = int(y_init[0])  # => majority_label nhận: -1 (hoặc +1 nếu tất cả nhãn ban đầu đều là +1)
        # Lấy nhãn duy nhất đang chiếm toàn bộ tập khởi tạo (lớp đa số) và ép về kiểu int
        # Quick deterministic probe at the center of Omega first
        center = self.domain.center  # => center nhận: np.array([0.0, 0.0]) (tâm của BoxDomain([[-2, 2], [-2, 2]]))
        # Lấy tọa độ tâm của miền trạng thái Omega để thăm dò nhanh đầu tiên
        if self.domain.contains(center):
            # Kiểm tra xem điểm tâm có thực sự nằm trong miền Omega hay không (quan trọng với miền không lồi)
            c_label = int(self.oracle(center))  # => c_label nhận: 1 (ví dụ F([0, 0]) = 0.0 thuộc U = (0, 1))
            # Gọi oracle để lấy nhãn tại điểm tâm và chuyển sang kiểu int
            if c_label != majority_label:
                # Kiểm tra xem nhãn tại tâm có khác với nhãn đa số (tức là tìm được lớp thiểu số) hay không
                X_out = X_init.copy()  # => X_out nhận: bản sao mảng X_init có shape (100, 2)
                # Tạo bản sao của X_init để tránh sửa đổi trực tiếp mảng đầu vào của người dùng
                y_out = y_init.copy()  # => y_out nhận: bản sao mảng y_init có shape (100,)
                # Tạo bản sao của y_init để cập nhật nhãn mới an toàn
                X_out[-1] = center  # => X_out[-1] nhận: np.array([0.0, 0.0])
                # Thay thế điểm mẫu cuối cùng trong X_out bằng điểm tâm thuộc lớp thiểu số (giữ nguyên số lượng k)
                y_out[-1] = c_label  # => y_out[-1] nhận: 1
                # Cập nhật nhãn tương ứng của điểm cuối cùng bằng nhãn c_label vừa tìm được
                return X_out, y_out
                # Trả về tập mẫu (X_out, y_out) đã đảm bảo có đủ cả hai lớp

        batch_size = max(256, self.config.n_initial * 2)  # => batch_size nhận: 256 (nếu n_initial=100 -> max(256, 200) = 256)
        # Xác định kích thước mỗi lô thăm dò Sobol, tối thiểu 256 điểm hoặc gấp đôi số mẫu khởi tạo
        for _ in range(self.config.max_init_attempts):  # => _ nhận lần lượt: 0, 1, ..., 19 (với max_init_attempts = 20)
            # Lặp tối đa max_init_attempts lần để lấy mẫu lấp đầy không gian tìm điểm thuộc lớp thiểu số
            candidates = self.domain.sample(batch_size, strategy="sobol", rng=self._rng)  # => candidates nhận: np.ndarray shape (256, 2) gồm các điểm Sobol trong Omega
            # Sinh một lô điểm ứng viên theo chuỗi giả ngẫu nhiên Sobol phủ đều miền Omega
            cand_labels = np.atleast_1d(self.oracle(candidates))  # => cand_labels nhận: np.array([-1, -1, 1, -1, ...]) shape (256,)
            # Gọi oracle để lấy nhãn cho toàn bộ lô ứng viên và đảm bảo kết quả luôn là mảng ít nhất 1 chiều
            opp_indices = np.where(cand_labels != majority_label)[0]  # => opp_indices nhận: np.array([2, 17, 45, ...]) (chỉ số các điểm khác nhãn đa số)
            # Tìm vị trí (chỉ số) của tất cả các điểm ứng viên có nhãn khác với majority_label
            if len(opp_indices) > 0:
                # Nếu tìm thấy ít nhất một điểm thuộc lớp thiểu số trong lô này
                idx = int(opp_indices[0])  # => idx nhận: 2 (chỉ số đầu tiên tìm được)
                # Lấy chỉ số của điểm thiểu số đầu tiên tìm thấy
                X_out = X_init.copy()  # => X_out nhận: bản sao mảng X_init shape (100, 2)
                # Tạo bản sao của X_init
                y_out = y_init.copy()  # => y_out nhận: bản sao mảng y_init shape (100,)
                # Tạo bản sao của y_init
                X_out[-1] = candidates[idx]  # => X_out[-1] nhận: np.array([0.35, -0.22]) (tọa độ điểm ứng viên tại idx)
                # Thay thế điểm cuối cùng của X_out bằng điểm thiểu số vừa tìm thấy
                y_out[-1] = int(cand_labels[idx])  # => y_out[-1] nhận: 1
                # Gán nhãn của điểm thiểu số đó vào vị trí cuối cùng của y_out
                return X_out, y_out
                # Trả về tập mẫu và nhãn đã có đủ hai lớp

        raise RuntimeError(
            # Ném ngoại lệ RuntimeError nếu sau mọi vòng thăm dò vẫn chỉ thấy đúng một nhãn duy nhất
            f"All initial and exploratory samples had label {majority_label}. "
            # Thông báo tất cả mẫu khởi tạo và mẫu thăm dò đều chỉ mang nhãn majority_label
            "Target pre-image P = F^{-1}(U) may be empty or equal to all of Omega. "
            # Cảnh báo tập nghịch ảnh P có thể rỗng hoặc trùng toàn bộ miền Omega
            "Increase OASISConfig.max_init_attempts or provide X_init with both classes."
            # Gợi ý người dùng tăng max_init_attempts hoặc tự truyền X_init có đủ hai lớp
        )
        # Kết thúc lệnh ném ngoại lệ RuntimeError

    def fit(
        # Khai báo phương thức fit thực thi toàn bộ Thuật toán 2.1 (OASIS) để huấn luyện bộ phân loại psi_N
        self,
        # Tham số self trỏ tới đối tượng OASIS hiện tại
        X_init: Optional[np.ndarray] = None,
        # Khai báo tham số tập điểm khởi tạo tùy chọn; ví dụ có thể nhận: None hoặc np.ndarray shape (100, 2)
        y_init: Optional[np.ndarray] = None,
        # Khai báo tham số nhãn khởi tạo tùy chọn; ví dụ có thể nhận: None hoặc np.array([1, -1, ...]) shape (100,)
    ) -> OASISResult:
        # Ví dụ truyền vào: X_init=None, y_init=None (tự lấy 100 điểm ban đầu và học chủ động tới 500 điểm)
        # Kết quả trả về: OASISResult(X=array(500, 2), y=array(500,), n_initial=100, classifier=SVMManifoldClassifier(...), training_time=3.45, oracle_evaluations=500, oracle_time=0.12, history=[400 IterationRecord])
        """Execute Algorithm 2.1 (OASIS) to reconstruct the pre-image classifier `psi_N`.

        Args:
            X_init: Optional user-supplied initial samples of shape `(k, s)`.
                If omitted, `config.n_initial` points are sampled from `domain`.
            y_init: Optional pre-computed labels `{-1, +1}` for `X_init`.
                If `X_init` is given without `y_init`, `oracle(X_init)` is evaluated.
        """
        t_start = time.perf_counter()  # => t_start nhận: 12450.318294 (mốc thời gian độ phân giải cao tính bằng giây)
        # Ghi lại thời điểm bắt đầu quá trình huấn luyện để đo tổng thời gian chạy
        self.history_.clear()
        # Xóa sạch lịch sử các bước học cũ (nếu đối tượng từng gọi fit trước đó)

        if X_init is None:
            # Kiểm tra xem người dùng có không truyền tập mẫu khởi tạo X_init hay không
            X_start = self.domain.sample(
                # Lấy mẫu tự động k điểm khởi tạo ban đầu từ miền Omega
                self.config.n_initial,
                # Truyền số lượng điểm cần sinh (ví dụ: 100)
                strategy=self.config.init_sampling,
                # Truyền chiến lược lấy mẫu ban đầu (ví dụ: "uniform", "lhs" hoặc "sobol")
                rng=self._rng,
                # Truyền bộ sinh số ngẫu nhiên self._rng
            )  # => X_start nhận: np.ndarray shape (100, 2), ví dụ np.array([[-0.82, 1.15], [0.21, -0.34], ...])
            # Hoàn tất sinh mảng X_start gồm n_initial điểm ban đầu
            y_start = np.atleast_1d(self.oracle(X_start)).astype(int)  # => y_start nhận: np.array([-1, 1, -1, ...]) shape (100,), dtype=int64
            # Gọi oracle để gán nhãn {-1, +1} cho tất cả điểm trong X_start và ép kiểu số nguyên
            X_start, y_start = self._ensure_both_classes(X_start, y_start)  # => X_start nhận: array shape (100, 2); y_start nhận: array shape (100,) có đủ cả -1 và +1
            # Đảm bảo tập khởi tạo có ít nhất một điểm +1 và một điểm -1 trước khi huấn luyện SVM
        else:
            # Nhánh xử lý khi người dùng tự truyền tập điểm khởi tạo X_init
            X_start = np.atleast_2d(np.asarray(X_init, dtype=float)).copy()  # => X_start nhận: np.ndarray shape (k, 2), dtype=float64
            # Chuyển X_init sang mảng NumPy 2D kiểu float và sao chép để không làm thay đổi dữ liệu gốc
            if X_start.shape[1] != self.domain.dim:
                # Kiểm tra số chiều (số cột) của X_init có khớp với số chiều s của miền Omega không
                raise ValueError(
                    # Ném lỗi ValueError nếu số chiều của X_init không trùng khớp với domain.dim
                    f"X_init has dimension {X_start.shape[1]}, expected {self.domain.dim}."
                    # Thông báo chi tiết số chiều thực tế và số chiều kỳ vọng
                )
                # Kết thúc lệnh ném ValueError
            if y_init is None:
                # Nếu người dùng chỉ đưa X_init mà chưa có nhãn y_init
                y_start = np.atleast_1d(self.oracle(X_start)).astype(int)  # => y_start nhận: np.array([-1, 1, ...]) shape (k,), dtype=int64
                # Dùng oracle để tính nhãn cho X_start và ép kiểu mảng 1D số nguyên
            else:
                # Nhánh khi người dùng truyền sẵn cả nhãn y_init
                y_start = np.asarray(y_init, dtype=int).ravel().copy()  # => y_start nhận: np.array([1, -1, ...]) shape (k,), dtype=int64
                # Chuyển y_init về mảng 1 chiều kiểu int và sao chép
                if y_start.shape[0] != X_start.shape[0]:
                    # Kiểm tra số lượng nhãn y_start có bằng số điểm X_start hay không
                    raise ValueError("X_init and y_init must have the same length.")
                    # Ném lỗi ValueError nếu độ dài X_init và y_init không khớp nhau
            X_start, y_start = self._ensure_both_classes(X_start, y_start)  # => X_start nhận: array shape (k, 2); y_start nhận: array shape (k,) có đủ cả -1 và +1
            # Đảm bảo dữ liệu người dùng truyền vào cũng chứa đủ cả hai lớp +1 và -1

        self.X_ = X_start  # => self.X_ nhận: np.ndarray shape (100, 2)
        # Lưu tập điểm khởi tạo vào thuộc tính lưu trữ toàn bộ mẫu của mô hình
        self.y_ = y_start  # => self.y_ nhận: np.ndarray shape (100,)
        # Lưu tập nhãn khởi tạo vào thuộc tính lưu trữ toàn bộ nhãn của mô hình
        self.n_initial_ = int(X_start.shape[0])  # => self.n_initial_ nhận: 100
        # Lưu lại số lượng mẫu khởi tạo k dưới dạng số nguyên int

        target_n = max(self.config.n_total, self.n_initial_)  # => target_n nhận: 500 (max(500, 100) = 500)
        # Tính tổng ngân sách mẫu mục tiêu N (đảm bảo không nhỏ hơn số mẫu khởi tạo thực tế)
        self._run_active_loop(target_total=target_n)
        # Chạy vòng lặp học chủ động để truy vấn thêm mẫu biên cho tới khi đủ target_n mẫu

        # Final calibration on all N points to produce psi_N
        self.classifier.fit(self.X_, self.y_)
        # Hiệu chuẩn và huấn luyện lại bộ phân loại SVM lần cuối trên toàn bộ N mẫu để tạo psi_N
        self.training_time_ = time.perf_counter() - t_start  # => self.training_time_ nhận: 3.452 (số giây thực thi)
        # Tính và lưu tổng thời gian huấn luyện từ lúc bắt đầu hàm fit đến hiện tại

        return OASISResult(
            # Khởi tạo và trả về đối tượng OASISResult chứa toàn bộ kết quả sau khi học xong
            X=self.X_.copy(),
            # Truyền bản sao mảng toàn bộ N điểm mẫu shape (500, 2)
            y=self.y_.copy(),
            # Truyền bản sao mảng toàn bộ N nhãn shape (500,)
            n_initial=self.n_initial_,
            # Truyền số mẫu khởi tạo ban đầu k (ví dụ: 100)
            classifier=self.classifier,
            # Truyền bộ phân loại SVM cuối cùng psi_N
            training_time=self.training_time_,
            # Truyền tổng thời gian huấn luyện (ví dụ: 3.452 giây)
            oracle_evaluations=self.oracle.n_evaluations,
            # Truyền tổng số lần oracle đã được gọi (ví dụ: 500)
            oracle_time=self.oracle.total_eval_time,
            # Truyền tổng thời gian gọi oracle (ví dụ: 0.128 giây)
            history=list(self.history_),
            # Truyền bản sao danh sách lịch sử các bản ghi IterationRecord
        )
        # Trả về đối tượng OASISResult hoàn chỉnh

    def continue_learning(self, n_additional: int) -> OASISResult:
        # Khai báo phương thức học tiếp thêm n_additional mẫu chủ động trên mô hình đã gọi fit() trước đó.
        # Khai báo tham số n_additional: số mẫu mới muốn truy vấn thêm; ví dụ có thể nhận: 50, 100, 200
        # Ví dụ truyền vào: n_additional = 100 (khi mô hình đã có 500 mẫu)
        # Kết quả trả về: OASISResult mới có 600 mẫu (X shape (600, 2), y shape (600,), history có 500 phần tử)
        """Query `n_additional` more active samples starting from an already fitted learner."""
        if self.X_ is None or self.y_ is None:
            # Kiểm tra xem mô hình đã được huấn luyện lần đầu qua fit() chưa
            raise RuntimeError("Call fit() before continue_learning().")
            # Ném lỗi RuntimeError nếu chưa có dữ liệu self.X_ hoặc self.y_
        if n_additional < 1:
            # Kiểm tra số lượng mẫu bổ sung có hợp lệ (>= 1) hay không
            raise ValueError("n_additional must be >= 1.")
            # Ném lỗi ValueError nếu n_additional nhỏ hơn 1

        t_start = time.perf_counter()  # => t_start nhận: 12460.102411 (mốc thời gian bắt đầu phiên học bổ sung)
        # Lưu mốc thời gian bắt đầu đợt học tiếp theo
        target_n = int(self.X_.shape[0]) + n_additional  # => target_n nhận: 600 (500 + 100 = 600)
        # Tính tổng số mẫu mục tiêu mới bằng số mẫu hiện có cộng thêm n_additional
        self._run_active_loop(target_total=target_n)
        # Tiếp tục chạy vòng lặp học chủ động từ số mẫu hiện tại cho tới target_n
        self.classifier.fit(self.X_, self.y_)
        # Huấn luyện lại bộ phân loại SVM trên tập dữ liệu mới đã mở rộng
        self.training_time_ += time.perf_counter() - t_start  # => self.training_time_ nhận: 4.185 (ví dụ 3.452 + 0.733 giây)
        # Cộng dồn thời gian chạy của đợt học thêm này vào tổng self.training_time_

        return OASISResult(
            # Khởi tạo và trả về đối tượng OASISResult phản ánh trạng thái mới nhất sau khi học thêm
            X=self.X_.copy(),
            # Truyền bản sao mảng tọa độ toàn bộ mẫu (ví dụ shape (600, 2))
            y=self.y_.copy(),
            # Truyền bản sao mảng nhãn toàn bộ mẫu (ví dụ shape (600,))
            n_initial=self.n_initial_,
            # Giữ nguyên số mẫu khởi tạo ban đầu k (ví dụ: 100)
            classifier=self.classifier,
            # Truyền bộ phân loại SVM đã cập nhật trên 600 mẫu
            training_time=self.training_time_,
            # Truyền tổng thời gian huấn luyện cộng dồn (ví dụ: 4.185 giây)
            oracle_evaluations=self.oracle.n_evaluations,
            # Truyền tổng số lượt gọi oracle cộng dồn (ví dụ: 600)
            oracle_time=self.oracle.total_eval_time,
            # Truyền tổng thời gian đánh giá oracle cộng dồn (ví dụ: 0.151 giây)
            history=list(self.history_),
            # Truyền bản sao toàn bộ lịch sử học chủ động tính tới hiện tại
        )
        # Trả về đối tượng OASISResult đã cập nhật

    def _run_active_loop(self, target_total: int) -> None:
        # Khai báo phương thức nội bộ chạy vòng lặp học chủ động cốt lõi của Thuật toán 2.1 cho tới khi đạt target_total mẫu.
        # Khai báo tham số target_total: tổng số mẫu cần đạt; ví dụ có thể nhận: 500 hoặc 600
        # Ví dụ truyền vào: target_total = 500 (khi self.X_ đang có 100 mẫu)
        # Kết quả trả về: None (cập nhật trực tiếp self.X_, self.y_, self.classifier và nối thêm bản ghi vào self.history_)
        assert self.X_ is not None and self.y_ is not None
        # Khẳng định self.X_ và self.y_ đã được khởi tạo khác None trước khi vào vòng lặp
        n = int(self.X_.shape[0])  # => n nhận: 100 (số mẫu hiện có lúc bắt đầu vòng lặp)
        # Lấy số lượng mẫu hiện tại n dưới dạng số nguyên
        step_counter = len(self.history_)  # => step_counter nhận: 0 (lần fit đầu) hoặc 400 (khi gọi continue_learning)
        # Lấy chỉ số bước học hiện tại dựa trên độ dài lịch sử đã ghi

        while n < target_total:
            # Lặp liên tục chừng nào số mẫu hiện tại n còn nhỏ hơn tổng ngân sách target_total
            # Step 3a: Configure gamma and beta_SVM minimizing empirical error on {x_1,...,x_n}
            self.classifier.fit(self.X_, self.y_)
            # Bước 3a: Huấn luyện SVM và tự động hiệu chuẩn gamma để sai số thực nghiệm trên n mẫu tiến về 0
            current_gamma = float(self.classifier.gamma_ or 0.0)  # => current_gamma nhận: 1.125 (giá trị gamma SVM vừa hiệu chuẩn)
            # Đọc tham số gamma hiện tại của SVM (mặc định 0.0 nếu là None) và ép sang float
            current_err = float(self.classifier.empirical_error_ or 0.0)  # => current_err nhận: 0.0 (sai số phân loại trên tập huấn luyện)
            # Đọc sai số thực nghiệm hiện tại của SVM và ép sang float
            n_sv = self.classifier.n_support_vectors  # => n_sv nhận: 38 (số lượng vector hỗ trợ của SVM hiện tại)
            # Đọc số lượng vector hỗ trợ của bộ phân loại SVM hiện tại

            q_count = min(self.config.batch_size, target_total - n)  # => q_count nhận: 1 (với batch_size=1; hoặc số mẫu còn thiếu nếu ở lượt cuối)
            # Xác định số điểm cần truy vấn trong lô hiện tại, không vượt quá số mẫu còn lại (target_total - n)
            batch_X: List[np.ndarray] = []  # => batch_X nhận: []
            # Khai báo danh sách chứa các điểm truy vấn mới trong lô; ví dụ có thể nhận: [np.array([0.71, -0.70])]
            batch_meta: List[Tuple[float, float, bool, bool, bool]] = []  # => batch_meta nhận: []
            # Khai báo danh sách metadata cho từng điểm trong lô gồm (psi_value, distance, converged, used_warmstart, is_exploratory); ví dụ: [(1.4e-6, 0.52, True, False, False)]

            X_running = self.X_  # => X_running nhận: np.ndarray shape (100, 2) (tham chiếu tập điểm hiện tại dùng tránh chọn điểm trùng trong cùng lô)
            # Khởi tạo biến tạm giữ tập điểm đang cập nhật trong lô để các điểm kế tiếp trong lô không bị chiếu trùng nhau
            for _ in range(q_count):  # => _ nhận lần lượt: 0 (với q_count = 1)
                # Lặp q_count lần để tìm từng điểm truy vấn mới cho lô hiện tại
                if (
                    # Mở điều kiện kiểm tra xem bước này có thực hiện thăm dò ngẫu nhiên (exploration) hay không
                    self.config.exploration_rate > 0.0
                    # Kiểm tra tỷ lệ thăm dò có lớn hơn 0 hay không (ví dụ: 0.0 -> False, 0.1 -> True)
                    and self._rng.random() < self.config.exploration_rate
                    # Rút một số ngẫu nhiên trong [0, 1) và kiểm tra xem có nhỏ hơn exploration_rate không
                ):
                    # Nhánh thăm dò ngẫu nhiên: lấy mẫu trực tiếp trong Omega thay vì chiếu lên biên
                    x_next = self.domain.sample(
                        # Gọi hàm lấy mẫu 1 điểm ngẫu nhiên từ miền Omega
                        1, strategy=self.config.query_sampling, rng=self._rng
                        # Lấy 1 điểm theo chiến lược query_sampling (ví dụ "uniform") bằng bộ sinh self._rng
                    )[0]  # => x_next nhận: np.array([-1.24, 0.63]) (vector 1D shape (2,))
                    # Lấy phần tử duy nhất [0] ra khỏi mảng 2D shape (1, 2) để thu được vector điểm 1D
                    psi_val = float(self.classifier.decision_function(x_next))  # => psi_val nhận: -0.94 (giá trị hàm quyết định tại điểm thăm dò)
                    # Tính giá trị hàm quyết định psi_n tại điểm thăm dò x_next
                    batch_X.append(x_next)
                    # Thêm điểm thăm dò x_next vào danh sách điểm của lô batch_X
                    batch_meta.append((psi_val, 0.0, True, False, True))
                    # Ghi metadata cho điểm thăm dò: khoảng cách chiếu = 0.0, converged = True, warmstart = False, is_exploratory = True
                else:
                    # Nhánh khai thác chuẩn của OASIS: chọn neo x_0 và chiếu lên biên đa tạp psi_n(x) = 0 bằng SQP
                    proj = self.projector.project(
                        # Gọi bộ chiếu đa tạp giải bài toán tối ưu min ||x - x_0||_2 thỏa psi_n(x) = 0, x thuộc Omega
                        classifier=self.classifier,
                        # Truyền bộ phân loại SVM hiện tại để đánh giá psi_n(x) và gradient của nó
                        domain=self.domain,
                        # Truyền miền trạng thái Omega làm miền ràng buộc biên
                        existing_X=X_running,
                        # Truyền tập điểm đã có (gồm cả các điểm mới trong lô) để tránh chọn điểm quá sát nhau
                        existing_y=self.y_,
                        # Truyền nhãn hiện tại hỗ trợ tìm cặp điểm trái dấu khi cần bisection warm-start
                        query_strategy=self.config.query_sampling,
                        # Truyền chiến lược lấy điểm neo x_0 (ví dụ: "uniform")
                        rng=self._rng,
                        # Truyền bộ sinh số ngẫu nhiên self._rng
                    )  # => proj nhận: ProjectionResult(x_star=array([0.71, -0.70]), x_anchor=array([1.1, -1.05]), psi_value=1.4e-6, distance=0.52, converged=True, used_warmstart=False, n_attempts=1)
                    # Hoàn tất chiếu đa tạp và nhận kết quả ProjectionResult trong biến proj
                    batch_X.append(proj.x_star)
                    # Thêm điểm biên tối ưu x_star vừa tìm được vào danh sách điểm của lô batch_X
                    batch_meta.append(
                        # Bắt đầu thêm tuple thông tin chẩn đoán của điểm chiếu vào batch_meta
                        (
                            # Mở tuple gồm 5 trường metadata
                            proj.psi_value,
                            # Giá trị psi_n(x_star) gần 0 (ví dụ: 1.4e-6)
                            proj.distance,
                            # Khoảng cách chiếu ||x_star - x_anchor||_2 (ví dụ: 0.52)
                            proj.converged,
                            # Trạng thái hội tụ của bộ giải SQP (ví dụ: True)
                            proj.used_warmstart,
                            # Có dùng khởi tạo ấm bisection hay không (ví dụ: False)
                            False,
                            # Đánh dấu is_exploratory = False vì đây là điểm chiếu biên
                        )
                        # Đóng tuple metadata
                    )
                    # Hoàn tất thêm metadata của điểm chiếu vào danh sách batch_meta
                X_running = np.vstack([X_running, batch_X[-1]])  # => X_running nhận: np.ndarray shape (101, 2) (tăng thêm 1 hàng)
                # Ghép dọc điểm vừa chọn vào X_running để vòng lặp kế tiếp trong cùng lô biết điểm này đã tồn tại

            X_new = np.vstack(batch_X)  # => X_new nhận: np.array([[0.71, -0.70]]) shape (q_count, 2)
            # Xếp chồng các vector điểm trong batch_X thành ma trận 2D X_new có shape (q_count, s)
            y_new = np.atleast_1d(self.oracle(X_new)).astype(int)  # => y_new nhận: np.array([1]) shape (q_count,), dtype=int64
            # Truy vấn oracle phi(x) cho toàn bộ lô điểm mới X_new để lấy nhãn thực {-1, +1}

            self.X_ = np.vstack([self.X_, X_new])  # => self.X_ nhận: np.ndarray shape (101, 2) (tăng thêm q_count hàng)
            # Nối các điểm truy vấn mới X_new vào tập dữ liệu mẫu tích lũy self.X_
            self.y_ = np.concatenate([self.y_, y_new])  # => self.y_ nhận: np.ndarray shape (101,) (tăng thêm q_count phần tử)
            # Nối các nhãn mới y_new vào mảng nhãn tích lũy self.y_

            for i in range(q_count):  # => i nhận lần lượt: 0 (với q_count = 1) hoặc 0, 1, ..., q_count - 1
                # Duyệt qua từng điểm mới trong lô để ghi nhận lịch sử IterationRecord và gọi callback
                step_counter += 1  # => step_counter nhận: 1 (tăng thêm 1 sau mỗi điểm mới)
                # Tăng bộ đếm số thứ tự bước học chủ động lên 1
                n += 1  # => n nhận: 101 (tăng tổng số mẫu hiện tại lên 1)
                # Tăng biến đếm tổng số mẫu hiện có n lên 1
                psi_v, dist_v, conv_v, ws_v, exp_v = batch_meta[i]  # => psi_v nhận: 1.4e-6; dist_v nhận: 0.52; conv_v nhận: True; ws_v nhận: False; exp_v nhận: False
                # Giải nén 5 giá trị metadata tương ứng với điểm thứ i trong lô
                rec = IterationRecord(
                    # Khởi tạo bản ghi nhật ký IterationRecord cho bước học hiện tại
                    step=step_counter,
                    # Gán số thứ tự bước (ví dụ: 1)
                    n_samples=n,
                    # Gán tổng số mẫu hiện có sau bước này (ví dụ: 101)
                    gamma=current_gamma,
                    # Gán giá trị gamma SVM đã dùng ở bước này (ví dụ: 1.125)
                    empirical_error=current_err,
                    # Gán sai số thực nghiệm tại bước này (ví dụ: 0.0)
                    n_support_vectors=n_sv,
                    # Gán số lượng vector hỗ trợ của SVM (ví dụ: 38)
                    psi_at_query=psi_v,
                    # Gán giá trị hàm quyết định tại điểm truy vấn (ví dụ: 1.4e-6)
                    projection_distance=dist_v,
                    # Gán khoảng cách chiếu từ neo x_0 tới điểm biên (ví dụ: 0.52)
                    converged=conv_v,
                    # Gán trạng thái hội tụ của bước chiếu (ví dụ: True)
                    used_warmstart=ws_v,
                    # Gán cờ sử dụng bisection warm-start (ví dụ: False)
                    is_exploratory=exp_v,
                    # Gán cờ thăm dò ngẫu nhiên (ví dụ: False)
                    label=int(y_new[i]),
                    # Gán nhãn thực từ oracle cho điểm thứ i (ví dụ: 1)
                )  # => rec nhận: IterationRecord(step=1, n_samples=101, gamma=1.125, empirical_error=0.0, n_support_vectors=38, psi_at_query=1.4e-6, projection_distance=0.52, converged=True, used_warmstart=False, is_exploratory=False, label=1)
                # Hoàn tất tạo đối tượng bản ghi IterationRecord lưu vào rec
                self.history_.append(rec)
                # Thêm bản ghi rec vào cuối danh sách lịch sử self.history_
                if self.config.callback is not None:
                    # Kiểm tra xem người dùng có đăng ký hàm callback theo dõi tiến trình không
                    self.config.callback(n, rec)
                    # Gọi hàm callback với số mẫu hiện tại n và bản ghi rec của bước vừa xong

            if self.config.verbose and (
                # Kiểm tra xem chế độ in nhật ký verbose có được bật hay không kết hợp điều kiện mốc in
                n % self.config.log_interval == 0 or n == target_total
                # Chỉ in khi số mẫu n chia hết cho log_interval (ví dụ 150, 200, ...) hoặc khi đã chạm target_total
            ):
                # Bắt đầu khối in thông tin tiến trình ra màn hình
                pos_count = int(np.sum(self.y_ == 1))  # => pos_count nhận: 34 (số lượng mẫu đang có nhãn +1 trong self.y_)
                # Đếm tổng số mẫu dương (+1) đã thu thập được cho đến hiện tại
                print(
                    # In dòng trạng thái tiến trình học chủ động ra stdout
                    f"[OASIS] n={n}/{target_total} | gamma={current_gamma:.4g} | "
                    # Hiển thị số mẫu hiện tại / tổng mục tiêu và tham số gamma (ví dụ: "[OASIS] n=150/500 | gamma=1.688 | ")
                    f"emp_err={current_err:.4f} | SV={n_sv} | pos={pos_count}/{n}"
                    # Hiển thị sai số thực nghiệm, số vector hỗ trợ và tỷ lệ mẫu dương (ví dụ: "emp_err=0.0000 | SV=47 | pos=58/150")
                )
                # Kết thúc lệnh in tiến trình

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        # Khai báo phương thức dự đoán nhãn thuộc tập nghịch ảnh P cho các điểm truy vấn từ bộ phân loại đã huấn luyện.
        # Khai báo tham số X_query: mảng tọa độ cần dự đoán; ví dụ có thể nhận: np.array([[0.1, 0.2], [1.6, -1.2]])
        # Ví dụ truyền vào: X_query = np.array([[0.1, 0.2], [1.6, -1.2]])
        # Kết quả trả về: np.array([1, -1])
        """Predict pre-image membership `{-1, +1}`."""
        return self.classifier.predict(X_query)
        # Ủy quyền cho self.classifier.predict để tính và trả về mảng nhãn {-1, +1}

    def decision_function(self, X_query: np.ndarray) -> np.ndarray:
        # Khai báo phương thức tính giá trị hàm quyết định psi_N(x) cho các điểm truy vấn.
        # Khai báo tham số X_query: mảng tọa độ cần đánh giá; ví dụ có thể nhận: np.array([[0.0, 0.0], [1.0, 0.0]])
        # Ví dụ truyền vào: X_query = np.array([[0.0, 0.0], [1.0, 0.0]])
        # Kết quả trả về: np.array([1.25, 0.02])
        """Evaluate `psi_N(x)`."""
        return self.classifier.decision_function(X_query)
        # Ủy quyền cho self.classifier.decision_function để tính và trả về giá trị psi_N(x)


def solve_set_inversion(
    # Khai báo hàm giao diện bậc cao dạng hàm (functional API) giải nhanh bài toán nghịch đảo tập hợp P = F^{-1}(U)
    forward_fn: Callable[[np.ndarray], Union[float, np.ndarray]],
    # Khai báo tham số hàm xuôi F(x); ví dụ có thể nhận: lambda x: x[0]**2 + x[1]**2
    target_set: Union[TargetSet, Tuple[float, float], Sequence[Tuple[float, float]]],
    # Khai báo tham số tập đích U; ví dụ có thể nhận: (0.0, 1.0) hoặc [(0.0, 1.0), (-0.5, 0.5)] hoặc BoxTargetSet(...)
    domain: Union[StateSpace, Sequence[Sequence[float]]],
    # Khai báo tham số không gian trạng thái Omega; ví dụ có thể nhận: [[-2.0, 2.0], [-2.0, 2.0]] hoặc BoxDomain(...)
    n_initial: int = 100,
    # Khai báo tham số số mẫu khởi tạo ban đầu k (mặc định 100); ví dụ có thể nhận: 50, 100, 200
    n_total: int = 500,
    # Khai báo tham số tổng ngân sách mẫu N (mặc định 500); ví dụ có thể nhận: 300, 500, 1000
    vectorized: bool = False,
    # Khai báo cờ báo forward_fn có hỗ trợ đầu vào mảng 2D theo lô hay không (mặc định False); ví dụ có thể nhận: False hoặc True
    config: Optional[OASISConfig] = None,
    # Khai báo cấu hình OASISConfig đầy đủ tùy chọn (mặc định None); ví dụ có thể nhận: None hoặc OASISConfig(...)
    random_state: Optional[int] = None,
    # Khai báo seed ngẫu nhiên để tái lập kết quả (mặc định None); ví dụ có thể nhận: 42 hoặc None
    verbose: bool = False,
    # Khai báo cờ bật/tắt in log tiến trình (mặc định False); ví dụ có thể nhận: True hoặc False
) -> OASISResult:
    # Ví dụ truyền vào: solve_set_inversion(forward_fn=lambda x: x[0]**2 + x[1]**2, target_set=(0.0, 1.0), domain=[[-2.0, 2.0], [-2.0, 2.0]], n_initial=100, n_total=500, random_state=42)
    # Kết quả trả về: OASISResult(X=array(500, 2), y=array(500,), n_initial=100, classifier=SVMManifoldClassifier(...), training_time=3.45, oracle_evaluations=500, oracle_time=0.12, history=[...])
    """High-level functional interface to solve a general set-inversion problem `P = F^{-1}(U)`.

    Args:
        forward_fn: Smooth forward function `F: Omega -> R^t`.
        target_set: Target set `U subset R^t` (`TargetSet`, `(low, high)`, or list of bounds).
        domain: State space `Omega subset R^s` (`StateSpace` or sequence of `(a_i, b_i)` bounds).
        n_initial: Number of initial passive samples `k` (ignored if `config` is passed).
        n_total: Total sample budget `N` (ignored if `config` is passed).
        vectorized: Whether `forward_fn` natively accepts 2D arrays `(n, s)`.
        config: Optional full `OASISConfig` object overriding `n_initial`/`n_total`.
        random_state: Optional RNG seed.
        verbose: Whether to print progress logs.
    """
    state_space = domain if isinstance(domain, StateSpace) else BoxDomain(domain)  # => state_space nhận: BoxDomain([[-2.0, 2.0], [-2.0, 2.0]])
    # Nếu domain đã là đối tượng StateSpace thì giữ nguyên, ngược lại bọc các cặp biên thành BoxDomain
    oracle = SetInversionOracle(
        # Bắt đầu tạo đối tượng oracle từ hàm xuôi forward_fn và tập đích target_set
        forward_fn=forward_fn,
        # Truyền hàm xuôi F(x) (ví dụ: lambda x: x[0]**2 + x[1]**2)
        target_set=target_set,
        # Truyền tập đích U (ví dụ: (0.0, 1.0))
        vectorized=vectorized,
        # Truyền cờ đánh giá theo lô vectorized (ví dụ: False)
    )  # => oracle nhận: SetInversionOracle(forward_fn=<fn>, target_set=BoxTargetSet([(0.0, 1.0)]), vectorized=False)
    # Hoàn tất khởi tạo và gán đối tượng oracle
    cfg = config or OASISConfig(
        # Dùng đối tượng config nếu người dùng truyền vào, ngược lại tạo OASISConfig mới từ các tham số lẻ
        n_initial=n_initial,
        # Truyền số mẫu khởi tạo k (ví dụ: 100)
        n_total=n_total,
        # Truyền tổng số mẫu N (ví dụ: 500)
        random_state=random_state,
        # Truyền seed ngẫu nhiên (ví dụ: 42)
        verbose=verbose,
        # Truyền cờ in log tiến trình (ví dụ: False)
    )  # => cfg nhận: OASISConfig(n_initial=100, n_total=500, random_state=42, verbose=False, ...)
    # Hoàn tất cấu hình và gán vào biến cfg
    learner = OASIS(domain=state_space, oracle=oracle, config=cfg)  # => learner nhận: OASIS(domain=BoxDomain(...), oracle=SetInversionOracle(...), config=OASISConfig(...))
    # Khởi tạo đối tượng học chủ động OASIS với miền trạng thái, oracle và cấu hình vừa chuẩn bị
    return learner.fit()
    # Chạy thuật toán học chủ động OASIS và trả về đối tượng OASISResult kết quả
