"""Sequential Quadratic Programming (SQP) manifold projector (Equation 5).

Responsibility:
    Given a random query anchor `x_0 in Omega` and the current SVM separating
    manifold `psi_n(x) = 0`, solves the constrained optimization problem:
        minimize   ||x - x_0||_2
        subject to psi_n(x) = 0,   x in Omega
    using SQP (`scipy.optimize.minimize(..., method='SLSQP')`) with exact
    analytical gradients and a chord-bisection warm-start fallback when `x_0`
    falls in a vanishing-gradient region of the RBF kernel.
"""

from __future__ import annotations
# Bật tính năng trì hoãn đánh giá type annotations để tham chiếu kiểu dữ liệu linh hoạt trong file

from dataclasses import dataclass
# Nhập decorator @dataclass để tạo lớp lưu dữ liệu kết quả chiếu ProjectionResult
from typing import Optional, Tuple
# Nhập các kiểu gợi ý (type hints) cho giá trị tùy chọn Optional và bộ trả về Tuple

import numpy as np
# Nhập thư viện NumPy để tính khoảng cách Euclid, chia đôi dây cung và cắt biên số học
from scipy.optimize import minimize
# Nhập hàm tối ưu có ràng buộc minimize của SciPy (chạy thuật toán SQP / SLSQP)

from .classifier import SVMManifoldClassifier
# Nhập lớp bộ phân loại SVM đa tạp để truy vấn psi_n(z) và gradient giải tích grad psi_n(z)
from .config import OptimizerConfig, SamplingStrategy
# Nhập lớp cấu hình bộ tối ưu OptimizerConfig và kiểu chiến lược lấy mẫu SamplingStrategy
from .domain import StateSpace
# Nhập lớp không gian trạng thái StateSpace để lấy cận biên, ràng buộc bất đẳng thức và chuyển đổi tọa độ chuẩn hóa


@dataclass
# Decorator tự động sinh __init__, __repr__, __eq__ cho lớp lưu kết quả chiếu lên đa tạp
class ProjectionResult:
    # Khai báo lớp ProjectionResult lưu điểm chiếu tối ưu x^* cùng các thông số chẩn đoán của Phương trình (5)
    """Diagnostic record of solving Equation (5) for one active sample."""

    x_star: np.ndarray
    # Khai báo tọa độ vật lý của điểm chiếu tối ưu x^* trên biên psi_n(x) = 0; ví dụ có thể nhận: np.array([0.8, 0.6])
    x_anchor: np.ndarray
    # Khai báo tọa độ vật lý của điểm neo ngẫu nhiên ban đầu x_0; ví dụ có thể nhận: np.array([1.2, 0.9])
    psi_value: float
    # Khai báo giá trị hàm quyết định psi_n(x^*) tại điểm chiếu (càng gần 0 càng sát biên); ví dụ có thể nhận: 1.2e-6, -3.5e-5
    distance: float
    # Khai báo khoảng cách Euclid ||x^* - x_0||_2 trong tọa độ vật lý; ví dụ có thể nhận: 0.5, 1.15, 0.0
    converged: bool
    # Khai báo trạng thái hội tụ đạt |psi_n(x^*)| <= manifold_tol hay không; ví dụ có thể nhận: True hoặc False
    used_warmstart: bool
    # Khai báo có phải dùng khởi tạo ấm bằng chia đôi dây cung (bisection) hay không; ví dụ có thể nhận: False hoặc True
    n_attempts: int
    # Khai báo số lượt thử điểm neo x_0 đã tiêu tốn để tìm được điểm chiếu hợp lệ; ví dụ có thể nhận: 1, 2, 12


class ManifoldProjector:
    # Khai báo lớp ManifoldProjector giải bài toán tìm điểm x^* gần x_0 nhất nằm trên đa tạp biên psi_n(x) = 0
    """Finds the nearest point `x^*` on the SVM manifold `psi_n(x) = 0` to a random `x_0`."""

    def __init__(
        # Khai báo hàm khởi tạo bộ chiếu đa tạp ManifoldProjector
        self,
        # Tham số self tham chiếu tới đối tượng ManifoldProjector đang được khởi tạo
        config: Optional[OptimizerConfig] = None,
        # Khai báo tham số cấu hình bộ tối ưu (mặc định None -> dùng OptimizerConfig()); ví dụ có thể nhận: OptimizerConfig(method="SLSQP", maxiter=200)
        normalize_domain: bool = True,
        # Khai báo cờ chạy SQP trên tọa độ chuẩn hóa [-1, 1]^s (mặc định True); ví dụ có thể nhận: True hoặc False
    ) -> None:
        # Ví dụ truyền vào: config=OptimizerConfig(), normalize_domain=True -> trả về None (lưu cấu hình lên self)
        self.config = config or OptimizerConfig()  # => self.config nhận: config đã truyền (hoặc OptimizerConfig(method='SLSQP', maxiter=200, ...) nếu config là None)
        # Lưu cấu hình tối ưu SQP, sử dụng mặc định nếu không truyền
        self.normalize_domain = normalize_domain  # => self.normalize_domain nhận: True
        # Lưu cờ chuẩn hóa không gian tọa độ làm việc

    def _bisection_on_chord(
        # Khai báo hàm nội bộ tìm nghiệm gần đúng psi_n(z) = 0 trên đoạn thẳng [z_a, z_b] bằng phương pháp chia đôi (bisection)
        self,
        # Tham số self tham chiếu tới đối tượng ManifoldProjector hiện tại
        classifier: SVMManifoldClassifier,
        # Khai báo bộ phân loại SVM hiện tại để đánh giá psi_n(mid_z); ví dụ: SVMManifoldClassifier đã fit
        z_a: np.ndarray,
        # Khai báo đầu mút thứ nhất của đoạn thẳng; ví dụ có thể nhận: np.array([0.6, 0.45]) (với psi_a = -0.82)
        psi_a: float,
        # Khai báo giá trị hàm quyết định tại z_a; ví dụ có thể nhận: -0.82
        z_b: np.ndarray,
        # Khai báo đầu mút thứ hai trái dấu với z_a; ví dụ có thể nhận: np.array([0.2, 0.15]) (với psi_b = +0.65)
        psi_b: float,
        # Khai báo giá trị hàm quyết định tại z_b (trái dấu với psi_a); ví dụ có thể nhận: 0.65
        normalized: bool,
        # Khai báo cờ cho biết z_a, z_b đang ở tọa độ chuẩn hóa [-1, 1]^s hay tọa độ vật lý; ví dụ có thể nhận: True
    ) -> np.ndarray:
        # Ví dụ truyền vào: z_a=np.array([0.6, 0.45]), psi_a=-0.82, z_b=np.array([0.2, 0.15]), psi_b=0.65, normalized=True
        # Kết quả trả về: np.array([0.4, 0.3]) (điểm trên dây cung thỏa psi_n(z) ~ 0)
        """Find `z` on segment `[z_a, z_b]` with `psi_n(z) approx 0` via bisection."""
        low_z, low_val = z_a.copy(), psi_a  # => low_z nhận: np.array([0.6, 0.45]); low_val nhận: -0.82
        # Khởi tạo đầu mút trái low_z (sao chép để tránh sửa mảng gốc) và giá trị hàm quyết định tương ứng low_val
        high_z = z_b.copy()  # => high_z nhận: np.array([0.2, 0.15])
        # Khởi tạo đầu mút phải high_z (có giá trị psi trái dấu với low_val)

        for _ in range(self.config.bisection_steps):  # => _ nhận lần lượt: 0, 1, ..., 24 (với bisection_steps = 25)
            # Lặp chia đôi khoảng tìm nghiệm bisection_steps lần (mỗi bước giảm nửa độ dài đoạn thẳng)
            mid_z = 0.5 * (low_z + high_z)  # => mid_z nhận: np.array([0.4, 0.3]) (trung điểm của low_z và high_z)
            # Tính trung điểm mid_z trên đoạn thẳng nối low_z và high_z
            mid_val = float(classifier.decision_function(mid_z, normalized_input=normalized))  # => mid_val nhận: 0.002 (rồi tiến dần về 0.0)
            # Đánh giá giá trị hàm quyết định psi_n tại trung điểm mid_z
            if abs(mid_val) <= 1e-12:
                # Nếu giá trị |psi_n(mid_z)| đã cực nhỏ (<= 1e-12) thì dừng sớm ngay lập tức
                return mid_z
                # Trả về điểm trung điểm mid_z đã nằm chính xác trên biên
            if (low_val > 0.0) == (mid_val > 0.0):
                # Nếu mid_val cùng dấu với low_val thì nghiệm nằm trong nửa đoạn [mid_z, high_z]
                low_z, low_val = mid_z, mid_val  # => low_z nhận: mid_z; low_val nhận: mid_val (thu hẹp nửa khoảng bên trái)
                # Dời đầu mút low_z tới mid_z và cập nhật low_val
            else:
                # Nếu mid_val trái dấu với low_val thì nghiệm nằm trong nửa đoạn [low_z, mid_z]
                high_z = mid_z  # => high_z nhận: mid_z (thu hẹp nửa khoảng bên phải)
                # Dời đầu mút high_z tới mid_z
        return 0.5 * (low_z + high_z)
        # Sau khi chạy đủ bisection_steps bước, trả về trung điểm cuối cùng làm xấp xỉ nghiệm trên biên

    def _solve_sqp_from_guess(
        # Khai báo hàm nội bộ chạy bộ giải SQP (SLSQP) xuất phát từ điểm khởi tạo z_init để chiếu z_anchor lên biên psi_n(z) = 0
        self,
        # Tham số self tham chiếu tới đối tượng ManifoldProjector hiện tại
        classifier: SVMManifoldClassifier,
        # Khai báo bộ phân loại SVM cung cấp psi_n(z) và gradient giải tích
        domain: StateSpace,
        # Khai báo miền trạng thái Omega để lấy cận hộp bounds và các ràng buộc bất đẳng thức (nếu có)
        z_anchor: np.ndarray,
        # Khai báo tọa độ điểm neo x_0 cần cực tiểu hóa khoảng cách tới nó; ví dụ: np.array([0.6, 0.45])
        z_init: np.ndarray,
        # Khai báo điểm xuất phát ban đầu của bộ giải SQP (là z_anchor ở lần thử trực tiếp hoặc z_chord khi warm-start); ví dụ: np.array([0.6, 0.45])
        normalized: bool,
        # Khai báo cờ đang giải trong tọa độ chuẩn hóa [-1, 1]^s hay tọa độ vật lý; ví dụ: True
    ) -> Tuple[np.ndarray, float, bool]:
        # Ví dụ truyền vào: z_anchor=np.array([0.6, 0.45]), z_init=np.array([0.6, 0.45]), normalized=True
        # Kết quả trả về: (z_opt=np.array([0.4, 0.3]), psi_opt=1.2e-6, ok=True)
        """Run SLSQP minimizing `0.5 * ||z - z_anchor||_2^2` s.t. `psi_n(z) = 0`."""
        bounds = domain.scipy_bounds(normalized=normalized)  # => bounds nhận: [(-1.0, 1.0), (-1.0, 1.0)] (khi normalized=True)
        # Lấy danh sách cận biến [(low_i, high_i), ...] theo định dạng của scipy.optimize.minimize
        extra_constraints = domain.scipy_constraints(normalized=normalized)  # => extra_constraints nhận: [] (với BoxDomain) hoặc [{"type": "ineq", ...}] (với ConstrainedDomain)
        # Lấy các ràng buộc bất đẳng thức bổ sung của miền Omega (nếu là ConstrainedDomain)

        def objective_and_grad(z: np.ndarray):
            # Khai báo hàm mục tiêu f(z) = 0.5 * ||z - z_anchor||_2^2 (tương đương cực tiểu ||z - z_anchor||_2 nhưng trơn tại z = z_anchor) kèm gradient grad f(z) = z - z_anchor.
            # Ví dụ truyền vào: z = np.array([0.4, 0.3]) (với z_anchor = np.array([0.6, 0.45]))
            # Kết quả trả về: (0.03125, np.array([-0.2, -0.15]))
            diff = z - z_anchor  # => diff nhận: np.array([-0.2, -0.15])
            # Tính hiệu vector (z - z_anchor), đồng thời chính là gradient của hàm mục tiêu 0.5 * ||z - z_anchor||_2^2
            return 0.5 * float(np.dot(diff, diff)), diff
            # Trả về cặp (giá trị hàm mục tiêu vô hướng, vector gradient) theo chuẩn jac=True của SciPy

        last_eval: list = [None, 0.0, None]  # => last_eval nhận: [None, 0.0, None] (bộ đệm 1 phần tử lưu [z_cuối, psi_cuối, grad_cuối])
        # Khai báo bộ đệm nhỏ dạng list để tránh tính lặp lại decision_and_grad khi SLSQP gọi tuần tự `fun(z)` rồi `jac(z)` tại cùng một điểm z

        def _cached_psi_and_grad(z: np.ndarray) -> Tuple[float, np.ndarray]:
            # Khai báo hàm bọc có cache 1 điểm cho classifier.decision_and_grad(z) giúp giảm một nửa số lần tính kernel trong SLSQP.
            # Ví dụ truyền vào: z = np.array([0.4, 0.3])
            # Kết quả trả về: (psi_v = 1.2e-6, grad_v = np.array([-2.3, -1.7]))
            if last_eval[0] is None or not np.array_equal(z, last_eval[0]):
                # Nếu chưa từng gọi hoặc điểm z mới khác với điểm đã lưu trong last_eval[0]
                psi_v, grad_v = classifier.decision_and_grad(z, normalized_input=normalized)  # => psi_v nhận: 1.2e-6; grad_v nhận: np.array([-2.3, -1.7])
                # Tính đồng thời giá trị psi_n(z) và gradient giải tích grad psi_n(z)
                last_eval[0] = z.copy()  # => last_eval[0] nhận: bản sao np.array([0.4, 0.3])
                # Lưu bản sao tọa độ z vừa tính làm khóa so sánh cho lần gọi liền sau
                last_eval[1] = psi_v  # => last_eval[1] nhận: 1.2e-6
                # Lưu giá trị psi_n(z) vào bộ đệm
                last_eval[2] = grad_v  # => last_eval[2] nhận: np.array([-2.3, -1.7])
                # Lưu vector gradient vào bộ đệm
            return last_eval[1], last_eval[2]
            # Trả về cặp (psi_n(z), grad psi_n(z)) từ bộ đệm

        eq_constraint = {
            # Tạo từ điển ràng buộc đẳng thức psi_n(z) = 0 cho scipy.optimize.minimize
            "type": "eq",
            # Loại ràng buộc "eq" yêu cầu hàm ràng buộc fun(z) == 0
            "fun": lambda z: _cached_psi_and_grad(z)[0],
            # Hàm tính giá trị ràng buộc psi_n(z) thông qua bộ đệm _cached_psi_and_grad
            "jac": lambda z: _cached_psi_and_grad(z)[1],
            # Hàm tính Jacobian (gradient) của ràng buộc psi_n(z) dùng lại kết quả trong bộ đệm
        }  # => eq_constraint nhận: {'type': 'eq', 'fun': <lambda>, 'jac': <lambda>}
        # Hoàn tất định nghĩa ràng buộc đẳng thức đa tạp eq_constraint
        constraints = [eq_constraint] + extra_constraints  # => constraints nhận: [eq_constraint] (hoặc kèm các ràng buộc bất đẳng thức của ConstrainedDomain)
        # Ghép ràng buộc đẳng thức psi_n(z) = 0 với các ràng buộc miền bổ sung thành danh sách constraints đầy đủ

        res = minimize(
            # Gọi bộ giải tối ưu có ràng buộc của SciPy để tìm điểm chiếu tối ưu z_opt
            objective_and_grad,
            # Truyền hàm mục tiêu trả về cả (giá trị, gradient)
            x0=z_init,
            # Truyền điểm khởi tạo ban đầu z_init cho thuật toán lặp
            method=self.config.method,
            # Chọn phương pháp tối ưu (mặc định "SLSQP")
            jac=True,
            # Báo cho SciPy biết hàm mục tiêu trả về đồng thời cả giá trị lẫn gradient
            bounds=bounds,
            # Truyền cận hình hộp của các biến tọa độ
            constraints=constraints,
            # Truyền danh sách ràng buộc gồm psi_n(z) = 0 và các ràng buộc miền (nếu có)
            options={
                # Bắt đầu từ điển tùy chọn hội tụ cho bộ giải SLSQP
                "ftol": self.config.ftol,
                # Ngưỡng sai số hàm mục tiêu để dừng (mặc định 1e-9)
                "maxiter": self.config.maxiter,
                # Số vòng lặp tối đa (mặc định 200)
                "disp": False,
                # Tắt in nhật ký chi tiết của SciPy ra stdout
            },
            # Kết thúc từ điển options
        )  # => res nhận: OptimizeResult(x=array([0.4, 0.3]), fun=0.03125, success=True, nit=8, ...)
        # Lưu đối tượng kết quả tối ưu OptimizeResult vào biến res
        z_opt = np.asarray(res.x, dtype=float)  # => z_opt nhận: np.array([0.4, 0.3]) shape (2,)
        # Trích xuất vector nghiệm tối ưu res.x dưới dạng mảng float
        # Clip tiny numerical bound violations (e.g. 1.0000000000001)
        low_b = np.array([b[0] for b in bounds], dtype=float)  # => low_b nhận: np.array([-1.0, -1.0])
        # Gom các cận dưới của từng trục thành mảng 1D low_b
        high_b = np.array([b[1] for b in bounds], dtype=float)  # => high_b nhận: np.array([1.0, 1.0])
        # Gom các cận trên của từng trục thành mảng 1D high_b
        z_opt = np.clip(z_opt, low_b, high_b)  # => z_opt nhận: np.array([0.4, 0.3]) đã đảm bảo nằm chặt trong [low_b, high_b]
        # Ép chặt z_opt vào đúng đoạn [low_b, high_b] để loại bỏ sai số số học nhỏ kiểu 1.0000000000001

        psi_opt = float(classifier.decision_function(z_opt, normalized_input=normalized))  # => psi_opt nhận: 1.2e-6
        # Đánh giá lại giá trị thực tế psi_n(z_opt) sau khi đã cắt biên
        ok = abs(psi_opt) <= self.config.manifold_tol  # => ok nhận: True (vì |1.2e-6| <= 1e-4)
        # Kiểm tra nghiệm có nằm đủ sát đa tạp biên psi_n(z) = 0 trong sai số manifold_tol hay không
        return z_opt, psi_opt, ok
        # Trả về bộ ba (nghiệm z_opt, giá trị psi_opt, cờ thành công ok)

    def _is_distinct_and_feasible(
        # Khai báo hàm nội bộ kiểm tra điểm ứng viên vừa nằm trong miền Omega vừa cách đủ xa mọi điểm mẫu đã có
        self,
        # Tham số self tham chiếu tới đối tượng ManifoldProjector hiện tại
        x_candidate: np.ndarray,
        # Khai báo tọa độ vật lý của điểm ứng viên; ví dụ: np.array([0.8, 0.6])
        z_candidate: np.ndarray,
        # Khai báo tọa độ làm việc của điểm ứng viên dùng để đo khoảng cách tránh trùng; ví dụ: np.array([0.4, 0.3])
        domain: StateSpace,
        # Khai báo không gian trạng thái Omega để kiểm tra tính khả thi domain.contains(x_candidate)
        existing_Z: np.ndarray,
        # Khai báo ma trận tọa độ làm việc của các mẫu đã có shape (n, s); ví dụ shape (100, 2)
    ) -> bool:
        # Ví dụ truyền vào: x_candidate=np.array([0.8, 0.6]), z_candidate=np.array([0.4, 0.3]), existing_Z shape (100, 2)
        # Kết quả trả về: True (nếu x_candidate thuộc Omega và khoảng cách nhỏ nhất tới existing_Z >= 5e-4), ngược lại False
        if not bool(domain.contains(x_candidate)):
            # Kiểm tra điểm ứng viên có nằm trong miền Omega (cả hình hộp lẫn ràng buộc phi tuyến) không
            return False
            # Loại ngay nếu điểm nằm ngoài miền khả thi Omega
        if existing_Z.shape[0] == 0:
            # Nếu tập mẫu hiện có đang rỗng thì không thể có điểm trùng lặp
            return True
            # Trả về True ngay lập tức
        min_dist = float(np.min(np.linalg.norm(existing_Z - z_candidate, axis=1)))  # => min_dist nhận: 0.085 (khoảng cách Euclid nhỏ nhất tới điểm đã có gần nhất)
        # Tính khoảng cách nhỏ nhất từ z_candidate đến tất cả các điểm hiện có trong existing_Z
        return min_dist >= self.config.min_sample_distance
        # Chấp nhận điểm (True) nếu khoảng cách nhỏ nhất lớn hơn hoặc bằng ngưỡng min_sample_distance (mặc định 5e-4)

    def project(
        # Khai báo phương thức công khai chính: chọn điểm neo x_0 trong Omega và chiếu lên biên psi_n(x) = 0 (Phương trình 5) kèm cơ chế warm-start và thử lại
        self,
        # Tham số self tham chiếu tới đối tượng ManifoldProjector hiện tại
        classifier: SVMManifoldClassifier,
        # Khai báo bộ phân loại SVM hiện tại đại diện cho đa tạp psi_n(x) = 0
        domain: StateSpace,
        # Khai báo miền trạng thái Omega
        existing_X: np.ndarray,
        # Khai báo tập các điểm mẫu đã thu thập (tọa độ vật lý) shape (n, s); ví dụ shape (100, 2)
        existing_y: np.ndarray,
        # Khai báo mảng nhãn {-1, +1} tương ứng shape (n,) (dùng tìm điểm trái dấu khi cần bisection warm-start); ví dụ shape (100,)
        query_strategy: SamplingStrategy = "uniform",
        # Khai báo chiến lược rút điểm neo x_0 (mặc định "uniform"); ví dụ có thể nhận: "uniform", "lhs", "sobol"
        rng: Optional[np.random.Generator] = None,
        # Khai báo bộ sinh số ngẫu nhiên tùy chọn (mặc định None); ví dụ: np.random.default_rng(42)
        x_anchor_override: Optional[np.ndarray] = None,
        # Khai báo điểm neo x_0 chỉ định thủ công cho lần thử đầu tiên (hữu ích khi kiểm thử/minh họa; mặc định None); ví dụ: np.array([1.2, 0.9]) hoặc None
    ) -> ProjectionResult:
        # Ví dụ truyền vào: classifier, domain, existing_X shape (100, 2), existing_y shape (100,), query_strategy="uniform", rng=default_rng(42)
        # Kết quả trả về: ProjectionResult(x_star=array([0.8, 0.6]), x_anchor=array([1.2, 0.9]), psi_value=1.2e-6, distance=0.5, converged=True, used_warmstart=False, n_attempts=1)
        """Sample `x_0 in Omega` and project onto `psi_n(x) = 0` via SQP (Equation 5)."""
        rng = rng or np.random.default_rng()  # => rng nhận: bộ sinh rng đã truyền hoặc Generator(PCG64) mới
        # Đảm bảo luôn có bộ sinh số ngẫu nhiên hợp lệ
        use_norm = bool(self.normalize_domain and classifier.normalize_domain)  # => use_norm nhận: True (chỉ chuẩn hóa khi cả projector và classifier đều bật chuẩn hóa)
        # Xác định không gian tọa độ làm việc có sử dụng chuẩn hóa [-1, 1]^s hay không
        Z_train = domain.to_normalized(existing_X) if use_norm else existing_X  # => Z_train nhận: np.ndarray shape (100, 2) trong [-1, 1]^2
        # Chuyển tập điểm đã có existing_X sang tọa độ làm việc để đo khoảng cách tránh trùng và tìm điểm trái dấu

        best_fallback: Optional[ProjectionResult] = None  # => best_fallback nhận: None
        # Khai báo biến lưu nghiệm dự phòng tốt nhất (có |psi_val| nhỏ nhất và hợp lệ) phòng khi cả max_retries lần đều không hội tụ tuyệt đối

        for attempt in range(1, self.config.max_retries + 1):  # => attempt nhận lần lượt: 1, 2, ..., 12 (dừng ngay khi chiếu thành công)
            # Lặp tối đa max_retries lần với các điểm neo x_0 khác nhau cho đến khi tìm được điểm biên hội tụ và không trùng lặp
            if x_anchor_override is not None and attempt == 1:
                # Ở lần thử đầu tiên, nếu người dùng truyền sẵn điểm neo x_anchor_override thì dùng điểm đó
                x0 = np.asarray(x_anchor_override, dtype=float).ravel()  # => x0 nhận: np.array([1.2, 0.9]) shape (2,)
                # Chuẩn hóa điểm neo chỉ định về vector 1D kiểu float
            else:
                # Ở các lần thử bình thường (hoặc khi thử lại từ lần 2 trở đi), rút ngẫu nhiên một điểm neo x_0 mới trong Omega
                x0 = domain.sample(1, strategy=query_strategy, rng=rng)[0]  # => x0 nhận: np.array([1.2, 0.9]) shape (2,)
                # Sinh 1 điểm trong Omega và lấy phần tử [0] thành vector 1D

            z0 = domain.to_normalized(x0) if use_norm else x0.copy()  # => z0 nhận: np.array([0.6, 0.45]) shape (2,)
            # Chuyển điểm neo x0 sang tọa độ làm việc z0

            # 1) Direct SQP from x^{(0)} = z0 as stated in Algorithm 2.1
            z_star, psi_val, ok = self._solve_sqp_from_guess(
                # Bước 1: Chạy SQP trực tiếp xuất phát ngay từ z0 đúng theo phát biểu gốc của Thuật toán 2.1
                classifier=classifier,
                # Truyền bộ phân loại SVM
                domain=domain,
                # Truyền miền Omega
                z_anchor=z0,
                # Điểm đích cần cực tiểu khoảng cách là z0
                z_init=z0,
                # Điểm khởi tạo ban đầu cũng là z0
                normalized=use_norm,
                # Truyền cờ chế độ tọa độ chuẩn hóa
            )  # => z_star nhận: np.array([0.4, 0.3]); psi_val nhận: 1.2e-6; ok nhận: True
            # Thu kết quả chiếu trực tiếp gồm tọa độ z_star, giá trị psi_val và trạng thái hội tụ ok
            x_star = domain.from_normalized(z_star) if use_norm else z_star  # => x_star nhận: np.array([0.8, 0.6]) shape (2,)
            # Quy đổi điểm chiếu tối ưu về tọa độ vật lý trong Omega
            used_warmstart = False  # => used_warmstart nhận: False
            # Đánh dấu bước này chưa phải dùng khởi tạo ấm bisection

            if ok and self._is_distinct_and_feasible(x_star, z_star, domain, Z_train):
                # Nếu SQP trực tiếp hội tụ sát biên (|psi| <= tol) VÀ điểm thu được nằm trong Omega, không trùng mẫu cũ
                return ProjectionResult(
                    # Đóng gói và trả về ngay kết quả chiếu thành công
                    x_star=x_star,
                    # Tọa độ vật lý điểm biên tối ưu (ví dụ [0.8, 0.6])
                    x_anchor=x0,
                    # Tọa độ điểm neo ban đầu (ví dụ [1.2, 0.9])
                    psi_value=psi_val,
                    # Giá trị hàm quyết định tại điểm chiếu (ví dụ 1.2e-6)
                    distance=float(np.linalg.norm(x_star - x0)),
                    # Khoảng cách Euclid từ neo x0 tới x_star (ví dụ 0.5)
                    converged=True,
                    # Đánh dấu đã hội tụ thành công
                    used_warmstart=False,
                    # Đánh dấu không cần dùng warm-start
                    n_attempts=attempt,
                    # Ghi nhận số lần thử đã dùng (ví dụ 1)
                )
                # Kết thúc hàm và trả về ProjectionResult

            # 2) Chord-bisection warm-start when z0 lies in a flat RBF tail (grad psi ~ 0)
            if self.config.use_bisection_warmstart:
                # Bước 2: Nếu SQP trực tiếp thất bại (thường do z0 nằm ở đuôi phẳng của RBF nơi grad psi ~ 0), thử khởi tạo ấm bằng chia đôi dây cung
                psi_0 = float(classifier.decision_function(z0, normalized_input=use_norm))  # => psi_0 nhận: -0.82 (dấu âm -> ngoài vùng P)
                # Tính giá trị hàm quyết định tại điểm neo z0 để biết dấu của nó
                opp_mask = (existing_y > 0) if (psi_0 <= 0.0) else (existing_y < 0)  # => opp_mask nhận: mảng bool shape (100,) chọn các mẫu huấn luyện có nhãn trái dấu với psi_0 (nhãn +1)
                # Tạo mặt nạ chọn các điểm huấn luyện thuộc lớp đối diện với dấu của psi_0
                if np.any(opp_mask):
                    # Nếu tồn tại ít nhất một điểm huấn luyện thuộc lớp trái dấu
                    Z_opp = Z_train[opp_mask]  # => Z_opp nhận: mảng tọa độ các điểm lớp đối diện, ví dụ shape (28, 2)
                    # Lọc lấy tọa độ làm việc của các điểm thuộc lớp trái dấu
                    dists = np.linalg.norm(Z_opp - z0, axis=1)  # => dists nhận: mảng khoảng cách shape (28,) từ z0 tới từng điểm lớp đối diện
                    # Tính khoảng cách Euclid từ z0 tới tất cả các điểm lớp đối diện
                    z_opp = Z_opp[int(np.argmin(dists))]  # => z_opp nhận: np.array([0.2, 0.15]) (điểm trái dấu gần z0 nhất)
                    # Chọn điểm trái dấu gần z0 nhất để đoạn thẳng [z0, z_opp] cắt biên ở vùng gần x_0 nhất
                    psi_opp = float(
                        # Tính giá trị hàm quyết định psi_n tại điểm trái dấu z_opp
                        classifier.decision_function(z_opp, normalized_input=use_norm)
                        # Đánh giá psi_n(z_opp) trong cùng không gian tọa độ làm việc
                    )  # => psi_opp nhận: 0.65 (dấu dương -> trái dấu với psi_0 = -0.82)
                    # Lưu giá trị psi_opp kiểu float
                    if (psi_0 > 0.0) != (psi_opp > 0.0):
                        # Xác nhận hai đầu mút z0 và z_opp thực sự trái dấu nhau (đảm bảo tồn tại nghiệm psi_n(z) = 0 trên đoạn thẳng theo định lý giá trị trung gian)
                        z_chord = self._bisection_on_chord(
                            # Dùng chia đôi trên dây cung [z0, z_opp] tìm điểm khởi tạo z_chord nằm sát biên psi_n = 0
                            classifier, z0, psi_0, z_opp, psi_opp, normalized=use_norm
                            # Truyền bộ phân loại, hai đầu mút cùng giá trị psi và cờ chuẩn hóa
                        )  # => z_chord nhận: np.array([0.4, 0.3]) (điểm cắt biên trên dây cung)
                        # Lưu điểm khởi tạo ấm tìm được trên dây cung vào z_chord
                        z_ws, psi_ws, ok_ws = self._solve_sqp_from_guess(
                            # Chạy lại SQP để tối ưu khoảng cách tới z0, nhưng lần này xuất phát từ z_chord nơi gradient mạnh
                            classifier=classifier,
                            # Truyền bộ phân loại SVM
                            domain=domain,
                            # Truyền miền Omega
                            z_anchor=z0,
                            # Vẫn giữ mục tiêu cực tiểu khoảng cách tới điểm neo z0
                            z_init=z_chord,
                            # Xuất phát từ điểm ấm z_chord trên biên
                            normalized=use_norm,
                            # Truyền cờ chuẩn hóa
                        )  # => z_ws nhận: np.array([0.4, 0.3]); psi_ws nhận: 8.5e-7; ok_ws nhận: True
                        # Nhận kết quả tối ưu SQP có khởi tạo ấm
                        if not ok_ws:
                            # Nếu SLSQP vẫn không cải thiện được từ z_chord thì bản thân điểm chia đôi z_chord đã nằm trên biên psi_n = 0
                            # The bisection root itself lies on psi_n(z) = 0
                            psi_chord = float(
                                # Đánh giá lại giá trị hàm quyết định tại chính nghiệm chia đôi z_chord
                                classifier.decision_function(z_chord, normalized_input=use_norm)
                                # Gọi decision_function trên z_chord
                            )  # => psi_chord nhận: 2.1e-8
                            # Lưu giá trị psi tại z_chord
                            if abs(psi_chord) <= self.config.manifold_tol:
                                # Nếu z_chord thỏa mãn sai số biên manifold_tol
                                z_ws, psi_ws, ok_ws = z_chord, psi_chord, True  # => z_ws nhận: z_chord; psi_ws nhận: 2.1e-8; ok_ws nhận: True
                                # Chấp nhận chính điểm chia đôi z_chord làm nghiệm chiếu hợp lệ

                        x_ws = domain.from_normalized(z_ws) if use_norm else z_ws  # => x_ws nhận: np.array([0.8, 0.6])
                        # Quy đổi nghiệm ấm z_ws về tọa độ vật lý trong Omega
                        used_warmstart = True  # => used_warmstart nhận: True
                        # Đánh dấu lần thử này đã sử dụng cơ chế khởi tạo ấm bisection
                        if ok_ws and self._is_distinct_and_feasible(x_ws, z_ws, domain, Z_train):
                            # Nếu nghiệm ấm hội tụ sát biên và hợp lệ, không trùng lặp với mẫu cũ
                            return ProjectionResult(
                                # Đóng gói và trả về kết quả chiếu thành công nhờ warm-start
                                x_star=x_ws,
                                # Tọa độ vật lý điểm biên (ví dụ [0.8, 0.6])
                                x_anchor=x0,
                                # Tọa độ điểm neo x0
                                psi_value=psi_ws,
                                # Giá trị psi_n tại x_ws (ví dụ 8.5e-7)
                                distance=float(np.linalg.norm(x_ws - x0)),
                                # Khoảng cách Euclid ||x_ws - x0||_2
                                converged=True,
                                # Đánh dấu đã hội tụ
                                used_warmstart=True,
                                # Đánh dấu đã sử dụng warm-start
                                n_attempts=attempt,
                                # Ghi nhận số lượt thử đã dùng
                            )
                            # Trả về ProjectionResult
                        x_star, z_star, psi_val = x_ws, z_ws, psi_ws  # => x_star nhận: x_ws; z_star nhận: z_ws; psi_val nhận: psi_ws
                        # Cập nhật ứng viên hiện tại bằng kết quả ấm để so sánh lưu vào best_fallback nếu chưa trả về được

            if best_fallback is None or abs(psi_val) < abs(best_fallback.psi_value):
                # Nếu chưa có phương án dự phòng hoặc ứng viên lần thử này nằm gần biên hơn (|psi_val| nhỏ hơn)
                if self._is_distinct_and_feasible(x_star, z_star, domain, Z_train):
                    # Chỉ lưu làm dự phòng nếu điểm thực sự thuộc miền Omega và khác biệt với mẫu đã có
                    best_fallback = ProjectionResult(
                        # Cập nhật đối tượng dự phòng tốt nhất (với converged=False vì chưa đạt ngưỡng tol)
                        x_star=x_star,
                        # Tọa độ vật lý ứng viên gần biên nhất hiện tại
                        x_anchor=x0,
                        # Tọa độ điểm neo tương ứng
                        psi_value=psi_val,
                        # Giá trị psi_n tại ứng viên dự phòng
                        distance=float(np.linalg.norm(x_star - x0)),
                        # Khoảng cách chiếu tương ứng
                        converged=False,
                        # Đánh dấu chưa hội tụ đạt ngưỡng manifold_tol
                        used_warmstart=used_warmstart,
                        # Ghi lại có dùng warm-start hay không
                        n_attempts=attempt,
                        # Ghi lại lượt thử tìm thấy phương án dự phòng này
                    )  # => best_fallback nhận: ProjectionResult(x_star=..., psi_value=0.003, converged=False, ...)
                    # Lưu phương án dự phòng tốt nhất vào best_fallback

        if best_fallback is not None:
            # Nếu chạy hết max_retries lần không có nghiệm hội tụ tuyệt đối, nhưng có ít nhất một phương án dự phòng hợp lệ
            return best_fallback
            # Trả về điểm dự phòng gần biên nhất tìm được

        # Ultimate fallback: return a fresh exploratory sample in Omega
        x_rand = domain.sample(1, strategy=query_strategy, rng=rng)[0]  # => x_rand nhận: np.array([-0.45, 1.32]) (điểm thăm dò ngẫu nhiên trong Omega)
        # Phương án cuối cùng khi ngay cả best_fallback cũng không có: lấy 1 điểm ngẫu nhiên mới trong Omega để vòng lặp học không bị kẹt
        psi_rand = float(classifier.decision_function(x_rand, normalized_input=False))  # => psi_rand nhận: -0.61
        # Tính giá trị hàm quyết định tại điểm ngẫu nhiên x_rand để ghi nhật ký
        return ProjectionResult(
            # Đóng gói và trả về kết quả dự phòng cuối cùng (distance=0.0, converged=False)
            x_star=x_rand,
            # Điểm trả về chính là điểm ngẫu nhiên x_rand
            x_anchor=x_rand,
            # Điểm neo trùng với điểm trả về
            psi_value=psi_rand,
            # Giá trị psi_n(x_rand)
            distance=0.0,
            # Khoảng cách chiếu bằng 0.0 vì không chiếu
            converged=False,
            # Đánh dấu không hội tụ
            used_warmstart=False,
            # Đánh dấu không dùng warm-start
            n_attempts=self.config.max_retries,
            # Ghi nhận đã chạy hết toàn bộ max_retries lượt thử (ví dụ 12)
        )
        # Trả về ProjectionResult dự phòng cuối cùng
