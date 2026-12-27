"""Kernel functions K(x, y) and exact analytical spatial gradients for SQP.

Responsibility:
    Provides positive-definite kernel functions K: R^s x R^s -> R together with
    exact analytical derivatives d/dx K(s_j, x) required to compute the Jacobian
    of the SVM decision manifold psi_n(x) = 0 during SQP optimization (Eq. 4 & 5).
"""

from __future__ import annotations
# Bật tính năng trì hoãn đánh giá type annotations để tham chiếu kiểu dữ liệu linh hoạt trong file

from abc import ABC, abstractmethod
# Nhập lớp cơ sở trừu tượng ABC và decorator @abstractmethod để định nghĩa giao diện chung cho mọi hàm nhân (kernel)
from typing import Callable, Optional, Tuple
# Nhập các kiểu gợi ý (type hints) cho hàm tùy biến, giá trị tùy chọn và tuple kết quả (k_val, dk_dx)

import numpy as np
# Nhập thư viện NumPy để thực hiện các phép toán đại số tuyến tính và vector hóa
from scipy.spatial.distance import cdist
# Nhập hàm cdist của SciPy để tính nhanh ma trận khoảng cách theo từng cặp điểm (Euclidean, bình phương Euclidean, L1)

from .config import KernelConfig
# Nhập lớp cấu hình KernelConfig từ module config để khởi tạo kernel trong hàm factory build_kernel


class BaseKernel(ABC):
    # Khai báo lớp trừu tượng BaseKernel định nghĩa giao diện chuẩn cho mọi hàm nhân K(x, y) xác định dương
    """Abstract kernel interface supporting Gram matrices and spatial gradients."""

    @abstractmethod
    # Đánh dấu phương thức trừu tượng bắt buộc mọi lớp kernel con phải cài đặt toán tử gọi kernel(X, Y)
    def __call__(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm tính ma trận Gram K(X, Y) có kích thước (m, n) giữa hai tập điểm X và Y.
        # Khai báo tham số: X (shape (m, s), ví dụ np.array([[0.0, 0.0], [1.0, 0.0]])), Y (shape (n, s), ví dụ np.array([[0.0, 0.0]]))
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.0, 0.0]]), Y = np.array([[0.0, 0.0]]) (với GRBF gamma=0.5)
        # Kết quả trả về: np.array([[1.0], [0.6065]]) shape (2, 1)
        """Compute kernel matrix K(X, Y) of shape `(m, n)` for `X: (m, s)`, `Y: (n, s)`."""

    @abstractmethod
    # Đánh dấu phương thức trừu tượng bắt buộc mọi lớp kernel con phải cài đặt hàm tính đồng thời giá trị và gradient theo x
    def value_and_grad(self, support_vectors: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Khai báo hàm tính đồng thời vector giá trị k_j = K(s_j, x) shape (m,) và ma trận đạo hàm riêng grad_x K(s_j, x) shape (m, s).
        # Khai báo tham số: support_vectors (shape (m, s), ví dụ np.array([[0.0, 0.0], [1.0, 0.0]])), x (shape (s,), ví dụ np.array([1.0, 0.0]))
        # Ví dụ truyền vào: support_vectors = np.array([[0.0, 0.0], [1.0, 0.0]]), x = np.array([1.0, 0.0]) (với GRBF gamma=0.5)
        # Kết quả trả về: (k_val = np.array([0.6065, 1.0]), dk_dx = np.array([[-0.6065, 0.0], [0.0, 0.0]]))
        """Compute `k_j = K(s_j, x)` of shape `(m,)` and `grad_x K(s_j, x)` of shape `(m, s)`."""


class GRBFKernel(BaseKernel):
    # Khai báo lớp hàm nhân Gaussian Radial Basis Function (GRBF): K(x, y) = exp(-gamma * ||x - y||_2^2) (Phương trình 4)
    """Gaussian Radial Basis Function (GRBF) kernel (Equation 4):
        K_RBF(x, y) = exp(-gamma * ||x - y||_2^2),   where gamma = 1 / (2 * sigma^2).
    """

    def __init__(self, gamma: float) -> None:
        # Khai báo hàm khởi tạo kernel GRBF từ tham số độ rộng ngược gamma = 1 / (2 * sigma^2).
        # Khai báo tham số gamma: số thực dương; ví dụ có thể nhận: 0.5, 1.5, 10.0
        # Ví dụ truyền vào: gamma = 0.5 -> trả về None (lưu self.gamma = 0.5)
        if gamma <= 0:
            # Kiểm tra gamma phải dương nghiêm ngặt (> 0) để kernel xác định dương hợp lệ
            raise ValueError("GRBF gamma must be strictly positive.")
            # Ném lỗi ValueError nếu gamma <= 0
        self.gamma = float(gamma)  # => self.gamma nhận: 0.5
        # Lưu tham số gamma dưới dạng số thực float

    @classmethod
    # Đánh dấu phương thức lớp cho phép khởi tạo GRBF từ độ lệch chuẩn sigma (gọi GRBFKernel.from_bandwidth(sigma))
    def from_bandwidth(cls, sigma: float) -> "GRBFKernel":
        # Khai báo hàm tạo GRBFKernel trực tiếp từ bề rộng (bandwidth) sigma theo ký hiệu Phương trình (4).
        # Khai báo tham số sigma: độ lệch chuẩn dương của hàm Gauss; ví dụ có thể nhận: 1.0, 0.5, 0.2
        # Ví dụ truyền vào: sigma = 1.0
        # Kết quả trả về: GRBFKernel(gamma=0.5) (vì 1 / (2 * 1.0^2) = 0.5)
        """Construct from standard-deviation bandwidth `sigma` in Eq. (4)."""
        if sigma <= 0:
            # Kiểm tra bề rộng sigma phải lớn hơn 0
            raise ValueError("Bandwidth sigma must be strictly positive.")
            # Ném lỗi ValueError nếu sigma <= 0
        return cls(gamma=1.0 / (2.0 * sigma * sigma))
        # Quy đổi sigma sang gamma = 1 / (2 * sigma^2) rồi trả về đối tượng GRBFKernel mới

    @property
    # Biến bandwidth thành thuộc tính chỉ đọc để quy đổi ngược từ gamma sang sigma
    def bandwidth(self) -> float:
        # Khai báo thuộc tính tính độ lệch chuẩn Gauss tương đương sigma = 1 / sqrt(2 * gamma).
        # Ví dụ truyền vào: self (với self.gamma = 0.5)
        # Kết quả trả về: 1.0 (kiểu float)
        """Equivalent Gaussian standard deviation `sigma = 1 / sqrt(2 * gamma)`."""
        return float(1.0 / np.sqrt(2.0 * self.gamma))
        # Tính và trả về giá trị sigma tương ứng với self.gamma hiện tại

    def __call__(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm tính ma trận kernel GRBF K(X, Y) = exp(-gamma * ||x_i - y_j||_2^2).
        # Khai báo tham số: X (ví dụ np.array([[0.0, 0.0], [1.0, 0.0]])), Y (ví dụ np.array([[0.0, 0.0]]))
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.0, 0.0]]), Y = np.array([[0.0, 0.0]]) (với gamma=0.5)
        # Kết quả trả về: np.array([[1.0], [0.60653066]]) shape (2, 1)
        X_2d = np.atleast_2d(np.asarray(X, dtype=float))  # => X_2d nhận: np.array([[0.0, 0.0], [1.0, 0.0]]) shape (2, 2)
        # Chuyển X sang mảng NumPy 2D kiểu float để tính khoảng cách cặp điểm
        Y_2d = np.atleast_2d(np.asarray(Y, dtype=float))  # => Y_2d nhận: np.array([[0.0, 0.0]]) shape (1, 2)
        # Chuyển Y sang mảng NumPy 2D kiểu float
        sq_dists = cdist(X_2d, Y_2d, metric="sqeuclidean")  # => sq_dists nhận: np.array([[0.0], [1.0]]) shape (2, 1)
        # Tính ma trận bình phương khoảng cách Euclid ||x_i - y_j||_2^2 giữa mọi cặp điểm (X_2d, Y_2d)
        return np.exp(-self.gamma * sq_dists)
        # Áp dụng hàm mũ exp(-gamma * sq_dists) và trả về ma trận Gram shape (m, n)

    def value_and_grad(
        # Khai báo hàm tính đồng thời giá trị K(s_j, x) và gradient giải tích d/dx K(s_j, x) của kernel GRBF
        self, support_vectors: np.ndarray, x: np.ndarray
        # Khai báo tham số: support_vectors (m vector hỗ trợ shape (m, s), ví dụ [[0, 0], [1, 0]]), x (điểm cần tính đạo hàm shape (s,), ví dụ [1, 0])
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Ví dụ truyền vào: support_vectors = np.array([[0.0, 0.0], [1.0, 0.0]]), x = np.array([1.0, 0.0]) (với gamma=0.5)
        # Kết quả trả về: (k_val = np.array([0.6065, 1.0]), dk_dx = np.array([[-0.6065, 0.0], [0.0, 0.0]]))
        diff = support_vectors - x  # shape (m, s): s_j - x  # => diff nhận: np.array([[-1.0, 0.0], [0.0, 0.0]]) shape (2, 2)
        # Tính hiệu từng hàng (s_j - x) giữa mỗi vector hỗ trợ và điểm x nhờ cơ chế broadcasting
        sq_dist = np.einsum("ij,ij->i", diff, diff)  # => sq_dist nhận: np.array([1.0, 0.0]) shape (2,)
        # Tính nhanh bình phương chuẩn Euclid ||s_j - x||_2^2 cho từng hàng bằng phép tổng tích Einstein
        k_val = np.exp(-self.gamma * sq_dist)  # shape (m,)  # => k_val nhận: np.array([0.60653066, 1.0]) shape (2,)
        # Tính vector giá trị kernel K(s_j, x) = exp(-gamma * ||s_j - x||_2^2)
        # d/dx exp(-gamma ||s_j - x||^2) = 2 * gamma * exp(...) * (s_j - x)
        dk_dx = (2.0 * self.gamma * k_val)[:, None] * diff  # => dk_dx nhận: np.array([[-0.60653066, 0.0], [0.0, 0.0]]) shape (2, 2)
        # Áp dụng công thức đạo hàm giải tích theo x (nhân từng hàng diff với hệ số vô hướng 2 * gamma * k_val[j])
        return k_val, dk_dx
        # Trả về cặp (vector giá trị kernel k_val, ma trận đạo hàm riêng dk_dx)


class PolynomialKernel(BaseKernel):
    # Khai báo lớp hàm nhân đa thức: K(x, y) = (gamma * <x, y> + coef0)^degree
    """Polynomial kernel: K(x, y) = (gamma * <x, y> + coef0)^degree."""

    def __init__(self, gamma: float, degree: int = 3, coef0: float = 1.0) -> None:
        # Khai báo hàm khởi tạo kernel đa thức với hệ số tỉ lệ gamma, bậc degree và hằng số coef0.
        # Khai báo tham số: gamma (ví dụ 0.5), degree (bậc đa thức, mặc định 3; ví dụ 2, 3), coef0 (hằng số tự do, mặc định 1.0; ví dụ 0.0, 1.0)
        # Ví dụ truyền vào: gamma=0.5, degree=3, coef0=1.0 -> trả về None (lưu các tham số lên self)
        self.gamma = float(gamma)  # => self.gamma nhận: 0.5
        # Lưu hệ số nhân tích vô hướng gamma dạng float
        self.degree = int(degree)  # => self.degree nhận: 3
        # Lưu bậc đa thức degree dạng số nguyên int
        self.coef0 = float(coef0)  # => self.coef0 nhận: 1.0
        # Lưu hằng số dịch chuyển coef0 dạng float

    def __call__(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm tính ma trận kernel đa thức K(X, Y) = (gamma * X Y^T + coef0)^degree.
        # Khai báo tham số: X (ví dụ np.array([[0.0, 0.0], [1.0, 0.0]])), Y (ví dụ np.array([[1.0, 0.0]]))
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.0, 0.0]]), Y = np.array([[1.0, 0.0]]) (gamma=0.5, degree=3, coef0=1.0)
        # Kết quả trả về: np.array([[1.0], [3.375]]) shape (2, 1) (vì (0+1)^3=1.0 và (0.5+1)^3=3.375)
        X_2d = np.atleast_2d(np.asarray(X, dtype=float))  # => X_2d nhận: np.array([[0.0, 0.0], [1.0, 0.0]]) shape (2, 2)
        # Chuẩn hóa X thành ma trận 2D kiểu float
        Y_2d = np.atleast_2d(np.asarray(Y, dtype=float))  # => Y_2d nhận: np.array([[1.0, 0.0]]) shape (1, 2)
        # Chuẩn hóa Y thành ma trận 2D kiểu float
        return (self.gamma * (X_2d @ Y_2d.T) + self.coef0) ** self.degree
        # Tính ma trận tích vô hướng X_2d @ Y_2d.T, nhân gamma, cộng coef0 rồi lũy thừa degree và trả về

    def value_and_grad(
        # Khai báo hàm tính giá trị và gradient giải tích d/dx (gamma * <s_j, x> + coef0)^d = d * gamma * (gamma * <s_j, x> + coef0)^(d-1) * s_j
        self, support_vectors: np.ndarray, x: np.ndarray
        # Khai báo tham số: support_vectors (shape (m, s), ví dụ [[0, 0], [1, 0]]), x (shape (s,), ví dụ [1, 0])
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Ví dụ truyền vào: support_vectors = np.array([[0.0, 0.0], [1.0, 0.0]]), x = np.array([1.0, 0.0]) (gamma=0.5, degree=3, coef0=1.0)
        # Kết quả trả về: (k_val = np.array([1.0, 3.375]), dk_dx = np.array([[0.0, 0.0], [3.375, 0.0]]))
        inner = self.gamma * (support_vectors @ x) + self.coef0  # => inner nhận: np.array([1.0, 1.5]) shape (2,)
        # Tính biểu thức tuyến tính bên trong (gamma * <s_j, x> + coef0) cho từng vector hỗ trợ s_j
        k_val = inner ** self.degree  # => k_val nhận: np.array([1.0, 3.375]) shape (2,)
        # Nâng lũy thừa bậc degree để thu được giá trị kernel K(s_j, x)
        factor = self.degree * self.gamma * (inner ** (self.degree - 1))  # => factor nhận: np.array([1.5, 3.375]) shape (2,)
        # Tính hệ số đạo hàm theo quy tắc hàm hợp: d * gamma * inner^(d - 1)
        dk_dx = factor[:, None] * support_vectors  # => dk_dx nhận: np.array([[0.0, 0.0], [3.375, 0.0]]) shape (2, 2)
        # Nhân từng hệ số factor[j] với vector hỗ trợ s_j (vì d/dx <s_j, x> = s_j)
        return k_val, dk_dx
        # Trả về cặp (k_val, dk_dx)


class Matern32Kernel(BaseKernel):
    # Khai báo lớp hàm nhân Matérn bậc nu=3/2 (khả vi liên tục cấp 1) với thang đo nghịch đảo bình phương gamma = 1 / (2 * l^2)
    """Matern nu=3/2 kernel with inverse squared scale `gamma = 1 / (2 * l^2)`."""

    def __init__(self, gamma: float) -> None:
        # Khai báo hàm khởi tạo kernel Matérn 3/2 từ tham số dương gamma.
        # Khai báo tham số gamma: số thực dương; ví dụ có thể nhận: 0.5, 2.0
        # Ví dụ truyền vào: gamma = 0.5 -> trả về None (lưu self.gamma = 0.5)
        if gamma <= 0:
            # Kiểm tra gamma phải lớn hơn 0
            raise ValueError("Matern32 gamma must be > 0.")
            # Ném lỗi ValueError nếu gamma <= 0
        self.gamma = float(gamma)  # => self.gamma nhận: 0.5
        # Lưu tham số gamma dạng float

    def __call__(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm tính ma trận kernel Matérn 3/2: K(x, y) = (1 + u) * exp(-u) với u = sqrt(6 * gamma) * ||x - y||_2.
        # Khai báo tham số: X (ví dụ np.array([[0.0, 0.0], [1.0, 0.0]])), Y (ví dụ np.array([[0.0, 0.0]]))
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.0, 0.0]]), Y = np.array([[0.0, 0.0]]) (với gamma=0.5)
        # Kết quả trả về: np.array([[1.0], [0.4833]]) shape (2, 1)
        X_2d = np.atleast_2d(np.asarray(X, dtype=float))  # => X_2d nhận: np.array([[0.0, 0.0], [1.0, 0.0]]) shape (2, 2)
        # Chuẩn hóa X thành mảng 2D kiểu float
        Y_2d = np.atleast_2d(np.asarray(Y, dtype=float))  # => Y_2d nhận: np.array([[0.0, 0.0]]) shape (1, 2)
        # Chuẩn hóa Y thành mảng 2D kiểu float
        u = np.sqrt(6.0 * self.gamma) * cdist(X_2d, Y_2d, metric="euclidean")  # => u nhận: np.array([[0.0], [1.73205]]) shape (2, 1)
        # Tính khoảng cách đã quy chuẩn u = sqrt(3) * r / l = sqrt(6 * gamma) * ||x - y||_2
        return (1.0 + u) * np.exp(-u)
        # Áp dụng công thức Matérn 3/2 (1 + u) * exp(-u) và trả về ma trận kernel shape (m, n)

    def value_and_grad(
        # Khai báo hàm tính giá trị và gradient giải tích của Matérn 3/2: d/dx [(1+u)e^{-u}] = 6 * gamma * e^{-u} * (s_j - x) (không bị kỳ dị tại r = 0)
        self, support_vectors: np.ndarray, x: np.ndarray
        # Khai báo tham số: support_vectors (shape (m, s), ví dụ [[0, 0], [1, 0]]), x (shape (s,), ví dụ [1, 0])
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Ví dụ truyền vào: support_vectors = np.array([[0.0, 0.0], [1.0, 0.0]]), x = np.array([1.0, 0.0]) (với gamma=0.5)
        # Kết quả trả về: (k_val = np.array([0.4833, 1.0]), dk_dx = np.array([[-0.5308, 0.0], [0.0, 0.0]]))
        diff = support_vectors - x  # => diff nhận: np.array([[-1.0, 0.0], [0.0, 0.0]]) shape (2, 2)
        # Tính vector hiệu (s_j - x) cho từng vector hỗ trợ
        dist = np.linalg.norm(diff, axis=1)  # => dist nhận: np.array([1.0, 0.0]) shape (2,)
        # Tính khoảng cách Euclid r_j = ||s_j - x||_2 theo từng hàng
        u = np.sqrt(6.0 * self.gamma) * dist  # => u nhận: np.array([1.73205, 0.0]) shape (2,)
        # Nhân khoảng cách với hệ số sqrt(6 * gamma)
        exp_neg_u = np.exp(-u)  # => exp_neg_u nhận: np.array([0.17692, 1.0]) shape (2,)
        # Tính e^{-u} một lần để dùng chung cho cả k_val và dk_dx
        k_val = (1.0 + u) * exp_neg_u  # => k_val nhận: np.array([0.48335, 1.0]) shape (2,)
        # Tính vector giá trị kernel Matérn 3/2 tại các vector hỗ trợ
        dk_dx = (6.0 * self.gamma * exp_neg_u)[:, None] * diff  # => dk_dx nhận: np.array([[-0.53076, 0.0], [0.0, 0.0]]) shape (2, 2)
        # Tính gradient giải tích theo x (nhờ triệt tiêu r ở tử và mẫu nên hoàn toàn trơn và không chia cho 0 khi x = s_j)
        return k_val, dk_dx
        # Trả về cặp (k_val, dk_dx)


class Matern52Kernel(BaseKernel):
    # Khai báo lớp hàm nhân Matérn bậc nu=5/2 (khả vi liên tục cấp 2, mượt hơn Matérn 3/2) với gamma = 1 / (2 * l^2)
    """Matern nu=5/2 kernel with inverse squared scale `gamma = 1 / (2 * l^2)`."""

    def __init__(self, gamma: float) -> None:
        # Khai báo hàm khởi tạo kernel Matérn 5/2 từ tham số dương gamma.
        # Khai báo tham số gamma: số thực dương; ví dụ có thể nhận: 0.5, 2.0
        # Ví dụ truyền vào: gamma = 0.5 -> trả về None (lưu self.gamma = 0.5)
        if gamma <= 0:
            # Kiểm tra gamma phải lớn hơn 0
            raise ValueError("Matern52 gamma must be > 0.")
            # Ném lỗi ValueError nếu gamma <= 0
        self.gamma = float(gamma)  # => self.gamma nhận: 0.5
        # Lưu tham số gamma dạng float

    def __call__(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm tính ma trận kernel Matérn 5/2: K(x, y) = (1 + u + u^2/3) * exp(-u) với u = sqrt(10 * gamma) * ||x - y||_2.
        # Khai báo tham số: X (ví dụ np.array([[0.0, 0.0], [1.0, 0.0]])), Y (ví dụ np.array([[0.0, 0.0]]))
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.0, 0.0]]), Y = np.array([[0.0, 0.0]]) (với gamma=0.5)
        # Kết quả trả về: np.array([[1.0], [0.5240]]) shape (2, 1)
        X_2d = np.atleast_2d(np.asarray(X, dtype=float))  # => X_2d nhận: np.array([[0.0, 0.0], [1.0, 0.0]]) shape (2, 2)
        # Chuẩn hóa X thành mảng 2D kiểu float
        Y_2d = np.atleast_2d(np.asarray(Y, dtype=float))  # => Y_2d nhận: np.array([[0.0, 0.0]]) shape (1, 2)
        # Chuẩn hóa Y thành mảng 2D kiểu float
        u = np.sqrt(10.0 * self.gamma) * cdist(X_2d, Y_2d, metric="euclidean")  # => u nhận: np.array([[0.0], [2.23607]]) shape (2, 1)
        # Tính khoảng cách quy chuẩn u = sqrt(5) * r / l = sqrt(10 * gamma) * ||x - y||_2
        return (1.0 + u + (u * u) / 3.0) * np.exp(-u)
        # Áp dụng công thức Matérn 5/2 và trả về ma trận kernel shape (m, n)

    def value_and_grad(
        # Khai báo hàm tính giá trị và gradient giải tích của Matérn 5/2: d/dx K(s_j, x) = (10 * gamma / 3) * (1 + u) * e^{-u} * (s_j - x)
        self, support_vectors: np.ndarray, x: np.ndarray
        # Khai báo tham số: support_vectors (shape (m, s), ví dụ [[0, 0], [1, 0]]), x (shape (s,), ví dụ [1, 0])
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Ví dụ truyền vào: support_vectors = np.array([[0.0, 0.0], [1.0, 0.0]]), x = np.array([1.0, 0.0]) (với gamma=0.5)
        # Kết quả trả về: (k_val = np.array([0.5240, 1.0]), dk_dx = np.array([[-0.5764, 0.0], [0.0, 0.0]]))
        diff = support_vectors - x  # => diff nhận: np.array([[-1.0, 0.0], [0.0, 0.0]]) shape (2, 2)
        # Tính vector hiệu (s_j - x)
        dist = np.linalg.norm(diff, axis=1)  # => dist nhận: np.array([1.0, 0.0]) shape (2,)
        # Tính khoảng cách Euclid r_j = ||s_j - x||_2 cho từng hàng
        u = np.sqrt(10.0 * self.gamma) * dist  # => u nhận: np.array([2.23607, 0.0]) shape (2,)
        # Quy đổi khoảng cách sang biến không thứ nguyên u = sqrt(10 * gamma) * r_j
        exp_neg_u = np.exp(-u)  # => exp_neg_u nhận: np.array([0.10688, 1.0]) shape (2,)
        # Tính e^{-u} dùng chung cho cả giá trị và đạo hàm
        k_val = (1.0 + u + (u * u) / 3.0) * exp_neg_u  # => k_val nhận: np.array([0.52401, 1.0]) shape (2,)
        # Tính vector giá trị kernel Matérn 5/2
        dk_dx = ((10.0 * self.gamma / 3.0) * (1.0 + u) * exp_neg_u)[:, None] * diff  # => dk_dx nhận: np.array([[-0.57644, 0.0], [0.0, 0.0]]) shape (2, 2)
        # Tính ma trận đạo hàm giải tích theo x (trơn và không có phép chia cho 0 tại r = 0)
        return k_val, dk_dx
        # Trả về cặp (k_val, dk_dx)


class LaplacianKernel(BaseKernel):
    # Khai báo lớp hàm nhân Laplacian theo chuẩn L1 (Manhattan): K(x, y) = exp(-sqrt(2 * gamma) * ||x - y||_1)
    """Laplacian L1-RBF kernel: K(x, y) = exp(-sqrt(2 * gamma) * ||x - y||_1)."""

    def __init__(self, gamma: float) -> None:
        # Khai báo hàm khởi tạo kernel Laplacian từ tham số dương gamma.
        # Khai báo tham số gamma: số thực dương; ví dụ có thể nhận: 0.5, 2.0
        # Ví dụ truyền vào: gamma = 0.5 -> trả về None (lưu self.gamma = 0.5)
        if gamma <= 0:
            # Kiểm tra gamma phải lớn hơn 0
            raise ValueError("Laplacian gamma must be > 0.")
            # Ném lỗi ValueError nếu gamma <= 0
        self.gamma = float(gamma)  # => self.gamma nhận: 0.5
        # Lưu tham số gamma dạng float

    def __call__(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm tính ma trận kernel Laplacian dùng khoảng cách L1 (cityblock).
        # Khai báo tham số: X (ví dụ np.array([[0.0, 0.0], [1.0, 0.0]])), Y (ví dụ np.array([[0.0, 0.0]]))
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.0, 0.0]]), Y = np.array([[0.0, 0.0]]) (với gamma=0.5)
        # Kết quả trả về: np.array([[1.0], [0.36787944]]) shape (2, 1)
        X_2d = np.atleast_2d(np.asarray(X, dtype=float))  # => X_2d nhận: np.array([[0.0, 0.0], [1.0, 0.0]]) shape (2, 2)
        # Chuẩn hóa X thành ma trận 2D kiểu float
        Y_2d = np.atleast_2d(np.asarray(Y, dtype=float))  # => Y_2d nhận: np.array([[0.0, 0.0]]) shape (1, 2)
        # Chuẩn hóa Y thành ma trận 2D kiểu float
        l1 = cdist(X_2d, Y_2d, metric="cityblock")  # => l1 nhận: np.array([[0.0], [1.0]]) shape (2, 1)
        # Tính ma trận khoảng cách chuẩn L1 (tổng trị tuyệt đối các hiệu tọa độ) giữa mọi cặp điểm
        return np.exp(-np.sqrt(2.0 * self.gamma) * l1)
        # Áp dụng hàm mũ giảm theo chuẩn L1 và trả về ma trận kernel shape (m, n)

    def value_and_grad(
        # Khai báo hàm tính giá trị và dưới-đạo hàm (subgradient) theo x của kernel Laplacian: d/dx K(s_j, x) = rate * K(s_j, x) * sign(s_j - x)
        self, support_vectors: np.ndarray, x: np.ndarray
        # Khai báo tham số: support_vectors (shape (m, s), ví dụ [[0, 0], [1, 0]]), x (shape (s,), ví dụ [1, 0])
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Ví dụ truyền vào: support_vectors = np.array([[0.0, 0.0], [1.0, 0.0]]), x = np.array([1.0, 0.0]) (với gamma=0.5)
        # Kết quả trả về: (k_val = np.array([0.3679, 1.0]), dk_dx = np.array([[-0.3679, 0.0], [0.0, 0.0]]))
        diff = support_vectors - x  # => diff nhận: np.array([[-1.0, 0.0], [0.0, 0.0]]) shape (2, 2)
        # Tính hiệu tọa độ (s_j - x) cho từng vector hỗ trợ
        rate = np.sqrt(2.0 * self.gamma)  # => rate nhận: 1.0 (vì sqrt(2 * 0.5) = 1.0)
        # Tính hệ số suy giảm rate = sqrt(2 * gamma)
        l1 = np.sum(np.abs(diff), axis=1)  # => l1 nhận: np.array([1.0, 0.0]) shape (2,)
        # Tính chuẩn L1 ||s_j - x||_1 cho từng hàng
        k_val = np.exp(-rate * l1)  # => k_val nhận: np.array([0.36787944, 1.0]) shape (2,)
        # Tính vector giá trị kernel Laplacian
        dk_dx = (rate * k_val)[:, None] * np.sign(diff)  # => dk_dx nhận: np.array([[-0.36787944, 0.0], [0.0, 0.0]]) shape (2, 2)
        # Tính dưới-đạo hàm theo x bằng dấu np.sign(s_j - x) (nhận 0 tại các thành phần có s_{j,d} == x_d)
        return k_val, dk_dx
        # Trả về cặp (k_val, dk_dx)


class CustomKernel(BaseKernel):
    # Khai báo lớp hàm nhân tùy biến do người dùng tự cung cấp hàm kernel_fn, có thể kèm hàm đạo hàm giải tích grad_fn hoặc tự xấp xỉ bằng sai phân hữu hạn
    """User-defined callable kernel with optional analytical or finite-difference gradient."""

    def __init__(
        # Khai báo hàm khởi tạo CustomKernel
        self,
        # Tham số self tham chiếu tới đối tượng CustomKernel hiện tại
        kernel_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
        # Khai báo hàm tính ma trận kernel K(X, Y, gamma); ví dụ có thể nhận: lambda X, Y, g: np.exp(-g * cdist(X, Y, "sqeuclidean"))
        gamma: float,
        # Khai báo tham số gamma truyền cho kernel_fn và grad_fn; ví dụ có thể nhận: 0.5, 1.0
        grad_fn: Optional[
            # Khai báo hàm tính đồng thời (k_val, dk_dx) giải tích tùy chọn (nếu None sẽ dùng sai phân trung tâm)
            Callable[[np.ndarray, np.ndarray, float], Tuple[np.ndarray, np.ndarray]]
            # Chữ ký hàm grad_fn(support_vectors, x, gamma) -> (k_val, dk_dx); ví dụ có thể nhận: None hoặc <callable>
        ] = None,
        # Giá trị mặc định của grad_fn là None
        fd_eps: float = 1e-7,
        # Khai báo bước nhiễu nhỏ epsilon cho phép xấp xỉ đạo hàm sai phân trung tâm (mặc định 1e-7); ví dụ có thể nhận: 1e-6, 1e-7
    ) -> None:
        # Ví dụ truyền vào: kernel_fn=my_k, gamma=0.5, grad_fn=None, fd_eps=1e-7 -> trả về None
        self._kernel_fn = kernel_fn  # => self._kernel_fn nhận: <function my_k>
        # Lưu hàm tính ma trận kernel của người dùng
        self.gamma = float(gamma)  # => self.gamma nhận: 0.5
        # Lưu tham số gamma dạng float
        self._grad_fn = grad_fn  # => self._grad_fn nhận: None (hoặc hàm tính gradient giải tích người dùng truyền vào)
        # Lưu hàm đạo hàm giải tích tùy chọn
        self._fd_eps = fd_eps  # => self._fd_eps nhận: 1e-7
        # Lưu bước sai phân hữu hạn dùng khi _grad_fn là None

    def __call__(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm gọi kernel_fn tùy chỉnh trên cặp tập điểm X, Y.
        # Khai báo tham số: X (shape (m, s)), Y (shape (n, s)); ví dụ X=[[0, 0], [1, 0]], Y=[[0, 0]]
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.0, 0.0]]), Y = np.array([[0.0, 0.0]])
        # Kết quả trả về: np.ndarray shape (2, 1) kiểu float do self._kernel_fn tính ra
        X_2d = np.atleast_2d(np.asarray(X, dtype=float))  # => X_2d nhận: np.array([[0.0, 0.0], [1.0, 0.0]]) shape (2, 2)
        # Chuẩn hóa X thành ma trận 2D kiểu float
        Y_2d = np.atleast_2d(np.asarray(Y, dtype=float))  # => Y_2d nhận: np.array([[0.0, 0.0]]) shape (1, 2)
        # Chuẩn hóa Y thành ma trận 2D kiểu float
        return np.asarray(self._kernel_fn(X_2d, Y_2d, self.gamma), dtype=float)
        # Gọi hàm _kernel_fn(X_2d, Y_2d, gamma), ép kết quả về mảng float và trả về

    def value_and_grad(
        # Khai báo hàm tính giá trị và gradient theo x (dùng _grad_fn nếu có, ngược lại xấp xỉ bằng sai phân trung tâm theo từng chiều d)
        self, support_vectors: np.ndarray, x: np.ndarray
        # Khai báo tham số: support_vectors (shape (m, s), ví dụ [[0, 0], [1, 0]]), x (shape (s,), ví dụ [1, 0])
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Ví dụ truyền vào: support_vectors = np.array([[0.0, 0.0], [1.0, 0.0]]), x = np.array([1.0, 0.0]) (nếu kernel_fn là GRBF gamma=0.5)
        # Kết quả trả về: (k_val = np.array([0.6065, 1.0]), dk_dx ≈ np.array([[-0.6065, 0.0], [0.0, 0.0]]))
        if self._grad_fn is not None:
            # Nếu người dùng đã cung cấp sẵn hàm tính đạo hàm giải tích _grad_fn
            return self._grad_fn(support_vectors, x, self.gamma)
            # Gọi trực tiếp _grad_fn để tính chính xác và nhanh rồi trả về (k_val, dk_dx)

        x_row = x.reshape(1, -1)  # => x_row nhận: np.array([[1.0, 0.0]]) shape (1, 2)
        # Đưa vector 1D x về dạng ma trận 1 hàng (1, s) để truyền vào self(support_vectors, x_row)
        k_val = self(support_vectors, x_row).ravel()  # => k_val nhận: np.array([0.6065, 1.0]) shape (2,)
        # Tính giá trị kernel tại điểm x gốc và trải phẳng thành vector 1D shape (m,)
        dim = x.shape[0]  # => dim nhận: 2 (số chiều s của vector x)
        # Lấy số chiều không gian s
        dk_dx = np.empty((support_vectors.shape[0], dim), dtype=float)  # => dk_dx nhận: mảng float chưa khởi tạo shape (2, 2)
        # Cấp phát ma trận kết quả đạo hàm riêng có shape (m, s)
        for d in range(dim):  # => d nhận lần lượt: 0, 1 (chỉ số từng trục tọa độ)
            # Duyệt từng chiều d để tính đạo hàm riêng dK/dx_d bằng công thức sai phân trung tâm
            x_plus = x_row.copy()  # => x_plus nhận: bản sao np.array([[1.0, 0.0]])
            # Tạo bản sao x_row để dịch tiến theo chiều d
            x_minus = x_row.copy()  # => x_minus nhận: bản sao np.array([[1.0, 0.0]])
            # Tạo bản sao x_row để dịch lùi theo chiều d
            x_plus[0, d] += self._fd_eps  # => x_plus nhận: np.array([[1.0000001, 0.0]]) (khi d=0)
            # Cộng bước nhỏ +fd_eps vào tọa độ thứ d của x_plus
            x_minus[0, d] -= self._fd_eps  # => x_minus nhận: np.array([[0.9999999, 0.0]]) (khi d=0)
            # Trừ bước nhỏ -fd_eps khỏi tọa độ thứ d của x_minus
            k_plus = self(support_vectors, x_plus).ravel()  # => k_plus nhận: vector giá trị kernel tại x + eps*e_d, shape (2,)
            # Tính giá trị kernel tại điểm dịch tiến x_plus
            k_minus = self(support_vectors, x_minus).ravel()  # => k_minus nhận: vector giá trị kernel tại x - eps*e_d, shape (2,)
            # Tính giá trị kernel tại điểm dịch lùi x_minus
            dk_dx[:, d] = (k_plus - k_minus) / (2.0 * self._fd_eps)  # => dk_dx[:, 0] nhận: np.array([-0.6065, 0.0]) (xấp xỉ dK/dx_0)
            # Áp dụng công thức sai phân trung tâm bậc 2: (K(x + eps*e_d) - K(x - eps*e_d)) / (2 * eps) và gán vào cột d
        return k_val, dk_dx
        # Trả về cặp (giá trị kernel k_val, ma trận đạo hàm xấp xỉ dk_dx)


def build_kernel(config: KernelConfig, gamma: float) -> BaseKernel:
    # Khai báo hàm factory tạo đối tượng BaseKernel tương ứng từ cấu hình KernelConfig và giá trị ứng viên gamma.
    # Khai báo tham số: config (ví dụ KernelConfig(kernel_type="grbf")), gamma (ví dụ 0.5)
    # Ví dụ truyền vào: config = KernelConfig(kernel_type="grbf"), gamma = 0.5
    # Kết quả trả về: GRBFKernel(gamma=0.5) (hoặc PolynomialKernel / Matern32Kernel / Matern52Kernel / LaplacianKernel / CustomKernel tùy kernel_type)
    """Factory creating a `BaseKernel` instance for a candidate `gamma`."""
    kt = config.kernel_type  # => kt nhận: "grbf" (hoặc "poly", "matern32", "matern52", "laplacian", "custom")
    # Đọc tên loại kernel từ đối tượng cấu hình config
    if kt == "grbf":
        # Nếu cấu hình chọn kernel Gaussian RBF
        return GRBFKernel(gamma=gamma)
        # Khởi tạo và trả về GRBFKernel với tham số gamma
    if kt == "poly":
        # Nếu cấu hình chọn kernel đa thức
        return PolynomialKernel(gamma=gamma, degree=config.degree, coef0=config.coef0)
        # Khởi tạo và trả về PolynomialKernel kèm bậc degree và hằng số coef0 từ config
    if kt == "matern32":
        # Nếu cấu hình chọn kernel Matérn 3/2
        return Matern32Kernel(gamma=gamma)
        # Khởi tạo và trả về Matern32Kernel
    if kt == "matern52":
        # Nếu cấu hình chọn kernel Matérn 5/2
        return Matern52Kernel(gamma=gamma)
        # Khởi tạo và trả về Matern52Kernel
    if kt == "laplacian":
        # Nếu cấu hình chọn kernel Laplacian L1
        return LaplacianKernel(gamma=gamma)
        # Khởi tạo và trả về LaplacianKernel
    if kt == "custom":
        # Nếu cấu hình chọn kernel tùy biến do người dùng cung cấp
        if config.custom_kernel is None:
            # Kiểm tra người dùng đã truyền config.custom_kernel chưa
            raise ValueError("KernelConfig.custom_kernel must be provided when kernel_type='custom'.")
            # Ném lỗi ValueError nếu chọn "custom" mà bỏ trống custom_kernel
        if isinstance(config.custom_kernel, BaseKernel):
            # Nếu người dùng đã truyền sẵn một đối tượng kế thừa BaseKernel hoàn chỉnh
            return config.custom_kernel
            # Trả về trực tiếp đối tượng BaseKernel đó
        return CustomKernel(kernel_fn=config.custom_kernel, gamma=gamma)
        # Nếu người dùng truyền một hàm callable, bọc vào lớp CustomKernel kèm gamma rồi trả về
    raise ValueError(f"Unknown kernel_type: {kt!r}.")
    # Ném lỗi ValueError nếu tên kernel_type không thuộc danh sách được hỗ trợ
