"""State space (domain Omega subset R^s) representations and sampling schemes.

Responsibility:
    Defines compact state spaces Omega subset R^s on which the forward function
    F: Omega -> R^t is evaluated, providing:
    - Uniform, Latin Hypercube (LHS), and Sobol quasi-random sampling
    - Coordinate normalization between physical space Omega and [-1, 1]^s
    - Box bounds and nonlinear inequality constraints for SQP optimization
    - Cartesian grid construction for accuracy benchmarking
"""

from __future__ import annotations
# Bật chế độ trì hoãn đánh giá type annotations để có thể tham chiếu kiểu dữ liệu linh hoạt trong file

from abc import ABC, abstractmethod
# Nhập lớp cơ sở trừu tượng ABC và decorator @abstractmethod để định nghĩa giao diện chuẩn cho không gian trạng thái
from typing import Callable, List, Optional, Sequence, Tuple, Union
# Nhập các kiểu gợi ý (type hints) cho hàm, danh sách, giá trị tùy chọn, chuỗi, tuple và hợp kiểu

import numpy as np
# Nhập thư viện NumPy để tính toán mảng tọa độ nhiều chiều
from scipy.stats import qmc
# Nhập module Quasi-Monte Carlo (qmc) của SciPy để lấy mẫu Latin Hypercube (LHS) và chuỗi Sobol

from .config import SamplingStrategy
# Nhập kiểu SamplingStrategy ("uniform" | "lhs" | "sobol") từ module config cùng gói


class StateSpace(ABC):
    # Khai báo lớp trừu tượng StateSpace đại diện cho không gian trạng thái compact Omega con của R^s
    """Abstract base class for a compact state space Omega subset R^s."""

    @property
    # Biến dim thành thuộc tính chỉ đọc (truy cập dạng domain.dim)
    @abstractmethod
    # Đánh dấu phương thức trừu tượng bắt buộc các lớp con (như BoxDomain) phải cài đặt
    def dim(self) -> int:
        # Khai báo thuộc tính trừu tượng trả về số chiều s của không gian trạng thái.
        # Ví dụ truyền vào: self (với BoxDomain([[-2.0, 2.0], [0.0, 4.0]]))
        # Kết quả trả về: 2 (kiểu int)
        """Dimension `s` of the state space."""

    @property
    # Biến bounds thành thuộc tính chỉ đọc (truy cập dạng domain.bounds)
    @abstractmethod
    # Đánh dấu phương thức trừu tượng bắt buộc lớp con cài đặt
    def bounds(self) -> np.ndarray:
        # Khai báo thuộc tính trừu tượng trả về hình hộp bao ngoài dạng mảng shape (s, 2) gồm [low, high].
        # Ví dụ truyền vào: self (với BoxDomain([[-2.0, 2.0], [0.0, 4.0]]))
        # Kết quả trả về: np.array([[-2.0, 2.0], [0.0, 4.0]])
        """Enclosing bounding box of shape `(s, 2)` with columns `[low, high]`."""

    @abstractmethod
    # Đánh dấu phương thức trừu tượng bắt buộc lớp con cài đặt kiểm tra điểm thuộc miền Omega
    def contains(self, X: np.ndarray) -> np.ndarray:
        # Khai báo hàm trừu tượng kiểm tra điểm X có nằm trong Omega hay không.
        # Khai báo tham số X: điểm đơn shape (s,) hoặc lô điểm shape (n, s); ví dụ có thể nhận: np.array([[0.0, 2.0], [3.0, 2.0]])
        # Ví dụ truyền vào: X = np.array([[0.0, 2.0], [3.0, 2.0]])
        # Kết quả trả về: np.array([True, False]) (hoặc bool đơn True nếu X là mảng 1D)
        """Check whether points `X` of shape `(n, s)` or `(s,)` belong to `Omega`."""

    @abstractmethod
    # Đánh dấu phương thức trừu tượng bắt buộc lớp con cài đặt chiến lược lấy mẫu trên Omega
    def sample(
        # Khai báo hàm trừu tượng rút n điểm mẫu từ miền Omega
        self,
        # Tham số self tham chiếu tới đối tượng không gian trạng thái hiện tại
        n: int,
        # Khai báo số lượng điểm mẫu cần sinh; ví dụ có thể nhận: 1, 100, 256
        strategy: SamplingStrategy = "uniform",
        # Khai báo chiến lược lấy mẫu (mặc định "uniform"); ví dụ có thể nhận: "uniform", "lhs", "sobol"
        rng: Optional[np.random.Generator] = None,
        # Khai báo bộ sinh số ngẫu nhiên NumPy tùy chọn (mặc định None); ví dụ có thể nhận: np.random.default_rng(42) hoặc None
    ) -> np.ndarray:
        # Ví dụ truyền vào: n=3, strategy="uniform", rng=np.random.default_rng(42)
        # Kết quả trả về: np.ndarray shape (3, 2), ví dụ np.array([[1.09, 1.75], [1.43, 2.79], [-1.62, 3.90]])
        """Draw `n` points from `Omega` returning an array of shape `(n, s)`."""

    @property
    # Biến center thành thuộc tính chỉ đọc tính tâm hình hộp bao của miền Omega
    def center(self) -> np.ndarray:
        # Khai báo thuộc tính tính tọa độ tâm c = (low + high) / 2 của hình hộp bao.
        # Ví dụ truyền vào: self (với bounds = np.array([[-2.0, 2.0], [0.0, 4.0]]))
        # Kết quả trả về: np.array([0.0, 2.0]) có shape (2,)
        """Center of the enclosing bounding box, shape `(s,)`."""
        return 0.5 * (self.bounds[:, 0] + self.bounds[:, 1])
        # Tính trung bình cộng cột cận dưới (cột 0) và cột cận trên (cột 1) theo từng chiều rồi trả về

    @property
    # Biến half_width thành thuộc tính chỉ đọc tính nửa bề rộng của hình hộp bao theo từng chiều
    def half_width(self) -> np.ndarray:
        # Khai báo thuộc tính tính nửa độ rộng h = (high - low) / 2 theo từng trục.
        # Ví dụ truyền vào: self (với bounds = np.array([[-2.0, 2.0], [0.0, 4.0]]))
        # Kết quả trả về: np.array([2.0, 2.0]) có shape (2,)
        """Half-widths of the enclosing bounding box along each dimension, shape `(s,)`."""
        return 0.5 * (self.bounds[:, 1] - self.bounds[:, 0])
        # Lấy hiệu cận trên trừ cận dưới rồi chia đôi để trả về nửa bề rộng mỗi chiều

    def to_normalized(self, X: np.ndarray) -> np.ndarray:
        # Khai báo hàm biến đổi tuyến tính tọa độ vật lý trong Omega về hình lập phương chuẩn hóa [-1, 1]^s.
        # Khai báo tham số X: tọa độ vật lý; ví dụ có thể nhận: np.array([[2.0, 4.0], [-2.0, 0.0]]) hoặc np.array([1.0, 2.0])
        # Ví dụ truyền vào: X = np.array([[2.0, 4.0], [0.0, 2.0]]) (với center=[0.0, 2.0], half_width=[2.0, 2.0])
        # Kết quả trả về: np.array([[1.0, 1.0], [0.0, 0.0]])
        """Affine map from physical coordinates `Omega` into `[-1, 1]^s`."""
        X_arr = np.asarray(X, dtype=float)  # => X_arr nhận: np.array([[2.0, 4.0], [0.0, 2.0]], dtype=float64)
        # Chuyển đầu vào X về mảng NumPy kiểu số thực float
        return (X_arr - self.center) / self.half_width
        # Áp dụng công thức chuẩn hóa z = (x - center) / half_width để đưa về [-1, 1]^s và trả về

    def from_normalized(self, Z: np.ndarray) -> np.ndarray:
        # Khai báo hàm ánh xạ ngược từ tọa độ chuẩn hóa [-1, 1]^s về lại tọa độ vật lý Omega.
        # Khai báo tham số Z: tọa độ chuẩn hóa trong [-1, 1]^s; ví dụ có thể nhận: np.array([[1.0, 1.0], [0.0, 0.0]])
        # Ví dụ truyền vào: Z = np.array([[1.0, -1.0], [0.0, 0.0]]) (với center=[0.0, 2.0], half_width=[2.0, 2.0])
        # Kết quả trả về: np.array([[2.0, 0.0], [0.0, 2.0]])
        """Inverse affine map from normalized coordinates `[-1, 1]^s` to `Omega`."""
        Z_arr = np.asarray(Z, dtype=float)  # => Z_arr nhận: np.array([[1.0, -1.0], [0.0, 0.0]], dtype=float64)
        # Chuyển đầu vào Z về mảng NumPy kiểu float
        return self.center + Z_arr * self.half_width
        # Áp dụng công thức ngược x = center + z * half_width để khôi phục tọa độ vật lý và trả về

    def scipy_bounds(self, normalized: bool = False) -> List[Tuple[float, float]]:
        # Khai báo hàm xuất danh sách cận biến dạng [(low_1, high_1), ...] theo định dạng scipy.optimize.minimize.
        # Khai báo tham số normalized: True để lấy cận trong không gian chuẩn hóa [-1, 1], False để lấy cận vật lý; ví dụ có thể nhận: False hoặc True
        # Ví dụ truyền vào: normalized=False (với bounds=[[-2, 2], [0, 4]]) -> trả về [(-2.0, 2.0), (0.0, 4.0)]; normalized=True -> trả về [(-1.0, 1.0), (-1.0, 1.0)]
        """Return variable bounds formatted for `scipy.optimize.minimize`."""
        if normalized:
            # Kiểm tra xem có đang làm việc trong không gian tọa độ chuẩn hóa [-1, 1]^s không
            return [(-1.0, 1.0)] * self.dim
            # Nếu có, trả về danh sách gồm self.dim cặp (-1.0, 1.0)
        return [(float(low), float(high)) for low, high in self.bounds]
        # Nếu dùng tọa độ vật lý, chuyển từng hàng [low, high] của self.bounds thành tuple (float, float) và trả về

    def scipy_constraints(self, normalized: bool = False) -> List[dict]:
        # Khai báo hàm trả về danh sách ràng buộc phi tuyến bổ sung cho scipy.optimize.minimize (mặc định rỗng đối với miền hình hộp).
        # Khai báo tham số normalized: cờ tọa độ chuẩn hóa; ví dụ có thể nhận: False hoặc True
        # Ví dụ truyền vào: normalized=True
        # Kết quả trả về: [] (lớp con ConstrainedDomain sẽ ghi đè để trả về các dict ràng buộc 'ineq')
        """Return additional domain constraints for `scipy.optimize.minimize`."""
        return []
        # Trả về danh sách rỗng vì miền cơ bản chỉ có ràng buộc hình hộp (đã xử lý bởi scipy_bounds)

    def meshgrid(
        # Khai báo hàm xây dựng lưới Descartes đều trên miền Omega để đánh giá độ chính xác hoặc vẽ biểu đồ
        self, resolution: Union[int, Sequence[int]]
        # Khai báo tham số resolution: số điểm lưới mỗi trục (int dùng chung mọi trục hoặc chuỗi độ dài s); ví dụ có thể nhận: 3 hoặc [3, 5]
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        # Ví dụ truyền vào: resolution=3 (với BoxDomain([[-2.0, 2.0], [0.0, 4.0]]))
        # Kết quả trả về: (grid_points shape (9, 2) gồm các cặp [-2..2] x [0..4], axes=[array([-2., 0., 2.]), array([0., 2., 4.])])
        """Construct an evenly spaced Cartesian grid over the bounding box of `Omega`.

        Args:
            resolution: Number of points per axis (int or sequence of length `s`).

        Returns:
            grid_points: Array of shape `(prod(res), s)` filtered to points inside `Omega`.
            axes: List of 1D coordinate arrays along each dimension.
        """
        if isinstance(resolution, int):
            # Kiểm tra xem resolution người dùng truyền vào có phải là một số nguyên đơn không
            res_per_dim = [resolution] * self.dim  # => res_per_dim nhận: [3, 3] (nếu resolution=3 và self.dim=2)
            # Nhân bản giá trị resolution cho tất cả s chiều
        else:
            # Nhánh khi resolution là một danh sách/tuple quy định độ phân giải riêng cho từng chiều
            res_per_dim = list(resolution)  # => res_per_dim nhận: [3, 5] (nếu resolution=(3, 5))
            # Chuyển chuỗi resolution thành list số nguyên
            if len(res_per_dim) != self.dim:
                # Kiểm tra độ dài danh sách độ phân giải có khớp với số chiều s của miền không
                raise ValueError(
                    # Ném ngoại lệ ValueError nếu số lượng phần tử không bằng self.dim
                    f"Expected resolution of length {self.dim}, got {len(res_per_dim)}."
                    # Thông báo độ dài kỳ vọng và độ dài thực tế nhận được
                )
                # Kết thúc lệnh ném ValueError

        axes = [
            # Tạo danh sách các mảng tọa độ 1 chiều dọc theo từng trục i từ 0 đến s - 1
            np.linspace(float(self.bounds[i, 0]), float(self.bounds[i, 1]), res_per_dim[i])
            # Chia đều khoảng [low_i, high_i] thành res_per_dim[i] điểm bằng np.linspace
            for i in range(self.dim)
            # Lặp qua chỉ số chiều i (ví dụ: i = 0, 1)
        ]  # => axes nhận: [np.array([-2.0, 0.0, 2.0]), np.array([0.0, 2.0, 4.0])]
        # Hoàn tất tạo danh sách trục tọa độ 1D axes
        meshes = np.meshgrid(*axes, indexing="ij")  # => meshes nhận: [array([[-2,-2,-2],[0,0,0],[2,2,2]]), array([[0,2,4],[0,2,4],[0,2,4]])]
        # Tạo các ma trận tọa độ lưới nhiều chiều theo chuẩn chỉ số ma trận ("ij")
        grid_points = np.column_stack([m.ravel() for m in meshes])  # => grid_points nhận: np.array([[-2.,0.],[-2.,2.],[-2.,4.],[0.,0.],...,[2.,4.]]) shape (9, 2)
        # Trải phẳng từng ma trận lưới rồi ghép thành các cột để được danh sách điểm shape (prod(res), s)
        mask = self.contains(grid_points)  # => mask nhận: np.array([True, True, ..., True]) shape (9,) (có thể có False nếu là ConstrainedDomain)
        # Kiểm tra điểm lưới nào thực sự nằm bên trong miền Omega
        return grid_points[mask], axes
        # Lọc giữ lại các điểm nằm trong Omega và trả về cặp (grid_points đã lọc, axes)


class BoxDomain(StateSpace):
    # Khai báo lớp BoxDomain biểu diễn không gian trạng thái hình hộp đóng Omega = [a_1, b_1] x ... x [a_s, b_s]
    """Compact hyper-rectangular state space Omega = prod_{i=1}^s [a_i, b_i]."""

    def __init__(self, bounds: Sequence[Sequence[float]]) -> None:
        # Khai báo hàm khởi tạo hình hộp từ danh sách cặp biên [a_i, b_i] cho từng chiều.
        # Khai báo tham số bounds: chuỗi các cặp [low, high]; ví dụ có thể nhận: [[-2.0, 2.0], [0.0, 4.0]]
        # Ví dụ truyền vào: bounds=[[-2.0, 2.0], [0.0, 4.0]] -> trả về None (lưu self._bounds shape (2, 2))
        arr = np.asarray(bounds, dtype=float)  # => arr nhận: np.array([[-2.0, 2.0], [0.0, 4.0]], dtype=float64)
        # Chuyển tham số bounds thành mảng NumPy 2D kiểu float
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
            # Kiểm tra mảng biên phải có đúng 2 chiều, đúng 2 cột [low, high] và ít nhất 1 trục (s >= 1)
            raise ValueError("bounds must have shape (s, 2) with s >= 1.")
            # Ném lỗi ValueError nếu kích thước mảng bounds không hợp lệ
        if np.any(arr[:, 1] <= arr[:, 0]):
            # Kiểm tra mọi chiều đều phải có cận trên b_i lớn hơn nghiêm ngặt cận dưới a_i
            raise ValueError("Each interval [a_i, b_i] must satisfy b_i > a_i.")
            # Ném lỗi ValueError nếu có chiều nào bị rỗng hoặc đảo ngược (b_i <= a_i)
        self._bounds = arr  # => self._bounds nhận: np.array([[-2.0, 2.0], [0.0, 4.0]])
        # Lưu mảng biên hợp lệ vào thuộc tính nội bộ self._bounds

    @classmethod
    # Đánh dấu phương thức lớp (gọi trực tiếp qua BoxDomain.symmetric(...))
    def symmetric(cls, dim: int, limit: float) -> "BoxDomain":
        # Khai báo hàm tạo nhanh hình lập phương đối xứng quanh gốc [-limit, limit]^dim.
        # Khai báo tham số: dim (số chiều, ví dụ 3), limit (nửa cạnh dương, ví dụ 2.0)
        # Ví dụ truyền vào: dim=2, limit=2.0
        # Kết quả trả về: BoxDomain([[-2.0, 2.0], [-2.0, 2.0]])
        """Create `[-limit, limit]^dim`."""
        if dim < 1 or limit <= 0:
            # Kiểm tra số chiều phải >= 1 và giới hạn đối xứng limit phải > 0
            raise ValueError("dim must be >= 1 and limit must be > 0.")
            # Ném lỗi ValueError nếu tham số không hợp lệ
        return cls([(-float(limit), float(limit))] * dim)
        # Gọi hàm khởi tạo của lớp với dim cặp (-limit, limit) và trả về đối tượng BoxDomain mới

    @classmethod
    # Đánh dấu phương thức lớp (gọi trực tiếp qua BoxDomain.hypercube(...))
    def hypercube(cls, dim: int, low: float, high: float) -> "BoxDomain":
        # Khai báo hàm tạo nhanh hình lập phương tổng quát [low, high]^dim.
        # Khai báo tham số: dim (ví dụ 3), low (cận dưới, ví dụ 0.0), high (cận trên, ví dụ 1.0)
        # Ví dụ truyền vào: dim=3, low=0.0, high=1.0
        # Kết quả trả về: BoxDomain([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        """Create `[low, high]^dim`."""
        return cls([(float(low), float(high))] * dim)
        # Gọi hàm khởi tạo của lớp với dim cặp (low, high) và trả về đối tượng BoxDomain mới

    @property
    # Biến dim thành thuộc tính chỉ đọc cài đặt thuộc tính trừu tượng của StateSpace
    def dim(self) -> int:
        # Khai báo thuộc tính trả về số chiều s của BoxDomain.
        # Ví dụ truyền vào: self (với self._bounds shape (2, 2))
        # Kết quả trả về: 2
        return int(self._bounds.shape[0])
        # Trả về số hàng của self._bounds dưới dạng số nguyên int

    @property
    # Biến bounds thành thuộc tính chỉ đọc trả về mảng biên của BoxDomain
    def bounds(self) -> np.ndarray:
        # Khai báo thuộc tính trả về mảng biên shape (s, 2).
        # Ví dụ truyền vào: self (với BoxDomain([[-2.0, 2.0], [0.0, 4.0]]))
        # Kết quả trả về: np.array([[-2.0, 2.0], [0.0, 4.0]])
        return self._bounds
        # Trả về thuộc tính nội bộ self._bounds

    def contains(self, X: np.ndarray) -> np.ndarray:
        # Khai báo hàm kiểm tra một điểm (s,) hoặc nhiều điểm (n, s) có nằm trong hình hộp hay không (có dung sai số học 1e-12).
        # Khai báo tham số X: mảng điểm cần kiểm tra; ví dụ có thể nhận: np.array([0.0, 2.0]) hoặc np.array([[0.0, 2.0], [2.5, 1.0]])
        # Ví dụ truyền vào: X = np.array([[0.0, 2.0], [2.5, 1.0]]) (trên BoxDomain([[-2, 2], [0, 4]]))
        # Kết quả trả về: np.array([True, False]) (hoặc np.bool_(True) nếu truyền điểm 1D np.array([0.0, 2.0]))
        X_arr = np.asarray(X, dtype=float)  # => X_arr nhận: np.array([[0.0, 2.0], [2.5, 1.0]], dtype=float64)
        # Chuyển đầu vào X về mảng NumPy kiểu float
        single = X_arr.ndim == 1  # => single nhận: False (nếu X 2D shape (2, 2)) hoặc True (nếu X 1D shape (2,))
        # Đánh dấu xem đầu vào ban đầu là một điểm đơn 1D hay lô nhiều điểm 2D
        pts = np.atleast_2d(X_arr)  # => pts nhận: np.array([[0.0, 2.0], [2.5, 1.0]]) shape (n, 2)
        # Đảm bảo mảng điểm luôn ở dạng 2 chiều (n, s) để xử lý thống nhất
        if pts.shape[1] != self.dim:
            # Kiểm tra số chiều của các điểm đầu vào có trùng với self.dim không
            raise ValueError(f"Expected points of dimension {self.dim}, got {pts.shape[1]}.")
            # Ném lỗi ValueError nếu lệch số chiều
        inside = np.all(
            # Kiểm tra điểm nằm trong mọi trục [low_i - 1e-12, high_i + 1e-12] đồng thời (axis=1)
            (pts >= self._bounds[:, 0] - 1e-12) & (pts <= self._bounds[:, 1] + 1e-12),
            # So sánh từng tọa độ với cận dưới (nới 1e-12) và cận trên (nới 1e-12) tránh lỗi làm tròn dấu phẩy động
            axis=1,
            # Thực hiện phép AND (np.all) dọc theo các cột (tức tất cả các chiều đều phải thỏa)
        )  # => inside nhận: np.array([True, False]) shape (2,)
        # Gán mảng boolean kết quả kiểm tra cho biến inside
        return inside[0] if single else inside
        # Nếu đầu vào là điểm đơn 1D thì trả về giá trị boolean đơn inside[0], ngược lại trả về toàn bộ mảng inside

    def sample(
        # Khai báo hàm sinh n điểm mẫu trong hình hộp theo chiến lược uniform, lhs hoặc sobol
        self,
        # Tham số self tham chiếu tới BoxDomain hiện tại
        n: int,
        # Khai báo số lượng mẫu cần sinh (>= 1); ví dụ có thể nhận: 1, 100, 256
        strategy: SamplingStrategy = "uniform",
        # Khai báo chiến lược lấy mẫu (mặc định "uniform"); ví dụ có thể nhận: "uniform", "lhs", "sobol"
        rng: Optional[np.random.Generator] = None,
        # Khai báo bộ sinh số ngẫu nhiên tùy chọn (mặc định None); ví dụ có thể nhận: np.random.default_rng(42) hoặc None
    ) -> np.ndarray:
        # Ví dụ truyền vào: n=4, strategy="lhs", rng=np.random.default_rng(42) (trên BoxDomain([[-2, 2], [0, 4]]))
        # Kết quả trả về: np.ndarray shape (4, 2), ví dụ np.array([[-1.23, 2.77], [1.44, 0.44], [-0.81, 3.86], [0.76, 1.98]])
        if n < 1:
            # Kiểm tra số lượng điểm yêu cầu phải ít nhất bằng 1
            raise ValueError("Number of samples n must be >= 1.")
            # Ném lỗi ValueError nếu n < 1
        rng = rng or np.random.default_rng()  # => rng nhận: bộ sinh rng đã truyền (hoặc Generator(PCG64) mới nếu rng là None)
        # Dùng bộ sinh số ngẫu nhiên được truyền vào, nếu None thì tạo bộ sinh mặc định mới
        low = self._bounds[:, 0]  # => low nhận: np.array([-2.0, 0.0])
        # Trích xuất vector cận dưới theo từng chiều
        high = self._bounds[:, 1]  # => high nhận: np.array([2.0, 4.0])
        # Trích xuất vector cận trên theo từng chiều

        if strategy == "uniform":
            # Nhánh lấy mẫu ngẫu nhiên đều độc lập trên hình lập phương đơn vị [0, 1]^s
            unit = rng.uniform(0.0, 1.0, size=(n, self.dim))  # => unit nhận: np.ndarray shape (n, 2) gồm các số thực trong [0.0, 1.0)
            # Sinh ma trận (n, s) số ngẫu nhiên phân phối đều trong [0, 1)
        elif strategy == "lhs":
            # Nhánh lấy mẫu phân tầng Latin Hypercube Sampling (phủ đều theo từng hình chiếu trục)
            sampler = qmc.LatinHypercube(d=self.dim, rng=rng)  # => sampler nhận: đối tượng LatinHypercube(d=2)
            # Khởi tạo bộ lấy mẫu Latin Hypercube của SciPy với số chiều self.dim
            unit = sampler.random(n=n)  # => unit nhận: np.ndarray shape (n, 2) trong [0.0, 1.0) theo lưới phân tầng LHS
            # Rút n điểm LHS trong [0, 1]^s
        elif strategy == "sobol":
            # Nhánh lấy mẫu chuỗi giả ngẫu nhiên độ lệch thấp Sobol (phủ đều không gian cao chiều)
            sampler = qmc.Sobol(d=self.dim, scramble=True, rng=rng)  # => sampler nhận: đối tượng Sobol(d=2, scramble=True)
            # Khởi tạo bộ lấy mẫu Sobol có xáo trộn (scramble=True) để giữ tính ngẫu nhiên thống kê
            unit = sampler.random(n=n)  # => unit nhận: np.ndarray shape (n, 2) trong [0.0, 1.0) theo chuỗi Sobol
            # Rút n điểm Sobol trong [0, 1]^s
        else:
            # Nhánh báo lỗi nếu tên chiến lược lấy mẫu không nằm trong {"uniform", "lhs", "sobol"}
            raise ValueError(f"Unsupported sampling strategy: {strategy!r}.")
            # Ném lỗi ValueError kèm tên chiến lược không hợp lệ

        return low + unit * (high - low)
        # Quy đổi các điểm từ [0, 1]^s sang miền vật lý [low, high] bằng phép co giãn tuyến tính và trả về


class ConstrainedDomain(BoxDomain):
    # Khai báo lớp ConstrainedDomain biểu diễn miền tổng quát hơn: hình hộp [a, b] cắt bởi các bất đẳng thức g_j(x) >= 0
    """General compact state space defined by a bounding box and smooth inequalities:
        Omega = { x in [a, b] | g_j(x) >= 0  for all j = 1, ..., m }.
    """

    def __init__(
        # Khai báo hàm khởi tạo miền bị ràng buộc kế thừa từ BoxDomain
        self,
        # Tham số self tham chiếu tới đối tượng ConstrainedDomain hiện tại
        bounds: Sequence[Sequence[float]],
        # Khai báo hình hộp bao ngoài; ví dụ có thể nhận: [[-2.0, 2.0], [-2.0, 2.0]]
        inequality_fns: Sequence[Callable[[np.ndarray], float]],
        # Khai báo danh sách các hàm ràng buộc bất đẳng thức g_j(x) >= 0; ví dụ có thể nhận: [lambda x: 4.0 - (x[0]**2 + x[1]**2)]
        max_rejection_batches: int = 500,
        # Khai báo số lô lấy mẫu loại bỏ (rejection sampling) tối đa (mặc định 500); ví dụ có thể nhận: 200, 500, 2000
    ) -> None:
        # Ví dụ truyền vào: bounds=[[-2, 2], [-2, 2]], inequality_fns=[lambda x: 4.0 - np.sum(x**2)], max_rejection_batches=500
        # Kết quả trả về: None (khởi tạo hình hộp bao và lưu danh sách hàm ràng buộc trên self)
        super().__init__(bounds)
        # Gọi hàm khởi tạo của lớp cha BoxDomain để kiểm tra và lưu hình hộp bao self._bounds
        if not inequality_fns:
            # Kiểm tra danh sách hàm ràng buộc không được để rỗng (nếu rỗng nên dùng trực tiếp BoxDomain)
            raise ValueError("Provide at least one inequality constraint g_j(x) >= 0.")
            # Ném lỗi ValueError nếu không truyền ít nhất một hàm bất đẳng thức
        self._inequality_fns = list(inequality_fns)  # => self._inequality_fns nhận: [<function g_1>] (list chứa các hàm g_j)
        # Sao chép danh sách các hàm bất đẳng thức vào thuộc tính nội bộ self._inequality_fns
        self._max_rejection_batches = max_rejection_batches  # => self._max_rejection_batches nhận: 500
        # Lưu giới hạn số lô thử tối đa cho thuật toán lấy mẫu loại bỏ

    def contains(self, X: np.ndarray) -> np.ndarray:
        # Khai báo hàm kiểm tra điểm X có vừa nằm trong hình hộp bao vừa thỏa mãn mọi g_j(x) >= -1e-12 hay không.
        # Khai báo tham số X: điểm đơn shape (s,) hoặc lô điểm shape (n, s); ví dụ có thể nhận: np.array([[1.0, 1.0], [1.8, 1.8]])
        # Ví dụ truyền vào: X = np.array([[1.0, 1.0], [1.8, 1.8]]) (với ràng buộc đĩa tròn bán kính 2: 4 - (x0^2 + x1^2) >= 0)
        # Kết quả trả về: np.array([True, False]) (vì 1^2+1^2=2 <= 4 hợp lệ, còn 1.8^2+1.8^2=6.48 > 4 vi phạm)
        X_arr = np.asarray(X, dtype=float)  # => X_arr nhận: np.array([[1.0, 1.0], [1.8, 1.8]], dtype=float64)
        # Chuyển đầu vào X về mảng NumPy kiểu float
        single = X_arr.ndim == 1  # => single nhận: False (với X 2D) hoặc True (với X 1D)
        # Ghi nhận xem đầu vào là một điểm đơn hay nhiều điểm
        pts = np.atleast_2d(X_arr)  # => pts nhận: np.array([[1.0, 1.0], [1.8, 1.8]]) shape (2, 2)
        # Chuẩn hóa về mảng 2D có shape (n, s)
        in_box = super().contains(pts)  # => in_box nhận: np.array([True, True]) (cả hai điểm đều nằm trong hộp [-2, 2]^2)
        # Gọi contains của lớp cha BoxDomain để lọc nhanh những điểm nằm trong hình hộp bao trước
        valid = in_box.copy()  # => valid nhận: np.array([True, True]) (bản sao mảng cờ hợp lệ để cập nhật thêm điều kiện bất đẳng thức)
        # Khởi tạo mảng kết quả valid bằng bản sao của in_box
        for idx in np.where(in_box)[0]:  # => idx nhận lần lượt: 0, 1 (chỉ số các điểm đã vượt qua bước kiểm tra hình hộp)
            # Chỉ kiểm tra các hàm bất đẳng thức trên những điểm đã nằm trong hình hộp bao để tiết kiệm tính toán
            for g in self._inequality_fns:  # => g nhận lần lượt từng hàm ràng buộc, ví dụ: lambda x: 4.0 - (x[0]**2 + x[1]**2)
                # Duyệt từng hàm bất đẳng thức g_j trong danh sách ràng buộc
                if float(g(pts[idx])) < -1e-12:
                    # Nếu g_j(x) < -1e-12 (vi phạm ràng buộc g_j(x) >= 0 vượt quá dung sai số học)
                    valid[idx] = False  # => valid[1] nhận: False (vì g([1.8, 1.8]) = -2.48 < -1e-12)
                    # Đánh dấu điểm tại vị trí idx là không thuộc miền Omega
                    break
                    # Thoát sớm vòng lặp các ràng buộc vì chỉ cần vi phạm 1 ràng buộc là điểm đã bị loại
        return valid[0] if single else valid
        # Trả về boolean đơn nếu đầu vào 1D, hoặc mảng boolean shape (n,) nếu đầu vào 2D

    def sample(
        # Khai báo hàm sinh n điểm mẫu trong miền ràng buộc bằng phương pháp lấy mẫu loại bỏ (rejection sampling)
        self,
        # Tham số self tham chiếu tới đối tượng ConstrainedDomain hiện tại
        n: int,
        # Khai báo số lượng mẫu hợp lệ cần thu thập; ví dụ có thể nhận: 10, 100
        strategy: SamplingStrategy = "uniform",
        # Khai báo chiến lược lấy mẫu ứng viên trên hình hộp bao (mặc định "uniform"); ví dụ có thể nhận: "uniform", "lhs", "sobol"
        rng: Optional[np.random.Generator] = None,
        # Khai báo bộ sinh số ngẫu nhiên tùy chọn (mặc định None); ví dụ có thể nhận: np.random.default_rng(42) hoặc None
    ) -> np.ndarray:
        # Ví dụ truyền vào: n=10, strategy="uniform", rng=np.random.default_rng(42) (trên đĩa tròn bán kính 2 trong hộp [-2, 2]^2)
        # Kết quả trả về: np.ndarray shape (10, 2) gồm đúng 10 điểm đều thỏa x0^2 + x1^2 <= 4
        rng = rng or np.random.default_rng()  # => rng nhận: bộ sinh rng đã truyền hoặc Generator(PCG64) mới
        # Đảm bảo luôn có một bộ sinh số ngẫu nhiên hợp lệ
        collected: List[np.ndarray] = []  # => collected nhận: []
        # Khai báo danh sách tích lũy các lô điểm hợp lệ đã chấp nhận; ví dụ có thể nhận: [array shape (24, 2), ...]
        total = 0  # => total nhận: 0
        # Khởi tạo biến đếm tổng số điểm hợp lệ đã thu thập được
        batch = max(n * 2, 32)  # => batch nhận: 32 (khi n=10 -> max(20, 32) = 32) hoặc 200 (khi n=100)
        # Chọn kích thước mỗi lô ứng viên gấp đôi n (tối thiểu 32) để giảm số vòng lặp rejection sampling
        for _ in range(self._max_rejection_batches):  # => _ nhận lần lượt: 0, 1, ..., 499 (dừng sớm ngay khi đủ n điểm)
            # Lặp tối đa _max_rejection_batches lần để sinh ứng viên trên hình hộp bao và lọc theo ràng buộc
            candidates = super().sample(batch, strategy=strategy, rng=rng)  # => candidates nhận: np.ndarray shape (32, 2) nằm trong hộp [-2, 2]^2
            # Gọi hàm sample của BoxDomain để sinh một lô ứng viên trên hình hộp bao ngoài
            mask = self.contains(candidates)  # => mask nhận: np.array([True, False, True, ...]) shape (32,)
            # Kiểm tra ứng viên nào thỏa mãn toàn bộ ràng buộc bất đẳng thức g_j(x) >= 0
            accepted = candidates[mask]  # => accepted nhận: np.ndarray shape (25, 2) (chỉ giữ lại ~78.5% điểm nằm trong đĩa tròn)
            # Lọc lấy mảng các điểm ứng viên được chấp nhận
            if len(accepted) > 0:
                # Nếu lô này thu được ít nhất 1 điểm hợp lệ
                collected.append(accepted)
                # Lưu lô điểm hợp lệ vào danh sách tích lũy collected
                total += len(accepted)  # => total nhận: 25 (cộng dồn số điểm hợp lệ đã thu được)
                # Cập nhật tổng số điểm hợp lệ đã thu thập
                if total >= n:
                    # Kiểm tra xem đã thu đủ hoặc vượt số điểm n yêu cầu hay chưa
                    return np.vstack(collected)[:n]
                    # Ghép các lô đã thu thập thành một ma trận 2D rồi cắt lấy đúng n hàng đầu tiên và trả về
        raise RuntimeError(
            # Ném ngoại lệ RuntimeError nếu chạy hết số lô tối đa vẫn chưa thu đủ n điểm hợp lệ
            f"ConstrainedDomain rejection sampler collected {total}/{n} points; "
            # Báo rõ mới thu được bao nhiêu điểm trên tổng số n điểm yêu cầu
            "feasible region may have near-zero volume."
            # Cảnh báo thể tích vùng khả thi có thể quá nhỏ hoặc rỗng so với hình hộp bao
        )
        # Kết thúc lệnh ném ngoại lệ RuntimeError

    def scipy_constraints(self, normalized: bool = False) -> List[dict]:
        # Khai báo hàm xuất danh sách ràng buộc bất đẳng thức g_j(x) >= 0 theo đúng định dạng của scipy.optimize.minimize (SLSQP).
        # Khai báo tham số normalized: True nếu bộ tối ưu SQP đang chạy trên tọa độ chuẩn hóa z thuộc [-1, 1]^s; ví dụ có thể nhận: True hoặc False
        # Ví dụ truyền vào: normalized=True (với 1 ràng buộc g(x) = 4 - ||x||^2)
        # Kết quả trả về: [{"type": "ineq", "fun": <lambda z: float(g(self.from_normalized(z)))>}]
        constraints: List[dict] = []  # => constraints nhận: []
        # Khai báo danh sách các từ điển ràng buộc SciPy; ví dụ có thể nhận: [{"type": "ineq", "fun": <callable>}]
        for g in self._inequality_fns:  # => g nhận lần lượt từng hàm bất đẳng thức trong self._inequality_fns
            # Duyệt từng hàm bất đẳng thức g_j để đóng gói thành dict ràng buộc cho SciPy
            if normalized:
                # Nếu bài toán tối ưu dùng biến chuẩn hóa z trong [-1, 1]^s
                constraints.append(
                    # Thêm từ điển ràng buộc loại "ineq" (SciPy hiểu là fun(z) >= 0)
                    {"type": "ineq", "fun": lambda z, _g=g: float(_g(self.from_normalized(z)))}
                    # Bọc hàm _g bằng tham số mặc định _g=g (tránh lỗi late-binding trong vòng lặp) và đổi z -> x vật lý trước khi gọi _g
                )
                # Hoàn tất thêm ràng buộc ở tọa độ chuẩn hóa vào danh sách constraints
            else:
                # Nếu bài toán tối ưu chạy trực tiếp trên tọa độ vật lý x trong Omega
                constraints.append({"type": "ineq", "fun": lambda x, _g=g: float(_g(x))})
                # Thêm trực tiếp ràng buộc "ineq" gọi _g(x) và ép kết quả về float
        return constraints
        # Trả về danh sách đầy đủ các ràng buộc bất đẳng thức để truyền cho scipy.optimize.minimize
