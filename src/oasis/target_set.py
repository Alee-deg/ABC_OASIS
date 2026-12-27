"""Target set U subset R^t abstractions and set-algebra combinators.

Responsibility:
    Represents the codomain target set U subset R^t whose pre-image P = F^{-1}(U)
    is sought. Supports intervals, multi-dimensional boxes (including one-sided
    unbounded intervals like [10, +inf)), norm balls, arbitrary predicates, and
    Boolean set operations (union `|`, intersection `&`, complement `~`, difference `-`).
"""

from __future__ import annotations
# Bật tính năng trì hoãn đánh giá type annotations (cho phép viết cú pháp kiểu mới như `int | None` và tự tham chiếu lớp)

from abc import ABC, abstractmethod
# Nhập lớp cơ sở trừu tượng ABC và decorator @abstractmethod để định nghĩa giao diện chung cho các tập đích U
from typing import Callable, Sequence, Tuple, Union
# Nhập các kiểu gợi ý (type hints) cho hàm vị từ, chuỗi biên, tuple kết quả và hợp kiểu

import numpy as np
# Nhập thư viện NumPy để kiểm tra điều kiện thuộc tập hợp trên mảng đầu ra Y của hàm xuôi F(x)


class TargetSet(ABC):
    # Khai báo lớp trừu tượng TargetSet biểu diễn tập đích U con của R^t trong bài toán nghịch đảo tập hợp P = F^{-1}(U)
    """Abstract base class for a target subset U subset R^t."""

    @abstractmethod
    # Đánh dấu phương thức trừu tượng bắt buộc mọi lớp con của TargetSet phải cài đặt
    def contains(self, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm kiểm tra giá trị đầu ra Y của F(x) có thuộc tập đích U hay không.
        # Khai báo tham số Y: mảng đầu ra có thể có shape (n, t), (n,) hoặc (t,); ví dụ có thể nhận: np.array([0.5, 1.5]) hoặc np.array([[0.2, 0.3], [2.0, 2.0]])
        # Ví dụ truyền vào: Y = np.array([0.5, 1.5]) (với U = [0.0, 1.0])
        # Kết quả trả về: np.array([True, False]) (hoặc bool đơn True nếu Y là 1 điểm đơn)
        """Evaluate membership `y in U` for outputs `Y` of shape `(n, t)`, `(n,)`, or `(t,)`."""

    def __or__(self, other: "TargetSet") -> "TargetSet":
        # Khai báo nạp chồng toán tử `|` để tạo phép hợp hai tập đích U_1 | U_2.
        # Khai báo tham số other: một đối tượng TargetSet khác; ví dụ có thể nhận: BoxTargetSet.interval(2.0, 3.0)
        # Ví dụ truyền vào: U1 = BoxTargetSet.interval(0.0, 1.0), other = BoxTargetSet.interval(2.0, 3.0) (gọi U1 | other)
        # Kết quả trả về: UnionTargetSet(U1, other) biểu diễn [0, 1] hợp [2, 3]
        return UnionTargetSet(self, other)
        # Tạo và trả về đối tượng UnionTargetSet kết hợp self và other bằng phép OR logic

    def __and__(self, other: "TargetSet") -> "TargetSet":
        # Khai báo nạp chồng toán tử `&` để tạo phép giao hai tập đích U_1 & U_2.
        # Khai báo tham số other: một đối tượng TargetSet khác; ví dụ có thể nhận: BallTargetSet([0.0, 0.0], radius=1.0)
        # Ví dụ truyền vào: U1 = BoxTargetSet([[0.0, 2.0], [0.0, 2.0]]), other = BallTargetSet([0.0, 0.0], 1.0) (gọi U1 & other)
        # Kết quả trả về: IntersectionTargetSet(U1, other) (phần tư hình tròn góc phần tư thứ nhất)
        return IntersectionTargetSet(self, other)
        # Tạo và trả về đối tượng IntersectionTargetSet kết hợp self và other bằng phép AND logic

    def __invert__(self) -> "TargetSet":
        # Khai báo nạp chồng toán tử `~` để lấy phần bù R^t \ U của tập đích hiện tại.
        # Ví dụ truyền vào: self = BoxTargetSet.interval(0.0, 1.0) (gọi ~self)
        # Kết quả trả về: ComplementTargetSet(self) biểu diễn (-inf, 0) hợp (1, +inf)
        return ComplementTargetSet(self)
        # Tạo và trả về đối tượng ComplementTargetSet đảo ngược kết quả contains của self

    def __sub__(self, other: "TargetSet") -> "TargetSet":
        # Khai báo nạp chồng toán tử `-` để tạo hiệu hai tập đích U_1 \ U_2 = U_1 & (~U_2).
        # Khai báo tham số other: tập đích cần trừ bỏ; ví dụ có thể nhận: BallTargetSet([0.0, 0.0], radius=0.5)
        # Ví dụ truyền vào: U1 = BallTargetSet([0.0, 0.0], 1.0), other = BallTargetSet([0.0, 0.0], 0.5) (gọi U1 - other)
        # Kết quả trả về: IntersectionTargetSet(U1, ComplementTargetSet(other)) (vành khuyên 0.5 < ||y|| <= 1.0)
        return IntersectionTargetSet(self, ComplementTargetSet(other))
        # Biểu diễn hiệu tập hợp bằng giao của self với phần bù của other rồi trả về


def _as_2d_outputs(Y: np.ndarray, expected_dim: int | None = None) -> Tuple[np.ndarray, bool]:
    # Khai báo hàm tiện ích nội bộ chuẩn hóa mọi đầu ra Y (vô hướng 0D, mảng 1D hoặc ma trận 2D) về dạng 2D (n, t) kèm cờ single.
    # Khai báo tham số: Y (ví dụ: 0.5, np.array([0.5, 1.5]), np.array([0.2, 0.3]) hoặc np.array([[0.2, 0.3], [1.0, 1.0]])); expected_dim (số chiều t kỳ vọng, ví dụ: None, 1, 2)
    # Ví dụ truyền vào: Y = 0.5, expected_dim = 1 -> trả về (np.array([[0.5]]), True)
    # Ví dụ truyền vào: Y = np.array([0.5, 1.5]), expected_dim = 1 -> trả về (np.array([[0.5], [1.5]]), False)
    # Ví dụ truyền vào: Y = np.array([0.2, 0.3]), expected_dim = 2 -> trả về (np.array([[0.2, 0.3]]), True)
    """Normalize scalar/1D/2D output arrays into `(n, t)` and track if input was a single point."""
    arr = np.asarray(Y, dtype=float)  # => arr nhận: np.array(0.5) (0D) hoặc np.array([0.5, 1.5]) (1D) hoặc np.array([[0.2, 0.3]]) (2D)
    # Chuyển đầu vào Y sang mảng NumPy kiểu số thực float
    if arr.ndim == 0:
        # Trường hợp đầu vào là một số vô hướng đơn (ví dụ F(x) trả về 0.5)
        pts = arr.reshape(1, 1)  # => pts nhận: np.array([[0.5]]) shape (1, 1)
        # Đưa số vô hướng về ma trận 2D kích thước (1, 1)
        single = True  # => single nhận: True
        # Đánh dấu đầu vào ban đầu là một điểm đơn để kết quả contains trả về boolean đơn
    elif arr.ndim == 1:
        # Trường hợp đầu vào là mảng 1 chiều (có thể là lô n số vô hướng hoặc 1 vector t chiều)
        if expected_dim is None or expected_dim == 1:
            # Nếu tập đích là 1 chiều (t = 1) hoặc không ràng buộc chiều, coi mảng 1D là n đầu ra vô hướng
            # 1D array of n scalar outputs -> (n, 1), unless length == expected_dim > 1
            pts = arr.reshape(-1, 1)  # => pts nhận: np.array([[0.5], [1.5]]) shape (2, 1)
            # Chuyển mảng 1D độ dài n thành ma trận cột (n, 1)
            single = False  # => single nhận: False
            # Đánh dấu đây là lô nhiều điểm (trả về mảng boolean độ dài n)
        elif arr.shape[0] == expected_dim:
            # Nếu tập đích có t > 1 chiều và độ dài mảng 1D khớp đúng bằng t, coi đây là 1 vector đầu ra duy nhất
            pts = arr.reshape(1, expected_dim)  # => pts nhận: np.array([[0.2, 0.3]]) shape (1, 2)
            # Đưa vector 1D độ dài t thành ma trận 1 hàng shape (1, t)
            single = True  # => single nhận: True
            # Đánh dấu đầu vào là một điểm đầu ra duy nhất
        else:
            # Nhánh lỗi khi độ dài mảng 1D không khớp với số chiều expected_dim > 1 của tập đích
            raise ValueError(
                # Ném lỗi ValueError vì không thể biến mảng 1D sang chiều t mong muốn
                f"Cannot reshape 1D output of length {arr.shape[0]} to target dim {expected_dim}."
                # Ghi rõ độ dài mảng 1D nhận được và số chiều tập đích kỳ vọng
            )
            # Kết thúc lệnh ném ValueError
    elif arr.ndim == 2:
        # Trường hợp đầu vào đã là ma trận 2D có sẵn dạng (n, t)
        pts = arr  # => pts nhận: mảng 2D arr giữ nguyên shape (n, t), ví dụ shape (10, 2)
        # Giữ nguyên mảng 2D
        single = False  # => single nhận: False
        # Đánh dấu đầu vào là dạng lô 2D (trả về mảng boolean độ dài n)
    else:
        # Nhánh lỗi nếu đầu vào có từ 3 chiều trở lên (ndim >= 3)
        raise ValueError(f"Expected 0D, 1D, or 2D output array, got shape {arr.shape}.")
        # Ném lỗi ValueError kèm hình dạng mảng không hợp lệ

    if expected_dim is not None and pts.shape[1] != expected_dim:
        # Kiểm tra lần cuối số cột của pts có khớp đúng số chiều expected_dim của tập đích hay không
        raise ValueError(f"Expected output dimension {expected_dim}, got {pts.shape[1]}.")
        # Ném lỗi ValueError nếu số chiều thực tế của đầu ra F(x) lệch với tập đích U
    return pts, single
    # Trả về cặp (ma trận 2D pts shape (n, t), cờ boolean single)


class BoxTargetSet(TargetSet):
    # Khai báo lớp BoxTargetSet biểu diễn tập đích dạng hình hộp U = [low_1, high_1] x ... x [low_t, high_t] trong R^t
    """Hyper-rectangular target set U = prod_{j=1}^t [low_j, high_j] subset R^t.

    Supports `-np.inf` and `+np.inf` bounds for one-sided threshold constraints
    (e.g. `BoxTargetSet.lower_bound(10.0)` for `u_min >= 10` in Lotka-Volterra).
    """

    def __init__(self, bounds: Sequence[Sequence[float]]) -> None:
        # Khai báo hàm khởi tạo tập đích hình hộp từ các cặp cận [low_j, high_j] (hỗ trợ cả -np.inf và +np.inf).
        # Khai báo tham số bounds: cặp (low, high) cho 1D hoặc danh sách cặp [(low_1, high_1), ...] cho t chiều; ví dụ có thể nhận: (0.0, 1.0) hoặc [(0.0, 1.0), (-0.5, 0.5)]
        # Ví dụ truyền vào: bounds = (0.0, 1.0) -> trả về None (lưu self._bounds = np.array([[0.0, 1.0]]))
        arr = np.asarray(bounds, dtype=float)  # => arr nhận: np.array([0.0, 1.0]) (nếu truyền tuple 1D) hoặc np.array([[0.0, 1.0], [-0.5, 0.5]])
        # Chuyển tham số bounds về mảng NumPy kiểu số thực float
        if arr.ndim == 1 and arr.shape[0] == 2:
            # Hỗ trợ cú pháp ngắn gọn khi người dùng truyền trực tiếp 1 cặp (low, high) cho bài toán đầu ra 1D
            arr = arr.reshape(1, 2)  # => arr nhận: np.array([[0.0, 1.0]]) shape (1, 2)
            # Biến mảng 1D độ dài 2 thành ma trận 2D shape (1, 2)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
            # Kiểm tra mảng biên phải có dạng 2D (t, 2) với t >= 1
            raise ValueError("Target bounds must have shape (t, 2) or (2,).")
            # Ném lỗi ValueError nếu kích thước bounds không hợp lệ
        if np.any(arr[:, 1] < arr[:, 0]):
            # Kiểm tra mỗi khoảng [low_j, high_j] đều phải có high_j >= low_j (cho phép điểm đơn khi high_j == low_j)
            raise ValueError("Each target interval [low_j, high_j] must satisfy high_j >= low_j.")
            # Ném lỗi ValueError nếu có khoảng bị đảo ngược (high_j < low_j)
        self._bounds = arr  # => self._bounds nhận: np.array([[0.0, 1.0]]) shape (t, 2)
        # Lưu mảng biên của tập đích hình hộp vào thuộc tính nội bộ self._bounds

    @classmethod
    # Đánh dấu phương thức lớp (gọi trực tiếp qua BoxTargetSet.interval(low, high))
    def interval(cls, low: float, high: float) -> "BoxTargetSet":
        # Khai báo hàm tạo nhanh tập đích đoạn đóng 1 chiều [low, high].
        # Khai báo tham số: low (cận dưới, ví dụ 0.0), high (cận trên, ví dụ 1.0)
        # Ví dụ truyền vào: low=0.0, high=1.0
        # Kết quả trả về: BoxTargetSet([(0.0, 1.0)])
        """1D closed interval `[low, high]` subset R."""
        return cls([(float(low), float(high))])
        # Gọi hàm khởi tạo với danh sách chứa 1 cặp (low, high) và trả về đối tượng BoxTargetSet

    @classmethod
    # Đánh dấu phương thức lớp tạo nửa khoảng chặn dưới (gọi qua BoxTargetSet.lower_bound(...))
    def lower_bound(cls, threshold: float, strict: bool = False) -> "TargetSet":
        # Khai báo hàm tạo tập đích tia 1 chiều [threshold, +inf) hoặc (threshold, +inf) nếu strict=True.
        # Khai báo tham số: threshold (ngưỡng chặn dưới, ví dụ 10.0), strict (True cho '>', False cho '>='; mặc định False)
        # Ví dụ truyền vào: threshold=10.0, strict=False -> trả về BoxTargetSet([(10.0, inf)])
        # Ví dụ truyền vào: threshold=10.0, strict=True -> trả về PredicateTargetSet kiểm tra y > 10.0
        """1D ray `[threshold, +inf)` (or `(threshold, +inf)` if `strict=True`)."""
        if strict:
            # Nếu yêu cầu bất đẳng thức nghiêm ngặt y > threshold (không bao gồm điểm biên threshold)
            return PredicateTargetSet(lambda y: float(np.squeeze(y)) > threshold, dim=1)
            # Trả về PredicateTargetSet kiểm tra điều kiện nghiêm ngặt y > threshold
        return cls([(float(threshold), float(np.inf))])
        # Nếu không nghiêm ngặt (y >= threshold), trả về BoxTargetSet với cận trên +inf

    @classmethod
    # Đánh dấu phương thức lớp tạo nửa khoảng chặn trên (gọi qua BoxTargetSet.upper_bound(...))
    def upper_bound(cls, threshold: float, strict: bool = False) -> "TargetSet":
        # Khai báo hàm tạo tập đích tia 1 chiều (-inf, threshold] hoặc (-inf, threshold) nếu strict=True.
        # Khai báo tham số: threshold (ngưỡng chặn trên, ví dụ 1.0), strict (True cho '<', False cho '<='; mặc định False)
        # Ví dụ truyền vào: threshold=1.0, strict=False -> trả về BoxTargetSet([(-inf, 1.0)])
        # Ví dụ truyền vào: threshold=1.0, strict=True -> trả về PredicateTargetSet kiểm tra y < 1.0
        """1D ray `(-inf, threshold]` (or `(-inf, threshold)` if `strict=True`)."""
        if strict:
            # Nếu yêu cầu bất đẳng thức nghiêm ngặt y < threshold
            return PredicateTargetSet(lambda y: float(np.squeeze(y)) < threshold, dim=1)
            # Trả về PredicateTargetSet kiểm tra điều kiện nghiêm ngặt y < threshold
        return cls([(float(-np.inf), float(threshold))])
        # Nếu không nghiêm ngặt (y <= threshold), trả về BoxTargetSet với cận dưới -inf

    @property
    # Biến dim thành thuộc tính chỉ đọc trả về số chiều t của tập đích
    def dim(self) -> int:
        # Khai báo thuộc tính trả về số chiều đầu ra t của BoxTargetSet.
        # Ví dụ truyền vào: self (với self._bounds = np.array([[0.0, 1.0]]))
        # Kết quả trả về: 1 (kiểu int)
        return int(self._bounds.shape[0])
        # Trả về số hàng của mảng self._bounds dưới dạng số nguyên int

    @property
    # Biến bounds thành thuộc tính chỉ đọc trả về mảng biên của tập đích
    def bounds(self) -> np.ndarray:
        # Khai báo thuộc tính trả về mảng biên shape (t, 2).
        # Ví dụ truyền vào: self (với BoxTargetSet([(0.0, 1.0)]))
        # Kết quả trả về: np.array([[0.0, 1.0]])
        return self._bounds
        # Trả về thuộc tính nội bộ self._bounds

    def contains(self, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm kiểm tra các giá trị đầu ra Y có nằm trong hình hộp [low_j, high_j] theo mọi chiều j hay không.
        # Khai báo tham số Y: đầu ra của F(x); ví dụ có thể nhận: np.array([0.4, 1.2, 0.0]) hoặc 0.4
        # Ví dụ truyền vào: Y = np.array([0.4, 1.2, 0.0]) (với BoxTargetSet([(0.0, 1.0)]))
        # Kết quả trả về: np.array([True, False, True]) (hoặc np.bool_(True) nếu Y = 0.4)
        pts, single = _as_2d_outputs(Y, expected_dim=self.dim)  # => pts nhận: np.array([[0.4], [1.2], [0.0]]) shape (3, 1); single nhận: False
        # Chuẩn hóa đầu vào Y về ma trận 2D (n, t) và kiểm tra đúng số chiều self.dim
        inside = np.all(
            # Kiểm tra đồng thời mọi chiều j đều thỏa low_j <= y_j <= high_j
            (pts >= self._bounds[:, 0]) & (pts <= self._bounds[:, 1]),
            # So sánh từng tọa độ đầu ra với cột cận dưới (cột 0) và cột cận trên (cột 1)
            axis=1,
            # Thực hiện phép AND theo hàng (tất cả t chiều phải cùng đúng)
        )  # => inside nhận: np.array([True, False, True]) shape (3,)
        # Gán mảng kết quả boolean vào biến inside
        return inside[0] if single else inside
        # Trả về một giá trị boolean đơn nếu đầu vào là 1 điểm, ngược lại trả về toàn bộ mảng inside


class BallTargetSet(TargetSet):
    # Khai báo lớp BallTargetSet biểu diễn tập đích hình cầu chuẩn L_p: U = { y trong R^t | ||y - center||_p <= radius }
    """Norm ball U = { y in R^t | ||y - center||_p <= radius }."""

    def __init__(
        # Khai báo hàm khởi tạo hình cầu theo tâm, bán kính và bậc chuẩn p
        self, center: Union[float, Sequence[float]], radius: float, p: float = 2.0
        # Khai báo tham số: center (ví dụ: [0.0, 0.0] hoặc 0.5), radius (bán kính >= 0, ví dụ: 1.0), p (bậc chuẩn, mặc định 2.0 = Euclid; ví dụ: 1.0, 2.0, np.inf)
    ) -> None:
        # Ví dụ truyền vào: center=[0.0, 0.0], radius=1.0, p=2.0
        # Kết quả trả về: None (lưu _center=array([0.0, 0.0]), _radius=1.0, _p=2.0 trên self)
        c = np.atleast_1d(np.asarray(center, dtype=float))  # => c nhận: np.array([0.0, 0.0]) shape (2,) (hoặc array([0.5]) nếu center=0.5)
        # Chuyển tâm center thành mảng NumPy ít nhất 1 chiều kiểu float
        if c.ndim != 1 or radius < 0:
            # Kiểm tra tâm phải là vector 1D (hoặc vô hướng đã ép 1D) và bán kính không được âm
            raise ValueError("center must be 1D/scalar and radius >= 0.")
            # Ném lỗi ValueError nếu tâm nhiều hơn 1 chiều hoặc radius < 0
        self._center = c  # => self._center nhận: np.array([0.0, 0.0])
        # Lưu vector tọa độ tâm hình cầu vào thuộc tính nội bộ self._center
        self._radius = float(radius)  # => self._radius nhận: 1.0
        # Lưu bán kính hình cầu dưới dạng float
        self._p = float(p)  # => self._p nhận: 2.0
        # Lưu bậc chuẩn L_p (ví dụ 2.0 cho khoảng cách Euclid, 1.0 cho Manhattan, np.inf cho Chebyshev)

    @property
    # Biến dim thành thuộc tính chỉ đọc trả về số chiều t của hình cầu
    def dim(self) -> int:
        # Khai báo thuộc tính trả về số chiều t của không gian đầu ra.
        # Ví dụ truyền vào: self (với self._center = np.array([0.0, 0.0]))
        # Kết quả trả về: 2
        return int(self._center.shape[0])
        # Trả về độ dài vector tâm dưới dạng số nguyên int

    def contains(self, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm kiểm tra các điểm Y có khoảng cách chuẩn L_p tới tâm nhỏ hơn hoặc bằng bán kính hay không.
        # Khai báo tham số Y: mảng đầu ra; ví dụ có thể nhận: np.array([[0.6, 0.8], [1.0, 1.0]])
        # Ví dụ truyền vào: Y = np.array([[0.6, 0.8], [1.0, 1.0]]) (với center=[0.0, 0.0], radius=1.0, p=2.0)
        # Kết quả trả về: np.array([True, False]) (vì ||[0.6, 0.8]||_2 = 1.0 <= 1.0, còn ||[1.0, 1.0]||_2 = 1.414 > 1.0)
        pts, single = _as_2d_outputs(Y, expected_dim=self.dim)  # => pts nhận: np.array([[0.6, 0.8], [1.0, 1.0]]) shape (2, 2); single nhận: False
        # Chuẩn hóa đầu ra Y về dạng 2D (n, t) khớp với chiều của hình cầu
        dists = np.linalg.norm(pts - self._center, ord=self._p, axis=1)  # => dists nhận: np.array([1.0, 1.41421356]) shape (2,)
        # Tính khoảng cách chuẩn L_p từ từng điểm hàng trong pts tới tâm self._center
        inside = dists <= self._radius  # => inside nhận: np.array([True, False]) shape (2,)
        # So sánh từng khoảng cách với bán kính self._radius để xác định điểm thuộc hình cầu
        return inside[0] if single else inside
        # Trả về boolean đơn nếu đầu vào là 1 điểm, ngược lại trả về mảng boolean inside


class PredicateTargetSet(TargetSet):
    # Khai báo lớp PredicateTargetSet biểu diễn tập đích tùy ý định nghĩa bởi một hàm vị từ logic trả về True/False
    """Arbitrary target set U defined by a boolean membership predicate."""

    def __init__(
        # Khai báo hàm khởi tạo tập đích dựa trên hàm kiểm tra điều kiện predicate tùy chỉnh
        self,
        # Tham số self tham chiếu tới đối tượng PredicateTargetSet hiện tại
        predicate: Callable[[np.ndarray], Union[bool, np.ndarray]],
        # Khai báo hàm vị từ nhận điểm y (hoặc ma trận pts nếu vectorized=True) và trả về bool; ví dụ có thể nhận: lambda y: y[0] + y[1] > 1.0
        dim: int | None = None,
        # Khai báo số chiều đầu ra t kỳ vọng (mặc định None là chấp nhận mọi chiều); ví dụ có thể nhận: None, 1, 2
        vectorized: bool = False,
        # Khai báo cờ báo predicate có nhận trực tiếp mảng 2D (n, t) hay chỉ nhận từng điểm 1D (mặc định False); ví dụ có thể nhận: False hoặc True
    ) -> None:
        # Ví dụ truyền vào: predicate=lambda y: y[0] + y[1] > 1.0, dim=2, vectorized=False
        # Kết quả trả về: None (lưu hàm vị từ và cấu hình lên self)
        self._predicate = predicate  # => self._predicate nhận: <function <lambda>> (hàm vị từ người dùng truyền vào)
        # Lưu hàm vị từ vào thuộc tính nội bộ self._predicate
        self._dim = dim  # => self._dim nhận: 2 (hoặc None)
        # Lưu số chiều đầu ra kỳ vọng (nếu có) để kiểm tra hợp lệ đầu vào
        self._vectorized = vectorized  # => self._vectorized nhận: False (hoặc True)
        # Lưu cờ xác định cách gọi predicate theo từng hàng hay theo cả lô 2D

    def contains(self, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm đánh giá hàm vị từ trên các điểm đầu ra Y để xác định điểm nào thuộc U.
        # Khai báo tham số Y: mảng đầu ra; ví dụ có thể nhận: np.array([[0.8, 0.5], [0.2, 0.3]])
        # Ví dụ truyền vào: Y = np.array([[0.8, 0.5], [0.2, 0.3]]) (với predicate = lambda y: y[0] + y[1] > 1.0)
        # Kết quả trả về: np.array([True, False]) (vì 0.8 + 0.5 = 1.3 > 1.0 còn 0.2 + 0.3 = 0.5 <= 1.0)
        pts, single = _as_2d_outputs(Y, expected_dim=self._dim)  # => pts nhận: np.array([[0.8, 0.5], [0.2, 0.3]]) shape (2, 2); single nhận: False
        # Chuẩn hóa Y về ma trận 2D (n, t) và kiểm tra chiều nếu self._dim khác None
        if self._vectorized:
            # Nếu hàm vị từ hỗ trợ xử lý vector hóa cả ma trận 2D (n, t) cùng lúc
            res = np.asarray(self._predicate(pts), dtype=bool)  # => res nhận: np.array([True, False], dtype=bool)
            # Gọi trực tiếp predicate(pts) trên toàn bộ lô và ép kiểu mảng boolean
        else:
            # Nếu hàm vị từ chỉ viết cho từng điểm đơn 1D
            res = np.array([bool(self._predicate(row)) for row in pts], dtype=bool)  # => res nhận: np.array([True, False], dtype=bool)
            # Lặp qua từng hàng (điểm) trong pts, gọi predicate(row) rồi gom thành mảng boolean
        return res[0] if single else res
        # Trả về boolean đơn nếu đầu vào là 1 điểm, ngược lại trả về mảng boolean res


class UnionTargetSet(TargetSet):
    # Khai báo lớp biểu diễn phép hợp hai tập đích: U_1 hợp U_2 (điểm thuộc ít nhất một trong hai tập)
    """Set union U_1 cup U_2."""

    def __init__(self, left: TargetSet, right: TargetSet) -> None:
        # Khai báo hàm khởi tạo phép hợp hai tập đích left và right.
        # Khai báo tham số: left (ví dụ: BoxTargetSet.interval(0.0, 1.0)), right (ví dụ: BoxTargetSet.interval(2.0, 3.0))
        # Ví dụ truyền vào: left=BoxTargetSet.interval(0.0, 1.0), right=BoxTargetSet.interval(2.0, 3.0) -> trả về None
        self._left = left  # => self._left nhận: BoxTargetSet([(0.0, 1.0)])
        # Lưu tập đích vế trái U_1
        self._right = right  # => self._right nhận: BoxTargetSet([(2.0, 3.0)])
        # Lưu tập đích vế phải U_2

    def contains(self, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm kiểm tra Y có thuộc U_1 HOẶC thuộc U_2 hay không.
        # Khai báo tham số Y: mảng đầu ra; ví dụ có thể nhận: np.array([0.5, 1.5, 2.5])
        # Ví dụ truyền vào: Y = np.array([0.5, 1.5, 2.5]) (với [0, 1] hợp [2, 3])
        # Kết quả trả về: np.array([True, False, True])
        return np.logical_or(self._left.contains(Y), self._right.contains(Y))
        # Kết hợp kết quả kiểm tra của hai tập bằng phép OR logic theo từng phần tử và trả về


class IntersectionTargetSet(TargetSet):
    # Khai báo lớp biểu diễn phép giao hai tập đích: U_1 giao U_2 (điểm phải thuộc đồng thời cả hai tập)
    """Set intersection U_1 cap U_2."""

    def __init__(self, left: TargetSet, right: TargetSet) -> None:
        # Khai báo hàm khởi tạo phép giao hai tập đích left và right.
        # Khai báo tham số: left (ví dụ: BoxTargetSet.interval(0.0, 2.0)), right (ví dụ: BoxTargetSet.interval(1.0, 3.0))
        # Ví dụ truyền vào: left=BoxTargetSet.interval(0.0, 2.0), right=BoxTargetSet.interval(1.0, 3.0) -> trả về None
        self._left = left  # => self._left nhận: BoxTargetSet([(0.0, 2.0)])
        # Lưu tập đích vế trái U_1
        self._right = right  # => self._right nhận: BoxTargetSet([(1.0, 3.0)])
        # Lưu tập đích vế phải U_2

    def contains(self, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm kiểm tra Y có thuộc đồng thời cả U_1 VÀ U_2 hay không.
        # Khai báo tham số Y: mảng đầu ra; ví dụ có thể nhận: np.array([0.5, 1.5, 2.5])
        # Ví dụ truyền vào: Y = np.array([0.5, 1.5, 2.5]) (với [0, 2] giao [1, 3] = [1, 2])
        # Kết quả trả về: np.array([False, True, False])
        return np.logical_and(self._left.contains(Y), self._right.contains(Y))
        # Kết hợp kết quả kiểm tra của hai tập bằng phép AND logic theo từng phần tử và trả về


class ComplementTargetSet(TargetSet):
    # Khai báo lớp biểu diễn phần bù của một tập đích: R^t \ U (những điểm KHÔNG nằm trong U)
    """Set complement R^t \\ U."""

    def __init__(self, inner: TargetSet) -> None:
        # Khai báo hàm khởi tạo tập phần bù từ tập đích gốc inner.
        # Khai báo tham số inner: tập đích cần lấy phần bù; ví dụ có thể nhận: BoxTargetSet.interval(0.0, 1.0)
        # Ví dụ truyền vào: inner=BoxTargetSet.interval(0.0, 1.0) -> trả về None
        self._inner = inner  # => self._inner nhận: BoxTargetSet([(0.0, 1.0)])
        # Lưu tập đích gốc U vào thuộc tính nội bộ self._inner

    def contains(self, Y: np.ndarray) -> np.ndarray:
        # Khai báo hàm kiểm tra Y có KHÔNG thuộc tập gốc inner hay không.
        # Khai báo tham số Y: mảng đầu ra; ví dụ có thể nhận: np.array([0.5, 1.5])
        # Ví dụ truyền vào: Y = np.array([0.5, 1.5]) (với phần bù của [0, 1])
        # Kết quả trả về: np.array([False, True])
        return np.logical_not(self._inner.contains(Y))
        # Đảo ngược giá trị boolean trả về từ self._inner.contains(Y) bằng phép NOT logic và trả về
