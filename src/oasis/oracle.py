"""Set-inversion classification oracle phi: Omega -> {-1, +1} (Equation 1).

Responsibility:
    Bridges the forward model F: Omega -> R^t and the target set U subset R^t
    to produce binary labels:
        phi(x) = +1   if F(x) in U
        phi(x) = -1   if F(x) not in U
    Supports both scalar/vector single-point forward functions (e.g. ODE solvers,
    PDE simulations) and vectorized batch forward functions, while tracking
    evaluation counts, cumulative forward-model runtime, and optional caching.
"""

from __future__ import annotations
# Bật tính năng trì hoãn đánh giá type annotations để dùng linh hoạt các kiểu tự tham chiếu trong file

import time
# Nhập module time chuẩn để đo thời gian thực thi tích lũy của hàm xuôi F(x)
from typing import Callable, Dict, Optional, Sequence, Tuple, Union
# Nhập các kiểu gợi ý (type hints) cho hàm, từ điển cache, giá trị tùy chọn, chuỗi, tuple và hợp kiểu

import numpy as np
# Nhập thư viện NumPy để xử lý mảng đầu vào X, đầu ra Y và nhãn nhị phân {-1, +1}

from .target_set import BoxTargetSet, TargetSet
# Nhập lớp cơ sở TargetSet và lớp hình hộp BoxTargetSet để kiểm tra điều kiện F(x) thuộc tập đích U


class SetInversionOracle:
    # Khai báo lớp SetInversionOracle cài đặt hàm oracle phân loại phi(x) -> {-1, +1} của bài toán P = F^{-1}(U)
    """Oracle evaluating membership in the pre-image P = F^{-1}(U)."""

    def __init__(
        # Khai báo hàm khởi tạo đối tượng oracle từ hàm xuôi F và tập đích U
        self,
        # Tham số self tham chiếu tới đối tượng SetInversionOracle đang được khởi tạo
        forward_fn: Callable[[np.ndarray], Union[float, np.ndarray]],
        # Khai báo tham số hàm xuôi F: Omega -> R^t; ví dụ có thể nhận: lambda x: x[0]**2 + x[1]**2
        target_set: Union[TargetSet, Tuple[float, float], Sequence[Tuple[float, float]]],
        # Khai báo tham số tập đích U; ví dụ có thể nhận: (0.0, 1.0), [(0.0, 1.0), (-0.5, 0.5)] hoặc BoxTargetSet([(0.0, 1.0)])
        vectorized: bool = False,
        # Khai báo cờ báo forward_fn có nhận trực tiếp mảng 2D (n, s) hay chỉ nhận từng điểm 1D (s,) (mặc định False); ví dụ có thể nhận: False hoặc True
        enable_cache: bool = False,
        # Khai báo cờ bật/tắt lưu bộ nhớ đệm (memoization) nhãn theo tọa độ đã làm tròn (mặc định False); ví dụ có thể nhận: False hoặc True
        cache_decimals: int = 12,
        # Khai báo số chữ số thập phân dùng để làm tròn tọa độ làm khóa cache khi enable_cache=True (mặc định 12); ví dụ có thể nhận: 8, 12
    ) -> None:
        # Ví dụ truyền vào: forward_fn=lambda x: x[0]**2 + x[1]**2, target_set=(0.0, 1.0), vectorized=False, enable_cache=False, cache_decimals=12
        # Kết quả trả về: None (khởi tạo các thuộc tính hàm xuôi, tập đích, cache và bộ đếm thống kê trên self)
        """Initialize the set-inversion oracle.

        Args:
            forward_fn: Forward mapping `F: Omega -> R^t`. When `vectorized=False`,
                `forward_fn(x)` receives a 1D array `x` of shape `(s,)` and returns
                a scalar or 1D array of shape `(t,)`. When `vectorized=True`,
                `forward_fn(X)` receives a 2D array `X` of shape `(n, s)` and returns
                an array of shape `(n,)` or `(n, t)`.
            target_set: Either a `TargetSet` instance, a 2-tuple `(low, high)` for a
                1D interval `[low, high]`, or a sequence of `(low_j, high_j)` pairs.
            vectorized: Whether `forward_fn` natively evaluates 2D batches `(n, s)`.
            enable_cache: Whether to memoize labels by rounded input coordinates.
            cache_decimals: Decimal places used for cache keys when `enable_cache=True`.
        """
        self._forward_fn = forward_fn  # => self._forward_fn nhận: <function <lambda>> (ví dụ lambda x: x[0]**2 + x[1]**2)
        # Lưu hàm ánh xạ xuôi F(x) vào thuộc tính nội bộ self._forward_fn
        if isinstance(target_set, TargetSet):
            # Kiểm tra xem target_set truyền vào đã là một đối tượng kế thừa TargetSet hay chưa
            self._target_set = target_set  # => self._target_set nhận: đối tượng TargetSet đã truyền (ví dụ BallTargetSet([0, 0], 1.0))
            # Nếu đúng là TargetSet thì lưu trực tiếp không cần bọc lại
        else:
            # Nếu người dùng truyền dạng cặp (low, high) hoặc danh sách các cặp [(low_j, high_j), ...]
            self._target_set = BoxTargetSet(target_set)  # type: ignore[arg-type]  # => self._target_set nhận: BoxTargetSet([(0.0, 1.0)])
            # Tự động bọc các cặp biên thành đối tượng BoxTargetSet
        self._vectorized = vectorized  # => self._vectorized nhận: False (hoặc True)
        # Lưu cờ chế độ tính toán theo lô (vectorized)
        self._enable_cache = enable_cache  # => self._enable_cache nhận: False (hoặc True)
        # Lưu cờ bật/tắt bộ nhớ đệm kết quả nhãn
        self._cache_decimals = cache_decimals  # => self._cache_decimals nhận: 12
        # Lưu số chữ số thập phân dùng để chuẩn hóa khóa tra cứu cache
        self._cache: Dict[bytes, int] = {}  # => self._cache nhận: {}
        # Khai báo và khởi tạo từ điển cache ánh xạ khóa bytes của tọa độ -> nhãn {-1, +1}; ví dụ có thể nhận: {b'\x00...': 1}
        self.n_evaluations: int = 0  # => self.n_evaluations nhận: 0
        # Khai báo và khởi tạo biến đếm tổng số điểm đã gọi qua hàm xuôi F(x); sau khi chạy có thể nhận: 500
        self.total_eval_time: float = 0.0  # => self.total_eval_time nhận: 0.0
        # Khai báo và khởi tạo tổng thời gian tính hàm xuôi F(x) tính bằng giây; sau khi chạy có thể nhận: 0.128

    @classmethod
    # Đánh dấu phương thức lớp cho phép tạo oracle trực tiếp qua SetInversionOracle.from_indicator(...)
    def from_indicator(
        # Khai báo hàm khởi tạo tiện ích cho trường hợp đã có sẵn hàm chỉ thị nhị phân trả về True/False hoặc +1/-1
        cls,
        # Tham số lớp cls (tương ứng SetInversionOracle)
        indicator_fn: Callable[[np.ndarray], Union[bool, int, float, np.ndarray]],
        # Khai báo hàm chỉ thị đầu vào; ví dụ có thể nhận: lambda x: (x[0]**2 + x[1]**2) <= 1.0
        vectorized: bool = False,
        # Khai báo cờ indicator_fn có hỗ trợ đầu vào 2D (n, s) hay không (mặc định False); ví dụ có thể nhận: False hoặc True
        enable_cache: bool = False,
        # Khai báo cờ bật/tắt cache nhãn (mặc định False); ví dụ có thể nhận: False hoặc True
    ) -> "SetInversionOracle":
        # Ví dụ truyền vào: indicator_fn=lambda x: x[0]**2 + x[1]**2 <= 1.0, vectorized=False, enable_cache=False
        # Kết quả trả về: đối tượng SetInversionOracle ánh xạ True (hoặc > 0.5) -> +1 và False (hoặc <= 0.5) -> -1
        """Construct an oracle directly from a binary indicator/label function.

        Accepts functions returning `{True, False}` or `{+1, -1}` (where `> 0` maps
        to `+1` inside `P`, and `<= 0` or `False` maps to `-1` outside `P`).
        """

        def _wrapped(x: np.ndarray) -> np.ndarray:
            # Khai báo hàm bao nội bộ chuyển đổi đầu ra của indicator_fn (bool hoặc số) về mảng float (+1.0 / -1.0 hoặc giá trị số gốc).
            # Khai báo tham số x: điểm 1D shape (s,) hoặc lô 2D shape (n, s); ví dụ có thể nhận: np.array([0.3, 0.4])
            # Ví dụ truyền vào: x = np.array([0.3, 0.4]) (với indicator_fn trả về True) -> kết quả trả về: np.array(1.0)
            val = np.asarray(indicator_fn(x))  # => val nhận: np.array(True) (hoặc np.array([True, False]) hoặc np.array(1))
            # Gọi indicator_fn(x) và chuyển kết quả thành mảng NumPy
            if val.dtype == bool:
                # Nếu hàm chỉ thị trả về kiểu boolean {True, False}
                return np.where(val, 1.0, -1.0)
                # Ánh xạ True -> 1.0 (lớn hơn 0.5 -> thuộc U) và False -> -1.0 (nhỏ hơn 0.5 -> ngoài U) rồi trả về
            return val.astype(float)
            # Nếu hàm chỉ thị trả về kiểu số (ví dụ +1 / -1 hoặc 1 / 0), ép sang kiểu float và trả về

        return cls(
            # Khởi tạo và trả về đối tượng SetInversionOracle mới dùng hàm bao _wrapped làm forward_fn
            forward_fn=_wrapped,
            # Truyền hàm bao _wrapped đã chuẩn hóa đầu ra về số thực
            target_set=BoxTargetSet([(0.5, np.inf)]),
            # Dùng tập đích [0.5, +inf) sao cho 1.0 thuộc U (nhãn +1) còn 0.0 hoặc -1.0 nằm ngoài U (nhãn -1)
            vectorized=vectorized,
            # Truyền tiếp cờ vectorized
            enable_cache=enable_cache,
            # Truyền tiếp cờ enable_cache
        )
        # Trả về đối tượng SetInversionOracle vừa tạo

    @property
    # Biến target_set thành thuộc tính chỉ đọc (truy cập dạng oracle.target_set)
    def target_set(self) -> TargetSet:
        # Khai báo thuộc tính truy cập tập đích U bên trong oracle.
        # Ví dụ truyền vào: self (với target_set = BoxTargetSet([(0.0, 1.0)]))
        # Kết quả trả về: BoxTargetSet([(0.0, 1.0)])
        return self._target_set
        # Trả về đối tượng tập đích self._target_set

    def reset_stats(self) -> None:
        # Khai báo hàm đặt lại toàn bộ bộ đếm số lần gọi, đồng hồ đo thời gian và xóa sạch bộ nhớ đệm cache.
        # Ví dụ truyền vào: self (đang có n_evaluations=500, total_eval_time=0.128, _cache có 500 mục)
        # Kết quả trả về: None (đưa n_evaluations về 0, total_eval_time về 0.0 và _cache về {})
        """Reset evaluation counter, timer, and optional memoization cache."""
        self.n_evaluations = 0  # => self.n_evaluations nhận: 0
        # Đặt lại số lần đánh giá hàm xuôi về 0
        self.total_eval_time = 0.0  # => self.total_eval_time nhận: 0.0
        # Đặt lại tổng thời gian đánh giá hàm xuôi về 0.0 giây
        self._cache.clear()
        # Xóa toàn bộ các khóa/nhãn đã lưu trong từ điển cache

    def evaluate_forward(self, X: np.ndarray) -> np.ndarray:
        # Khai báo hàm đánh giá ánh xạ xuôi F(X) cho một điểm đơn (s,) hoặc một lô (n, s), đồng thời cập nhật thống kê số lần gọi và thời gian.
        # Khai báo tham số X: điểm hoặc mảng điểm đầu vào; ví dụ có thể nhận: np.array([0.3, 0.4]) hoặc np.array([[0.3, 0.4], [1.2, 1.0]])
        # Ví dụ truyền vào: X = np.array([[0.3, 0.4], [1.2, 1.0]]) (với F(x) = x[0]**2 + x[1]**2)
        # Kết quả trả về: np.array([[0.25], [2.44]]) shape (2, 1) (hoặc np.array([0.25]) shape (1,) nếu truyền 1 điểm 1D [0.3, 0.4])
        """Evaluate the forward mapping `F(X)` for a single point `(s,)` or batch `(n, s)`."""
        X_arr = np.asarray(X, dtype=float)  # => X_arr nhận: np.array([[0.3, 0.4], [1.2, 1.0]], dtype=float64)
        # Chuyển đầu vào X về mảng NumPy kiểu số thực float
        single = X_arr.ndim == 1  # => single nhận: False (nếu X 2D shape (2, 2)) hoặc True (nếu X 1D shape (2,))
        # Ghi nhận xem đầu vào ban đầu là 1 điểm đơn 1D hay lô nhiều điểm 2D
        pts = np.atleast_2d(X_arr)  # => pts nhận: np.array([[0.3, 0.4], [1.2, 1.0]]) shape (2, 2)
        # Đảm bảo dữ liệu luôn có dạng ma trận 2D (n, s) để xử lý đồng nhất

        t0 = time.perf_counter()  # => t0 nhận: 12450.512345 (mốc thời gian bắt đầu gọi forward_fn tính bằng giây)
        # Ghi nhận thời điểm bắt đầu đánh giá hàm xuôi
        if self._vectorized:
            # Nhánh khi forward_fn hỗ trợ nhận trực tiếp cả mảng 2D pts có shape (n, s)
            raw = np.asarray(self._forward_fn(pts), dtype=float)  # => raw nhận: np.array([0.25, 2.44]) shape (2,) hoặc shape (2, t)
            # Gọi forward_fn một lần cho toàn bộ lô pts và chuyển kết quả sang mảng float
            if raw.ndim == 1:
                # Nếu hàm xuôi trả về mảng 1 chiều gồm n giá trị vô hướng (đầu ra 1D t = 1)
                out = raw.reshape(pts.shape[0], 1)  # => out nhận: np.array([[0.25], [2.44]]) shape (2, 1)
                # Đưa về ma trận cột 2D có shape (n, 1)
            else:
                # Nếu hàm xuôi đã trả về sẵn ma trận 2D (n, t)
                out = raw  # => out nhận: ma trận 2D raw có shape (n, t)
                # Giữ nguyên ma trận đầu ra 2D
        else:
            # Nhánh khi forward_fn chỉ nhận từng điểm 1D pt shape (s,) một lần
            rows = [np.atleast_1d(np.asarray(self._forward_fn(pt), dtype=float)) for pt in pts]  # => rows nhận: [np.array([0.25]), np.array([2.44])]
            # Gọi forward_fn lần lượt trên từng điểm pt và chuẩn hóa mỗi đầu ra thành mảng ít nhất 1D
            out = np.vstack(rows)  # => out nhận: np.array([[0.25], [2.44]]) shape (2, 1)
            # Xếp chồng dọc danh sách đầu ra từng điểm thành ma trận 2D (n, t)
        self.total_eval_time += time.perf_counter() - t0  # => self.total_eval_time nhận: 0.00018 (cộng dồn thời gian vừa chạy)
        # Cộng dồn thời gian chạy hàm xuôi của lượt này vào tổng self.total_eval_time
        self.n_evaluations += pts.shape[0]  # => self.n_evaluations nhận: 2 (cộng thêm số điểm n vừa đánh giá)
        # Tăng bộ đếm số lần đánh giá hàm xuôi lên bằng số điểm pts.shape[0]
        return out[0] if single else out
        # Trả về mảng đầu ra 1D của điểm duy nhất nếu đầu vào là 1 điểm, ngược lại trả về ma trận 2D out

    def __call__(self, X: np.ndarray) -> Union[int, np.ndarray]:
        # Khai báo toán tử gọi hàm oracle(X) thực thi Phương trình (1): trả về +1 nếu F(x) thuộc U và -1 nếu F(x) không thuộc U.
        # Khai báo tham số X: 1 điểm (s,) hoặc lô điểm (n, s); ví dụ có thể nhận: np.array([0.3, 0.4]) hoặc np.array([[0.3, 0.4], [1.2, 1.0]])
        # Ví dụ truyền vào: X = np.array([[0.3, 0.4], [1.2, 1.0]]) (với F(x)=x0^2+x1^2, U=(0.0, 1.0)) -> trả về np.array([1, -1])
        # Ví dụ truyền vào: X = np.array([0.3, 0.4]) -> trả về 1 (kiểu int)
        """Evaluate Equation (1): `phi(x) = +1` if `F(x) in U` else `-1`."""
        X_arr = np.asarray(X, dtype=float)  # => X_arr nhận: np.array([[0.3, 0.4], [1.2, 1.0]], dtype=float64)
        # Chuyển đầu vào X về mảng NumPy kiểu float
        single = X_arr.ndim == 1  # => single nhận: False (với X 2D) hoặc True (với X 1D)
        # Đánh dấu đầu vào là điểm đơn hay lô nhiều điểm
        pts = np.atleast_2d(X_arr)  # => pts nhận: np.array([[0.3, 0.4], [1.2, 1.0]]) shape (2, 2)
        # Chuẩn hóa về mảng 2D shape (n, s)

        if not self._enable_cache:
            # Nhánh nhanh khi không bật cache: đánh giá trực tiếp toàn bộ lô pts
            Y = self.evaluate_forward(pts)  # => Y nhận: np.array([[0.25], [2.44]]) shape (2, 1)
            # Tính đầu ra hàm xuôi F(x) cho toàn bộ các điểm trong pts
            inside = np.atleast_1d(self._target_set.contains(Y))  # => inside nhận: np.array([True, False]) shape (2,)
            # Kiểm tra từng đầu ra trong Y có nằm trong tập đích U không và đảm bảo là mảng 1D
            labels = np.where(inside, 1, -1).astype(int)  # => labels nhận: np.array([1, -1], dtype=int64)
            # Chuyển True -> +1 (thuộc tập nghịch ảnh P) và False -> -1 (ngoài P) rồi ép kiểu int
            return int(labels[0]) if single else labels
            # Trả về số nguyên int đơn nếu đầu vào là 1 điểm, ngược lại trả về mảng nhãn 1D

        labels = np.empty(pts.shape[0], dtype=int)  # => labels nhận: mảng int chưa khởi tạo có shape (2,) để điền dần nhãn
        # Cấp phát mảng kết quả labels có độ dài bằng số điểm trong pts (nhánh khi _enable_cache=True)
        miss_indices = []  # => miss_indices nhận: []
        # Khởi tạo danh sách lưu vị trí (chỉ số) các điểm chưa có trong cache (cache miss)
        miss_keys = []  # => miss_keys nhận: []
        # Khởi tạo danh sách lưu khóa bytes tương ứng của các điểm chưa có trong cache
        for idx, pt in enumerate(pts):  # => idx nhận lần lượt: 0, 1; pt nhận lần lượt: np.array([0.3, 0.4]), np.array([1.2, 1.0])
            # Duyệt từng điểm trong lô pts để kiểm tra xem đã từng đánh giá trước đó chưa
            key = np.round(pt, self._cache_decimals).tobytes()  # => key nhận: chuỗi 16 bytes biểu diễn tọa độ pt đã làm tròn 12 chữ số thập phân
            # Tạo khóa tra cứu bất biến dạng bytes bằng cách làm tròn tọa độ pt tới _cache_decimals chữ số thập phân
            if key in self._cache:
                # Nếu điểm này đã có sẵn nhãn trong cache (cache hit)
                labels[idx] = self._cache[key]  # => labels[idx] nhận: 1 (hoặc -1 lấy trực tiếp từ bộ nhớ đệm, không cần gọi lại F)
                # Lấy nhãn đã lưu gán vào vị trí idx mà không tốn lượt gọi forward_fn
            else:
                # Nếu điểm này chưa từng xuất hiện trong cache (cache miss)
                miss_indices.append(idx)
                # Ghi nhận chỉ số idx vào danh sách cần đánh giá mới
                miss_keys.append(key)
                # Ghi nhận khóa bytes tương ứng để lưu vào cache sau khi có nhãn

        if miss_indices:
            # Nếu có ít nhất một điểm chưa có trong cache thì chỉ gọi forward_fn cho các điểm đó
            miss_pts = pts[miss_indices]  # => miss_pts nhận: mảng các điểm bị cache miss, ví dụ np.array([[0.3, 0.4], [1.2, 1.0]])
            # Trích xuất các điểm chưa có nhãn trong cache
            Y_miss = self.evaluate_forward(miss_pts)  # => Y_miss nhận: np.array([[0.25], [2.44]]) shape (len(miss_indices), 1)
            # Gọi hàm xuôi F(x) chỉ trên nhóm điểm miss_pts
            inside_miss = np.atleast_1d(self._target_set.contains(Y_miss))  # => inside_miss nhận: np.array([True, False])
            # Kiểm tra đầu ra Y_miss nào thuộc tập đích U
            miss_labels = np.where(inside_miss, 1, -1).astype(int)  # => miss_labels nhận: np.array([1, -1], dtype=int64)
            # Chuyển kết quả kiểm tra sang nhãn {-1, +1} kiểu số nguyên
            for idx, key, lbl in zip(miss_indices, miss_keys, miss_labels):  # => (idx, key, lbl) nhận lần lượt: (0, b'...', 1), (1, b'...', -1)
                # Duyệt đồng bộ từng chỉ số, khóa cache và nhãn vừa tính được
                self._cache[key] = int(lbl)  # => self._cache[key] nhận: 1 (hoặc -1, lưu vào bộ nhớ đệm cho lần gọi sau)
                # Lưu nhãn vào từ điển cache ứng với khóa key
                labels[idx] = int(lbl)  # => labels[idx] nhận: 1 (hoặc -1)
                # Điền nhãn vừa tính vào đúng vị trí idx trong mảng kết quả labels

        return int(labels[0]) if single else labels
        # Trả về số nguyên int đơn nếu đầu vào là 1 điểm, ngược lại trả về mảng nhãn 1D labels
