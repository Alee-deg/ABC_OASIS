"""SVM decision manifold psi_n(x) = 0 and Lemma 2.1 adaptive gamma calibration.

Responsibility:
    Implements Equations (2)-(4) and the calibration step of Algorithm 2.1:
    - Solves the dual Support Vector Machine problem for {x_i, y_i}_{i=1}^n
    - Automatically calibrates kernel parameter `gamma` starting from small values
      and increasing until empirical training error vanishes (Lemma 2.1)
    - Evaluates the decision function `psi_n(x)` and its exact analytical spatial
      gradient `grad psi_n(x)` for fast prediction and SQP manifold projection.
"""

from __future__ import annotations
# Bật tính năng trì hoãn đánh giá type annotations để có thể tham chiếu kiểu lớp chưa định nghĩa xong

from typing import List, Optional, Tuple
# Nhập các kiểu gợi ý (type hints) cho danh sách, giá trị tùy chọn và tuple trả về
import warnings
# Nhập module warnings chuẩn của Python để tạm thời ẩn cảnh báo ConvergenceWarning từ scikit-learn SVC

import numpy as np
# Nhập thư viện NumPy để tính toán ma trận, tích vô hướng và xử lý mảng mẫu
from sklearn.exceptions import ConvergenceWarning
# Nhập lớp cảnh báo ConvergenceWarning của scikit-learn khi bộ giải SMO chưa hội tụ tuyệt đối trong svm_max_iter
from sklearn.svm import SVC
# Nhập bộ phân loại Support Vector Classifier (SVC) của scikit-learn để giải bài toán đối ngẫu SVM

from .config import KernelConfig
# Nhập lớp cấu hình KernelConfig chứa các tham số hiệu chuẩn gamma và tham số SVM
from .domain import StateSpace
# Nhập lớp không gian trạng thái StateSpace để chuẩn hóa tọa độ vật lý Omega <-> [-1, 1]^s
from .kernels import BaseKernel, build_kernel
# Nhập lớp trừu tượng BaseKernel và hàm factory build_kernel để khởi tạo hàm nhân và tính đạo hàm giải tích


class SVMManifoldClassifier:
    # Khai báo lớp bộ phân loại SVM biểu diễn đa tạp phân tách biên psi_n(x) = 0 của tập nghịch ảnh P
    """Support Vector Machine classifier representing the separating manifold psi_n(x) = 0."""

    def __init__(
        # Khai báo hàm khởi tạo bộ phân loại SVMManifoldClassifier
        self,
        # Tham số self tham chiếu tới đối tượng SVMManifoldClassifier đang được khởi tạo
        config: Optional[KernelConfig] = None,
        # Khai báo tham số cấu hình kernel (mặc định None -> dùng KernelConfig()); ví dụ có thể nhận: KernelConfig(kernel_type="grbf", gamma_min=0.5)
        domain: Optional[StateSpace] = None,
        # Khai báo tham số không gian miền Omega tùy chọn để chuẩn hóa tọa độ; ví dụ có thể nhận: BoxDomain([[-2.0, 2.0], [-2.0, 2.0]]) hoặc None
        normalize_domain: bool = True,
        # Khai báo cờ bật/tắt chuẩn hóa tọa độ về [-1, 1]^s (mặc định True); ví dụ có thể nhận: True hoặc False
    ) -> None:
        # Ví dụ truyền vào: config=KernelConfig(), domain=BoxDomain([[-2, 2], [-2, 2]]), normalize_domain=True
        # Kết quả trả về: None (khởi tạo cấu hình và các thuộc tính hậu-huấn-luyện gamma_, svc_, support_vectors_... về None)
        self.config = config or KernelConfig()  # => self.config nhận: config đã truyền (hoặc KernelConfig(kernel_type='grbf', gamma_min=0.5, ...) nếu config là None)
        # Lưu cấu hình kernel, dùng cấu hình mặc định KernelConfig() nếu người dùng không truyền
        self.domain = domain  # => self.domain nhận: BoxDomain([[-2.0, 2.0], [-2.0, 2.0]]) (hoặc None)
        # Lưu không gian trạng thái Omega để phục vụ phép biến đổi tọa độ chuẩn hóa
        self.normalize_domain = bool(normalize_domain and domain is not None)  # => self.normalize_domain nhận: True (chỉ True khi cả normalize_domain=True và domain khác None)
        # Xác định trạng thái thực tế có chuẩn hóa miền hay không (không thể chuẩn hóa nếu thiếu domain)

        self.gamma_: Optional[float] = None  # => self.gamma_ nhận: None
        # Khai báo thuộc tính lưu giá trị gamma đã hiệu chuẩn sau fit(); ví dụ sau khi fit có thể nhận: 1.125
        self.empirical_error_: Optional[float] = None  # => self.empirical_error_ nhận: None
        # Khai báo thuộc tính lưu sai số phân loại thực nghiệm trên tập huấn luyện sau fit(); ví dụ sau khi fit có thể nhận: 0.0
        self.kernel_: Optional[BaseKernel] = None  # => self.kernel_ nhận: None
        # Khai báo thuộc tính lưu đối tượng hàm nhân ứng với gamma tối ưu; ví dụ sau khi fit có thể nhận: GRBFKernel(gamma=1.125)
        self.svc_: Optional[SVC] = None  # => self.svc_ nhận: None
        # Khai báo thuộc tính lưu mô hình scikit-learn SVC đã huấn luyện tốt nhất; ví dụ sau khi fit có thể nhận: SVC(C=1e5, gamma=1.125)
        self.support_vectors_: Optional[np.ndarray] = None  # stored in working coordinates  # => self.support_vectors_ nhận: None
        # Khai báo thuộc tính lưu ma trận các vector hỗ trợ s_j (trong tọa độ làm việc); ví dụ sau khi fit có thể nhận: np.ndarray shape (38, 2)
        self.dual_coef_: Optional[np.ndarray] = None        # alpha_j = y_j * beta_j, shape (m,)  # => self.dual_coef_ nhận: None
        # Khai báo thuộc tính lưu vector hệ số đối ngẫu alpha_j = y_j * beta_j có shape (m,); ví dụ sau khi fit có thể nhận: np.ndarray shape (38,)
        self.intercept_: float = 0.0  # => self.intercept_ nhận: 0.0
        # Khai báo thuộc tính lưu hệ số chặn (bias) b trong psi_n(x) = b + sum alpha_j K(s_j, x); ví dụ sau khi fit có thể nhận: -0.42

    def _to_working(self, X: np.ndarray) -> np.ndarray:
        # Khai báo hàm nội bộ chuyển tọa độ vật lý X sang tọa độ làm việc Z (chuẩn hóa về [-1, 1]^s nếu normalize_domain=True, ngược lại giữ nguyên).
        # Khai báo tham số X: điểm 1D shape (s,) hoặc lô 2D shape (n, s); ví dụ có thể nhận: np.array([[2.0, -2.0], [0.0, 1.0]])
        # Ví dụ truyền vào: X = np.array([[2.0, -2.0], [0.0, 1.0]]) (trên BoxDomain([[-2, 2], [-2, 2]]), normalize_domain=True)
        # Kết quả trả về: np.array([[1.0, -1.0], [0.0, 0.5]])
        X_arr = np.asarray(X, dtype=float)  # => X_arr nhận: np.array([[2.0, -2.0], [0.0, 1.0]], dtype=float64)
        # Chuyển đầu vào X về mảng NumPy kiểu số thực float
        if self.normalize_domain and self.domain is not None:
            # Nếu chế độ chuẩn hóa miền được bật và có sẵn đối tượng domain
            return self.domain.to_normalized(X_arr)
            # Ánh xạ X_arr từ Omega sang [-1, 1]^s và trả về
        return X_arr
        # Nếu không chuẩn hóa thì trả về nguyên tọa độ vật lý X_arr

    def _candidate_gammas(self) -> List[float]:
        # Khai báo hàm nội bộ sinh danh sách các giá trị gamma ứng viên tăng dần để quét hiệu chuẩn theo Bổ đề 2.1.
        # Ví dụ truyền vào: self (với gamma_candidates=None, gamma_min=0.5, gamma_max=25.0, gamma_multiplier=1.5)
        # Kết quả trả về: [0.5, 0.75, 1.125, 1.6875, 2.53125, 3.796875, 5.6953125, 8.54296875, 12.814453125, 19.2216796875, 25.0]
        if self.config.gamma_candidates is not None:
            # Nếu người dùng tự cung cấp danh sách ứng viên cố định gamma_candidates
            return sorted(float(g) for g in self.config.gamma_candidates)
            # Ép sang float, sắp xếp tăng dần (từ mượt rộng tới sắc nét) rồi trả về

        gammas: List[float] = []  # => gammas nhận: []
        # Khai báo danh sách rỗng để tích lũy lưới gamma theo cấp số nhân; ví dụ cuối cùng: [0.5, 0.75, 1.125, ..., 25.0]
        g = self.config.gamma_min  # => g nhận: 0.5
        # Bắt đầu quét từ giá trị nhỏ nhất gamma_min (biên phân tách mượt nhất)
        while g <= self.config.gamma_max * (1.0 + 1e-12):
            # Lặp chừng nào g chưa vượt quá ngưỡng trên gamma_max (có dung sai 1e-12 tránh sai số dấu phẩy động)
            gammas.append(float(g))
            # Thêm ứng viên g hiện tại vào danh sách gammas
            g *= self.config.gamma_multiplier  # => g nhận lần lượt: 0.75, 1.125, 1.6875, ... (nhân 1.5 sau mỗi bước)
            # Nhân g với hệ số bước nhảy gamma_multiplier để chuẩn bị ứng viên kế tiếp
        if not gammas or gammas[-1] < self.config.gamma_max:
            # Nếu phần tử cuối cùng chưa chạm tới đúng gamma_max (ví dụ mới tới 19.22 < 25.0)
            gammas.append(float(self.config.gamma_max))
            # Bổ sung thêm mốc biên trên gamma_max vào cuối danh sách
        return gammas
        # Trả về danh sách các giá trị gamma ứng viên tăng dần

    def _fit_single_gamma(
        # Khai báo hàm nội bộ huấn luyện một mô hình SVC ở một giá trị gamma cụ thể và đo sai số thực nghiệm trên tập huấn luyện
        self, Z: np.ndarray, y: np.ndarray, gamma: float
        # Khai báo tham số: Z (tọa độ làm việc shape (n, s), ví dụ (100, 2)), y (nhãn {-1, +1} shape (n,)), gamma (ví dụ 1.125)
    ) -> Tuple[SVC, BaseKernel, float]:
        # Ví dụ truyền vào: Z = array shape (100, 2), y = array shape (100,), gamma = 1.125
        # Kết quả trả về: (svc = SVC(C=1e5, kernel='rbf', gamma=1.125), kernel = GRBFKernel(gamma=1.125), err = 0.0)
        """Fit SVC at a specific `gamma` and return `(svc, kernel, empirical_error)`."""
        kernel = build_kernel(self.config, gamma=gamma)  # => kernel nhận: GRBFKernel(gamma=1.125) (hoặc kernel tương ứng config.kernel_type)
        # Khởi tạo đối tượng BaseKernel tương ứng với gamma để tính ma trận Gram hoặc tính gradient giải tích sau này
        with warnings.catch_warnings():
            # Mở ngữ cảnh quản lý cảnh báo để lọc cục bộ mà không ảnh hưởng toàn chương trình
            warnings.simplefilter("ignore", ConvergenceWarning)
            # Bỏ qua cảnh báo ConvergenceWarning khi thử các giá trị gamma nhỏ chưa tách hoàn toàn hai lớp
            if self.config.kernel_type == "grbf":
                # Nhánh tối ưu tốc độ: với GRBF dùng trực tiếp kernel="rbf" viết bằng C/C++ (LIBSVM) bên trong scikit-learn
                svc = SVC(
                    # Khởi tạo đối tượng SVC của scikit-learn với kernel RBF tích hợp
                    C=self.config.C,
                    # Truyền hằng số phạt C lớn (ví dụ 1e5) để ưu tiên phân tách đúng mọi điểm (hard-margin)
                    kernel="rbf",
                    # Chọn hàm nhân Gaussian RBF sẵn có của LIBSVM
                    gamma=gamma,
                    # Truyền giá trị gamma ứng viên hiện tại (ví dụ 1.125)
                    max_iter=self.config.svm_max_iter,
                    # Giới hạn số vòng lặp SMO tối đa (ví dụ 20000)
                )  # => svc nhận: SVC(C=100000.0, kernel='rbf', gamma=1.125, max_iter=20000)
                # Hoàn tất khởi tạo mô hình SVC cho kernel GRBF
                svc.fit(Z, y)
                # Giải bài toán tối ưu đối ngẫu SVM trên tập huấn luyện (Z, y)
                preds = svc.predict(Z)  # => preds nhận: np.array([-1, 1, -1, ...]) shape (100,)
                # Dự đoán lại nhãn trên chính tập huấn luyện Z để đo sai số thực nghiệm
            elif self.config.kernel_type == "poly":
                # Nhánh tối ưu tốc độ: với đa thức dùng trực tiếp kernel="poly" của LIBSVM
                svc = SVC(
                    # Khởi tạo đối tượng SVC với kernel đa thức tích hợp
                    C=self.config.C,
                    # Truyền hệ số phạt C
                    kernel="poly",
                    # Chọn hàm nhân đa thức
                    gamma=gamma,
                    # Truyền hệ số gamma
                    degree=self.config.degree,
                    # Truyền bậc đa thức d (ví dụ 3)
                    coef0=self.config.coef0,
                    # Truyền hằng số tự do coef0 (ví dụ 1.0)
                    max_iter=self.config.svm_max_iter,
                    # Giới hạn số vòng lặp SMO tối đa
                )  # => svc nhận: SVC(C=100000.0, kernel='poly', gamma=1.125, degree=3, coef0=1.0, max_iter=20000)
                # Hoàn tất khởi tạo mô hình SVC cho kernel đa thức
                svc.fit(Z, y)
                # Huấn luyện SVC trên (Z, y)
                preds = svc.predict(Z)  # => preds nhận: np.array([-1, 1, -1, ...]) shape (100,)
                # Dự đoán nhãn trên tập huấn luyện Z
            else:
                # Nhánh tổng quát cho Matérn 3/2, Matérn 5/2, Laplacian hoặc CustomKernel: tự tính ma trận Gram rồi truyền vào SVC
                gram = kernel(Z, Z)  # => gram nhận: ma trận đối xứng K(Z, Z) shape (100, 100) với đường chéo bằng 1.0
                # Tính ma trận Gram K(z_i, z_j) kích thước (n, n) bằng đối tượng BaseKernel
                svc = SVC(
                    # Khởi tạo SVC ở chế độ nhận ma trận Gram tính sẵn ("precomputed")
                    C=self.config.C,
                    # Truyền hệ số phạt C
                    kernel="precomputed",
                    # Báo cho SVC biết đầu vào của fit/predict là ma trận Gram thay vì ma trận đặc trưng
                    max_iter=self.config.svm_max_iter,
                    # Giới hạn số vòng lặp tối đa
                )  # => svc nhận: SVC(C=100000.0, kernel='precomputed', max_iter=20000)
                # Hoàn tất khởi tạo SVC chế độ precomputed
                svc.fit(gram, y)
                # Huấn luyện SVC trên ma trận Gram và vector nhãn y
                preds = svc.predict(gram)  # => preds nhận: np.array([-1, 1, -1, ...]) shape (100,)
                # Dự đoán lại nhãn trên tập huấn luyện bằng ma trận Gram

        err = float(np.mean(preds != y))  # => err nhận: 0.0 (nếu dự đoán đúng 100/100 điểm) hoặc 0.03 (nếu sai 3/100 điểm)
        # Tính tỷ lệ phân loại sai thực nghiệm (empirical error) trong đoạn [0.0, 1.0]
        return svc, kernel, err
        # Trả về bộ ba (mô hình svc, đối tượng kernel, sai số thực nghiệm err)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMManifoldClassifier":
        # Khai báo phương thức huấn luyện chính: tự động hiệu chuẩn gamma (Bổ đề 2.1) để đạt sai số thực nghiệm <= tol_empirical_error và trích xuất tham số đa tạp psi_n.
        # Khai báo tham số: X (ma trận tọa độ vật lý shape (n, s), ví dụ (100, 2)), y (mảng nhãn {-1, +1} shape (n,), ví dụ (100,))
        # Ví dụ truyền vào: X = array shape (100, 2), y = array([-1, 1, ...]) shape (100,)
        # Kết quả trả về: self (đối tượng SVMManifoldClassifier đã được gán gamma_=1.125, empirical_error_=0.0, support_vectors_ shape (38, 2), dual_coef_ shape (38,), intercept_=-0.42)
        """Calibrate `gamma` and fit `beta_SVM` to minimize empirical error on `(X, y)`."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))  # => X_arr nhận: np.ndarray shape (100, 2), dtype=float64
        # Chuẩn hóa X về mảng 2D kiểu float
        y_arr = np.asarray(y, dtype=int).ravel()  # => y_arr nhận: np.array([-1, 1, ...]) shape (100,), dtype=int64
        # Chuyển y về mảng 1D kiểu số nguyên int
        if X_arr.shape[0] != y_arr.shape[0]:
            # Kiểm tra số lượng điểm mẫu trong X phải bằng số lượng nhãn trong y
            raise ValueError("X and y must have the same number of samples.")
            # Ném lỗi ValueError nếu số hàng X không khớp độ dài y
        unique_labels = np.unique(y_arr)  # => unique_labels nhận: np.array([-1, 1])
        # Lấy tập hợp các giá trị nhãn duy nhất xuất hiện trong y_arr
        if not np.array_equal(np.sort(unique_labels), np.array([-1, 1])):
            # Kiểm tra tập nhãn bắt buộc phải gồm đúng hai lớp -1 và +1 (không thiếu lớp và không chứa nhãn lạ)
            raise ValueError(
                # Ném lỗi ValueError nếu thiếu một trong hai lớp hoặc dùng nhãn khác {-1, +1}
                f"Both classes -1 and +1 must be present in y; got {unique_labels.tolist()}."
                # In ra danh sách các nhãn thực tế nhận được để dễ gỡ lỗi
            )
            # Kết thúc lệnh ném ValueError

        Z = self._to_working(X_arr)  # => Z nhận: np.ndarray shape (100, 2) nằm trong [-1, 1]^2 (nếu normalize_domain=True)
        # Chuyển toàn bộ tập điểm huấn luyện sang tọa độ làm việc Z
        all_gammas = self._candidate_gammas()  # => all_gammas nhận: [0.5, 0.75, 1.125, 1.6875, ..., 25.0]
        # Sinh đầy đủ danh sách các mốc gamma ứng viên từ nhỏ tới lớn

        if self.config.warm_start_gamma and self.gamma_ is not None:
            # Nếu bật chế độ warm_start_gamma và mô hình từng được fit trước đó (đã có self.gamma_)
            lower_threshold = max(
                # Tính mốc gamma thấp nhất để bắt đầu quét lại (lùi 1 bước so với gamma_ cũ nhưng không nhỏ hơn gamma_min)
                self.config.gamma_min, self.gamma_ / self.config.gamma_multiplier
                # Ví dụ: với gamma_=1.125, multiplier=1.5 -> max(0.5, 0.75) = 0.75
            )  # => lower_threshold nhận: 0.75
            # Lưu ngưỡng dưới của vùng tìm kiếm ấm vào lower_threshold
            search_gammas = [g for g in all_gammas if g >= lower_threshold - 1e-12]  # => search_gammas nhận: [0.75, 1.125, 1.6875, ..., 25.0]
            # Lọc danh sách ứng viên chỉ giữ các mốc từ lower_threshold trở lên để bỏ qua các gamma quá nhỏ
            if not search_gammas:
                # Phòng hờ trường hợp danh sách sau lọc bị rỗng
                search_gammas = all_gammas  # => search_gammas nhận: [0.5, 0.75, ..., 25.0]
                # Quay lại dùng toàn bộ danh sách all_gammas
        else:
            # Nếu không bật warm-start hoặc đây là lần fit đầu tiên
            search_gammas = all_gammas  # => search_gammas nhận: [0.5, 0.75, 1.125, ..., 25.0]
            # Quét toàn bộ danh sách ứng viên từ gamma nhỏ nhất

        best_svc: Optional[SVC] = None  # => best_svc nhận: None
        # Khai báo biến lưu mô hình SVC có sai số thấp nhất tìm được cho đến hiện tại; ví dụ cuối cùng: SVC(gamma=1.125)
        best_kernel: Optional[BaseKernel] = None  # => best_kernel nhận: None
        # Khai báo biến lưu đối tượng BaseKernel tốt nhất tương ứng; ví dụ cuối cùng: GRBFKernel(gamma=1.125)
        best_gamma: float = search_gammas[0]  # => best_gamma nhận: 0.5
        # Khai báo biến lưu giá trị gamma tốt nhất (khởi tạo bằng phần tử đầu tiên của search_gammas)
        best_err: float = 1.0  # => best_err nhận: 1.0
        # Khai báo biến lưu sai số thực nghiệm nhỏ nhất hiện có (khởi tạo bằng mức tệ nhất 1.0 = 100% sai)
        prev_fail_gamma: Optional[float] = None  # => prev_fail_gamma nhận: None
        # Khai báo biến lưu giá trị gamma thất bại gần nhất (err > tol) để làm cận dưới nếu bật refine_gamma; ví dụ: 0.75

        for gamma in search_gammas:  # => gamma nhận lần lượt: 0.5, 0.75, 1.125 (dừng ngay khi err <= tol_empirical_error)
            # Duyệt tăng dần từng mốc gamma để tìm giá trị NHỎ NHẤT (biên mượt nhất) phân tách đúng dữ liệu
            svc, kernel, err = self._fit_single_gamma(Z, y_arr, gamma)  # => svc nhận: SVC(...); kernel nhận: GRBFKernel(gamma); err nhận: 0.04 rồi 0.01 rồi 0.0
            # Huấn luyện SVC tại ứng viên gamma hiện tại và thu về sai số thực nghiệm err
            if err < best_err or best_svc is None:
                # Nếu ứng viên này cho sai số thực nghiệm tốt hơn kỷ lục cũ (hoặc là lần thử đầu tiên)
                best_err = err  # => best_err nhận: 0.04 -> 0.01 -> 0.0
                # Cập nhật sai số tốt nhất
                best_gamma = gamma  # => best_gamma nhận: 0.5 -> 0.75 -> 1.125
                # Cập nhật gamma tốt nhất
                best_svc = svc  # => best_svc nhận: mô hình SVC mới vừa huấn luyện
                # Cập nhật mô hình SVC tốt nhất
                best_kernel = kernel  # => best_kernel nhận: GRBFKernel(gamma=1.125)
                # Cập nhật đối tượng kernel tốt nhất

            if err <= self.config.tol_empirical_error:
                # Nếu đã đạt tiêu chí dừng (sai số thực nghiệm <= tol_empirical_error, mặc định 0.0)
                # Optional log-space binary refinement for the tightest separating gamma
                if self.config.refine_gamma and prev_fail_gamma is not None:
                    # Nếu bật tinh chỉnh mịn refine_gamma và có tồn tại mốc thất bại liền trước prev_fail_gamma
                    low_g = prev_fail_gamma  # => low_g nhận: 0.75 (cận dưới vẫn còn lỗi)
                    # Đặt cận dưới tìm kiếm nhị phân bằng mốc thất bại gần nhất
                    high_g = gamma  # => high_g nhận: 1.125 (cận trên đã hết lỗi)
                    # Đặt cận trên tìm kiếm nhị phân bằng mốc vừa thành công
                    for _ in range(self.config.refine_steps):  # => _ nhận lần lượt: 0, 1, 2, 3, 4 (với refine_steps = 5)
                        # Chia đôi đoạn [low_g, high_g] trong thang log (trung bình nhân) để tìm gamma mượt hơn nữa mà vẫn có err <= tol
                        mid_g = float(np.sqrt(low_g * high_g))  # => mid_g nhận: 0.91856 (sqrt(0.75 * 1.125))
                        # Tính trung bình nhân giữa low_g và high_g
                        mid_svc, mid_kernel, mid_err = self._fit_single_gamma(Z, y_arr, mid_g)  # => mid_svc nhận: SVC(...); mid_kernel nhận: GRBFKernel(0.9186); mid_err nhận: 0.0
                        # Thử huấn luyện SVM tại điểm giữa mid_g
                        if mid_err <= self.config.tol_empirical_error:
                            # Nếu mid_g vẫn đạt sai số <= tol, thu hẹp cận trên xuống mid_g và cập nhật nghiệm tốt nhất
                            high_g = mid_g  # => high_g nhận: 0.91856
                            # Hạ cận trên xuống mid_g
                            best_gamma = mid_g  # => best_gamma nhận: 0.91856
                            # Cập nhật gamma mượt hơn
                            best_svc = mid_svc  # => best_svc nhận: mid_svc
                            # Cập nhật mô hình SVC tương ứng
                            best_kernel = mid_kernel  # => best_kernel nhận: mid_kernel
                            # Cập nhật đối tượng kernel tương ứng
                            best_err = mid_err  # => best_err nhận: 0.0
                            # Cập nhật sai số thực nghiệm tương ứng
                        else:
                            # Nếu mid_g vẫn còn lỗi phân loại, nâng cận dưới lên mid_g
                            low_g = mid_g  # => low_g nhận: 0.91856
                            # Đẩy cận dưới lên mid_g
                break
                # Dừng vòng lặp quét gamma vì đã tìm được gamma nhỏ nhất thỏa điều kiện Bổ đề 2.1
            prev_fail_gamma = gamma  # => prev_fail_gamma nhận: 0.5 rồi 0.75
            # Ghi nhớ mốc gamma vừa thất bại để phục vụ refine_gamma ở vòng kế tiếp

        assert best_svc is not None and best_kernel is not None
        # Khẳng định chắc chắn đã tìm được ít nhất một mô hình best_svc và best_kernel hợp lệ
        self.svc_ = best_svc  # => self.svc_ nhận: SVC(C=100000.0, kernel='rbf', gamma=1.125)
        # Lưu mô hình scikit-learn SVC tốt nhất vào thuộc tính self.svc_
        self.kernel_ = best_kernel  # => self.kernel_ nhận: GRBFKernel(gamma=1.125)
        # Lưu đối tượng hàm nhân tốt nhất vào self.kernel_
        self.gamma_ = best_gamma  # => self.gamma_ nhận: 1.125
        # Lưu giá trị gamma đã hiệu chuẩn vào self.gamma_
        self.empirical_error_ = best_err  # => self.empirical_error_ nhận: 0.0
        # Lưu sai số thực nghiệm đạt được vào self.empirical_error_
        self.intercept_ = float(best_svc.intercept_[0])  # => self.intercept_ nhận: -0.42 (hệ số chặn b của siêu phẳng đối ngẫu)
        # Trích xuất hằng số bias b (scalar) từ mảng intercept_ của scikit-learn SVC
        self.dual_coef_ = best_svc.dual_coef_[0].astype(float)  # => self.dual_coef_ nhận: np.ndarray shape (38,) chứa alpha_j = y_j * beta_j
        # Trích xuất vector trọng số đối ngẫu alpha_j = y_j * beta_j cho m vector hỗ trợ
        if self.config.kernel_type in ("grbf", "poly"):
            # Với kernel tích hợp của LIBSVM, scikit-learn lưu trực tiếp tọa độ các vector hỗ trợ trong thuộc tính support_vectors_
            self.support_vectors_ = best_svc.support_vectors_.astype(float)  # => self.support_vectors_ nhận: np.ndarray shape (38, 2) trong tọa độ làm việc Z
            # Lưu ma trận các vector hỗ trợ dạng float
        else:
            # Với kernel="precomputed", SVC không lưu tọa độ gốc mà chỉ lưu chỉ số hàng support_
            self.support_vectors_ = Z[best_svc.support_].astype(float)  # => self.support_vectors_ nhận: np.ndarray shape (38, 2) trích từ Z theo chỉ số support_
            # Trích trực tiếp các hàng tương ứng từ Z dựa trên chỉ số best_svc.support_

        return self
        # Trả về chính đối tượng self (theo quy ước estimator của scikit-learn để có thể gọi nối chuỗi .fit(X, y).predict(X_test))

    def _check_fitted(self) -> None:
        # Khai báo hàm nội bộ kiểm tra xem bộ phân loại đã được huấn luyện (gọi fit) chưa trước khi dự đoán hoặc tính gradient.
        # Ví dụ truyền vào: self (đã gọi fit -> trả về None; chưa gọi fit -> ném RuntimeError)
        if (
            # Mở điều kiện kiểm tra các thuộc tính cốt lõi bắt buộc phải khác None sau khi fit
            self.kernel_ is None
            # Kiểm tra đối tượng kernel_ đã được khởi tạo chưa
            or self.support_vectors_ is None
            # Kiểm tra ma trận vector hỗ trợ đã tồn tại chưa
            or self.dual_coef_ is None
            # Kiểm tra vector hệ số đối ngẫu đã tồn tại chưa
        ):
            # Nếu thiếu bất kỳ thành phần nào nghĩa là mô hình chưa được fit
            raise RuntimeError("SVMManifoldClassifier must be fitted before calling predict.")
            # Ném ngoại lệ RuntimeError báo người dùng phải gọi fit() trước

    def decision_function(self, X: np.ndarray, normalized_input: bool = False) -> np.ndarray:
        # Khai báo hàm tính giá trị hàm quyết định Phương trình (2): psi_n(x) = b + sum_j alpha_j * K(s_j, x).
        # Khai báo tham số: X (1 điểm shape (s,) hoặc lô shape (n, s), ví dụ [[0.0, 0.0], [1.6, 1.6]]), normalized_input (True nếu X đã nằm sẵn trong [-1, 1]^s; mặc định False)
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.6, 1.6]]), normalized_input = False -> trả về np.array([1.25, -1.84])
        # Ví dụ truyền vào: X = np.array([0.0, 0.0]), normalized_input = False -> trả về 1.25 (kiểu float đơn)
        """Evaluate Equation (2): `psi_n(x) = b + sum_k beta_k y_k K(x_k, x)`."""
        self._check_fitted()
        # Xác nhận mô hình đã được huấn luyện trước khi tính psi_n(x)
        X_arr = np.asarray(X, dtype=float)  # => X_arr nhận: np.array([[0.0, 0.0], [1.6, 1.6]], dtype=float64)
        # Chuyển đầu vào X về mảng NumPy kiểu float
        single = X_arr.ndim == 1  # => single nhận: False (với X 2D) hoặc True (với X 1D)
        # Ghi nhận xem đầu vào là một điểm đơn 1D hay lô nhiều điểm 2D
        pts = np.atleast_2d(X_arr)  # => pts nhận: np.array([[0.0, 0.0], [1.6, 1.6]]) shape (2, 2)
        # Đưa đầu vào về ma trận 2D có shape (n, s)
        Z = pts if normalized_input else self._to_working(pts)  # => Z nhận: np.array([[0.0, 0.0], [0.8, 0.8]]) shape (2, 2)
        # Nếu normalized_input=True thì dùng thẳng pts, ngược lại chuyển từ tọa độ vật lý sang tọa độ làm việc Z

        K_mat = self.kernel_(self.support_vectors_, Z)  # type: ignore[misc]  # => K_mat nhận: np.ndarray shape (38, 2) chứa K(s_j, z_i)
        # Tính ma trận kernel giữa m vector hỗ trợ và n điểm truy vấn Z
        psi = self.intercept_ + (self.dual_coef_ @ K_mat)  # type: ignore[operator]  # => psi nhận: np.array([1.25, -1.84]) shape (2,)
        # Tính giá trị hàm quyết định psi_n(z_i) = b + alpha^T K(:, i) cho từng điểm truy vấn
        return float(psi[0]) if single else psi
        # Trả về số thực float đơn nếu đầu vào là 1 điểm 1D, ngược lại trả về mảng 1D psi

    def decision_and_grad(
        # Khai báo hàm tính đồng thời giá trị psi_n(x) và vector đạo hàm riêng grad psi_n(x) tại một điểm đơn x phục vụ bộ tối ưu SQP
        self, x: np.ndarray, normalized_input: bool = False
        # Khai báo tham số: x (vector 1D shape (s,), ví dụ [1.0, 0.0] hoặc [0.5, 0.0]), normalized_input (True -> gradient theo z trong [-1, 1]^s; False -> gradient theo x vật lý)
    ) -> Tuple[float, np.ndarray]:
        # Ví dụ truyền vào: x = np.array([1.0, 0.0]), normalized_input = False (với half_width=[2.0, 2.0])
        # Kết quả trả về: (psi = 0.02, grad_x = np.array([-1.45, -0.03])) (khi normalized_input=True trả về (psi, grad_z) với grad_z = 2.0 * grad_x)
        """Evaluate `(psi_n(x), grad psi_n(x))` at a single point `x` of shape `(s,)`.

        When `normalized_input=True`, `x` is assumed to already lie in working
        coordinates `[-1, 1]^s` and the gradient is returned with respect to `z`.
        When `normalized_input=False`, `x` is in physical coordinates `Omega` and
        the chain-rule Jacobian with respect to physical `x` is returned.
        """
        self._check_fitted()
        # Xác nhận mô hình đã được huấn luyện trước khi tính giá trị và gradient
        x_1d = np.asarray(x, dtype=float).ravel()  # => x_1d nhận: np.array([1.0, 0.0]) shape (2,)
        # Chuyển điểm x về vector 1 chiều kiểu float
        z = x_1d if normalized_input else self._to_working(x_1d)  # => z nhận: np.array([0.5, 0.0]) shape (2,)
        # Chuyển sang tọa độ làm việc z nếu x đang ở tọa độ vật lý

        k_val, dk_dz = self.kernel_.value_and_grad(self.support_vectors_, z)  # type: ignore[union-attr]  # => k_val nhận: shape (38,); dk_dz nhận: shape (38, 2)
        # Gọi hàm kernel tính đồng thời vector giá trị K(s_j, z) và ma trận đạo hàm giải tích dK(s_j, z)/dz
        psi = float(self.intercept_ + np.dot(self.dual_coef_, k_val))  # type: ignore[arg-type]  # => psi nhận: 0.02 (kiểu float)
        # Tính giá trị hàm quyết định psi_n(z) = b + sum_j alpha_j * k_val[j]
        grad_z = self.dual_coef_ @ dk_dz  # type: ignore[operator]  # => grad_z nhận: np.array([-2.90, -0.06]) shape (2,)
        # Tổ hợp tuyến tính đạo hàm theo từng vector hỗ trợ: grad_z psi_n(z) = sum_j alpha_j * grad_z K(s_j, z)

        if not normalized_input and self.normalize_domain and self.domain is not None:
            # Nếu đầu vào là tọa độ vật lý x và bên trong đang dùng chuẩn hóa z = (x - center) / half_width
            grad_x = grad_z / self.domain.half_width  # => grad_x nhận: np.array([-1.45, -0.03]) (vì [-2.90, -0.06] / [2.0, 2.0])
            # Áp dụng quy tắc đạo hàm hàm hợp (chain rule): d psi / dx = (d psi / dz) * (dz / dx) = grad_z / half_width
            return psi, grad_x
            # Trả về giá trị psi và gradient theo tọa độ vật lý x
        return psi, grad_z
        # Trả về giá trị psi và gradient theo tọa độ làm việc z

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Khai báo hàm dự đoán nhãn thuộc tập nghịch ảnh P (+1 nếu psi_n(x) > 0, -1 nếu psi_n(x) <= 0).
        # Khai báo tham số X: 1 điểm (s,) hoặc lô điểm (n, s); ví dụ có thể nhận: np.array([[0.0, 0.0], [1.6, 1.6]]) hoặc np.array([0.0, 0.0])
        # Ví dụ truyền vào: X = np.array([[0.0, 0.0], [1.6, 1.6]]) -> trả về np.array([1, -1])
        # Ví dụ truyền vào: X = np.array([0.0, 0.0]) -> trả về 1 (kiểu int)
        """Predict pre-image membership labels in `{-1, +1}` for `X`."""
        X_arr = np.asarray(X, dtype=float)  # => X_arr nhận: np.array([[0.0, 0.0], [1.6, 1.6]], dtype=float64)
        # Chuyển đầu vào X về mảng NumPy kiểu float
        single = X_arr.ndim == 1  # => single nhận: False (với X 2D) hoặc True (với X 1D)
        # Đánh dấu xem đầu vào là một điểm đơn hay nhiều điểm
        psi = self.decision_function(np.atleast_2d(X_arr), normalized_input=False)  # => psi nhận: np.array([1.25, -1.84]) shape (2,)
        # Tính giá trị hàm quyết định psi_n(x) trên tọa độ vật lý
        preds = np.where(psi > 0.0, 1, -1).astype(int)  # => preds nhận: np.array([1, -1], dtype=int64)
        # Quy đổi dấu hàm quyết định sang nhãn nhị phân: > 0 -> +1 (thuộc P), <= 0 -> -1 (ngoài P)
        return int(preds[0]) if single else preds
        # Trả về số nguyên int đơn nếu đầu vào là 1 điểm, ngược lại trả về mảng nhãn 1D preds

    @property
    # Biến n_support_vectors thành thuộc tính chỉ đọc trả về số lượng vector hỗ trợ m
    def n_support_vectors(self) -> int:
        # Khai báo thuộc tính trả về số lượng vector hỗ trợ của mô hình SVM hiện tại (0 nếu chưa fit).
        # Ví dụ truyền vào: self (sau khi fit với 38 vector hỗ trợ)
        # Kết quả trả về: 38 (kiểu int; trả về 0 nếu chưa gọi fit())
        if self.support_vectors_ is None:
            # Nếu mô hình chưa được huấn luyện nên chưa có vector hỗ trợ
            return 0
            # Trả về 0
        return int(self.support_vectors_.shape[0])
        # Trả về số hàng (số lượng vector hỗ trợ m) dưới dạng số nguyên int
