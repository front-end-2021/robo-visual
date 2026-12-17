# Giảm chiều dữ liệu

> Dữ liệu nhiều chiều có cấu trúc. Bạn tìm ra nó bằng cách nhìn từ đúng góc độ.

**Loại:** Xây dựng
**Ngôn ngữ:** Python, TypeScript
**Điều kiện tiên quyết:** Giai đoạn 1, Bài 01 (Trực giác đại số tuyến tính), 02 (Vector, ma trận và các phép toán), 03 (Trị riêng và vector riêng), 06 (Xác suất và phân phối)
**Thời lượng:** ~90 phút

## Mục tiêu học tập

- Cài đặt PCA từ đầu: căn giữa dữ liệu, tính ma trận hiệp phương sai, phân rã riêng và chiếu dữ liệu
- Dùng tỷ lệ phương sai được giải thích và phương pháp khuỷu tay (elbow) để chọn số thành phần chính
- So sánh PCA, t-SNE và UMAP khi trực quan hóa các chữ số MNIST trong không gian 2D và giải thích những đánh đổi của chúng
- Áp dụng kernel PCA với kernel RBF để tách các cấu trúc dữ liệu phi tuyến mà PCA chuẩn không xử lý được

## Vấn đề

Bạn có một tập dữ liệu với 784 đặc trưng cho mỗi mẫu. Có thể đó là giá trị điểm ảnh của các chữ số viết tay. Có thể đó là mức biểu hiện gene. Có thể đó là các tín hiệu hành vi người dùng. Bạn không thể trực quan hóa 784 chiều. Bạn không thể vẽ chúng. Thậm chí bạn còn không thể hình dung chúng.

Nhưng phần lớn trong số 784 đặc trưng đó là dư thừa. Thông tin thực sự nằm trên một bề mặt nhỏ hơn nhiều. Một chữ số "7" viết tay không cần 784 con số độc lập để mô tả. Nó chỉ cần vài con số: góc của nét chính, độ dài của nét ngang, độ nghiêng. Phần còn lại là nhiễu.

Giảm chiều dữ liệu tìm ra bề mặt nhỏ hơn đó. Nó lấy dữ liệu 784 chiều của bạn và nén xuống còn 2, 10 hoặc 50 chiều trong khi vẫn giữ lại cấu trúc quan trọng.

## Khái niệm

### Lời nguyền chiều cao (curse of dimensionality)

Các không gian nhiều chiều rất phản trực giác. Ba điều sẽ hỏng khi số chiều tăng lên.

**Khoảng cách trở nên vô nghĩa.** Trong không gian nhiều chiều, khoảng cách giữa hai điểm ngẫu nhiên bất kỳ hội tụ về cùng một giá trị. Nếu mọi điểm đều cách mọi điểm khác một khoảng xấp xỉ nhau, việc tìm kiếm láng giềng gần nhất sẽ không còn hiệu quả.

```
Số chiều     Tỷ lệ khoảng cách trung bình (max/min giữa các điểm ngẫu nhiên)
2            ~5.0
10           ~1.8
100          ~1.2
1000         ~1.02
```

**Thể tích tập trung ở các góc.** Một siêu lập phương đơn vị trong $d$ chiều có $2^d$ góc. Trong 100 chiều, gần như toàn bộ thể tích nằm ở các góc, xa tâm. Các điểm dữ liệu bị đẩy ra rìa và mô hình của bạn thiếu dữ liệu ở vùng bên trong.

**Bạn cần lượng dữ liệu tăng theo cấp số nhân.** Để giữ nguyên mật độ mẫu trong một không gian, đi từ 2D lên 20D nghĩa là bạn cần nhiều dữ liệu hơn $10^{18}$ lần. Bạn không bao giờ có đủ. Giảm số chiều đưa mật độ dữ liệu trở lại mức có thể làm việc được.

### PCA: tìm các hướng quan trọng

Phân tích thành phần chính (Principal Component Analysis, PCA) tìm các trục mà dữ liệu của bạn biến thiên nhiều nhất. Nó xoay hệ trục tọa độ sao cho trục đầu tiên nắm bắt nhiều phương sai nhất, trục thứ hai nắm bắt nhiều nhất trong phần còn lại, và cứ thế tiếp tục.

Thuật toán:

```
1. Căn giữa dữ liệu          (trừ trung bình của từng đặc trưng)
2. Tính hiệp phương sai      (các đặc trưng biến thiên cùng nhau như thế nào)
3. Phân rã riêng             (tìm các hướng chính)
4. Sắp xếp theo trị riêng    (phương sai lớn nhất trước)
5. Chiếu                     (giữ k vector riêng đầu, bỏ phần còn lại)
```

Vì sao lại là phân rã riêng (eigendecomposition)? Ma trận hiệp phương sai là đối xứng và nửa xác định dương. Các vector riêng của nó là những hướng trực giao trong không gian đặc trưng. Các trị riêng cho bạn biết mỗi hướng nắm bắt bao nhiêu phương sai. Vector riêng có trị riêng lớn nhất chỉ theo hướng có phương sai cực đại.

```mermaid
graph LR
    A["Dữ liệu gốc (2D)\nDữ liệu trải rộng theo cả\nhướng x và y"] -->|"Phép quay PCA"| B["Sau PCA\nPC1 nắm bắt phần trải dài\nPC2 nắm bắt phần trải hẹp\nBỏ PC2 thì mất rất ít thông tin"]
```

- **Trước PCA:** Đám mây dữ liệu trải theo đường chéo qua cả trục x và trục y
- **Sau PCA:** Hệ tọa độ được xoay sao cho PC1 thẳng hàng với hướng có phương sai cực đại (phần trải dài) và PC2 thẳng hàng với hướng có phương sai cực tiểu (phần trải hẹp)
- **Giảm chiều:** Bỏ PC2 nghĩa là chiếu dữ liệu lên PC1, mất rất ít thông tin

### Tỷ lệ phương sai được giải thích (explained variance ratio)

Mỗi thành phần chính nắm bắt một phần của tổng phương sai. Tỷ lệ phương sai được giải thích cho bạn biết đó là bao nhiêu.

```
Thành phần   Trị riêng     Tỷ lệ giải thích   Tích lũy
PC1          4.73          0.473              0.473
PC2          2.51          0.251              0.724
PC3          1.12          0.112              0.836
PC4          0.89          0.089              0.925
...
```

Khi phương sai giải thích tích lũy đạt 0.95, bạn biết rằng chừng đó thành phần nắm bắt 95% thông tin. Mọi thứ sau đó phần lớn là nhiễu.

### Chọn số thành phần

Ba chiến lược:

1. **Ngưỡng.** Giữ đủ số thành phần để giải thích 90-95% phương sai.
2. **Phương pháp khuỷu tay (elbow).** Vẽ phương sai được giải thích theo từng thành phần. Tìm chỗ giảm mạnh.
3. **Hiệu năng ở tác vụ phía sau.** Dùng PCA làm bước tiền xử lý. Quét qua các giá trị $k$ và đo độ chính xác của mô hình. $k$ tốt nhất là chỗ độ chính xác bắt đầu đi ngang.

### t-SNE: bảo toàn các vùng lân cận

t-Distributed Stochastic Neighbor Embedding (t-SNE) được thiết kế cho việc trực quan hóa. Nó ánh xạ dữ liệu nhiều chiều xuống 2D (hoặc 3D) trong khi vẫn bảo toàn việc những điểm nào ở gần nhau.

Trực giác: trong không gian gốc, tính một phân phối xác suất trên các cặp điểm dựa vào khoảng cách của chúng. Các điểm gần nhận xác suất cao. Các điểm xa nhận xác suất thấp. Sau đó tìm một cách sắp xếp trong 2D sao cho cùng phân phối xác suất đó được giữ nguyên. Các điểm vốn là láng giềng trong 784 chiều vẫn là láng giềng trong 2D.

Các tính chất chính của t-SNE:
- Phi tuyến. Nó có thể "trải phẳng" các đa tạp phức tạp mà PCA không làm được.
- Ngẫu nhiên. Các lần chạy khác nhau cho bố cục khác nhau.
- Tham số perplexity điều khiển số láng giềng được xét (khoảng điển hình: 5-50).
- Khoảng cách giữa các cụm trong đầu ra không có ý nghĩa. Chỉ bản thân các cụm mới có ý nghĩa.
- Chậm trên các tập dữ liệu lớn. Mặc định là $O(n^2)$.

### UMAP: nhanh hơn, cấu trúc toàn cục tốt hơn

Uniform Manifold Approximation and Projection (UMAP) hoạt động tương tự t-SNE nhưng có hai ưu điểm:
- Nhanh hơn. Nó dùng các đồ thị láng giềng gần nhất xấp xỉ thay vì tính mọi khoảng cách theo cặp.
- Cấu trúc toàn cục tốt hơn. Vị trí tương đối của các cụm trong đầu ra thường có ý nghĩa hơn so với t-SNE.

UMAP xây dựng một đồ thị có trọng số trong không gian nhiều chiều (gọi là "biểu diễn tô-pô mờ") rồi tìm một bố cục chiều thấp bảo toàn đồ thị này tốt nhất có thể.

Các tham số chính:
- `n_neighbors`: bao nhiêu láng giềng xác định cấu trúc cục bộ (tương tự perplexity). Giá trị cao hơn bảo toàn nhiều cấu trúc toàn cục hơn.
- `min_dist`: các điểm được nén chặt đến mức nào trong đầu ra. Giá trị thấp hơn tạo ra các cụm dày đặc hơn.

### Khi nào dùng phương pháp nào

| Phương pháp | Trường hợp dùng | Bảo toàn | Tốc độ |
|--------|----------|-----------|-------|
| PCA | Tiền xử lý trước khi huấn luyện | Phương sai toàn cục | Nhanh (chính xác), chạy được trên hàng triệu mẫu |
| PCA | Trực quan hóa khám phá nhanh | Cấu trúc tuyến tính | Nhanh |
| t-SNE | Biểu đồ 2D chất lượng xuất bản | Các vùng lân cận cục bộ | Chậm (lý tưởng là < 10k mẫu) |
| UMAP | Trực quan hóa 2D ở quy mô lớn | Cục bộ + một phần cấu trúc toàn cục | Trung bình (xử lý được hàng triệu mẫu) |
| PCA | Giảm đặc trưng cho mô hình | Các đặc trưng xếp hạng theo phương sai | Nhanh |
| t-SNE / UMAP | Tìm hiểu cấu trúc cụm | Sự tách biệt giữa các cụm | Trung bình đến chậm |

Quy tắc kinh nghiệm: dùng PCA để tiền xử lý và nén dữ liệu. Dùng t-SNE hoặc UMAP khi bạn cần trực quan hóa cấu trúc trong 2D.

### Kernel PCA

PCA chuẩn tìm các không gian con tuyến tính. Nó xoay hệ tọa độ và bỏ bớt các trục. Nhưng nếu dữ liệu nằm trên một đa tạp phi tuyến thì sao? Một đường tròn trong 2D không thể được tách bởi bất kỳ đường thẳng nào. PCA chuẩn sẽ không giúp được.

Kernel PCA áp dụng PCA trong một không gian đặc trưng nhiều chiều được sinh ra bởi một hàm kernel, mà không cần tính tường minh các tọa độ trong không gian đó. Đây là mẹo kernel (kernel trick) -- cùng ý tưởng đứng sau SVM.

Thuật toán:
1. Tính ma trận kernel $K$ với $K_{ij} = k(x_i, x_j)$
2. Căn giữa ma trận kernel trong không gian đặc trưng
3. Phân rã riêng ma trận kernel đã căn giữa
4. Các vector riêng đầu tiên (được co giãn bởi $1/\sqrt{\text{trị riêng}}$) chính là các phép chiếu

Các hàm kernel phổ biến:

| Kernel | Công thức | Phù hợp cho |
|--------|---------|----------|
| RBF (Gaussian) | $\exp(-\gamma \lVert x - y \rVert^2)$ | Hầu hết dữ liệu phi tuyến, các đa tạp trơn |
| Đa thức | $(x \cdot y + c)^d$ | Các quan hệ đa thức |
| Sigmoid | $\tanh(\alpha x \cdot y + c)$ | Các ánh xạ giống mạng nơ-ron |

Khi nào dùng kernel PCA so với PCA chuẩn:

| Tiêu chí | PCA chuẩn | Kernel PCA |
|-----------|-------------|------------|
| Cấu trúc dữ liệu | Không gian con tuyến tính | Đa tạp phi tuyến |
| Tốc độ | $O(\min(n^2 d, d^2 n))$ | $O(n^2 d + n^3)$ |
| Khả năng diễn giải | Các thành phần là tổ hợp tuyến tính của các đặc trưng | Các thành phần không có cách diễn giải trực tiếp theo đặc trưng |
| Khả năng mở rộng | Chạy được trên hàng triệu mẫu | Ma trận kernel có kích thước $n \times n$, bị giới hạn bởi bộ nhớ |
| Tái tạo | Phép biến đổi ngược trực tiếp | Cần xấp xỉ tiền ảnh (pre-image) |

Ví dụ kinh điển: các đường tròn đồng tâm trong 2D. Hai vòng điểm, một vòng nằm trong vòng kia. PCA chuẩn chiếu cả hai lên cùng một đường thẳng -- vô dụng cho phân loại. Kernel PCA với kernel RBF ánh xạ vòng trong và vòng ngoài vào các vùng khác nhau, khiến chúng có thể tách được bằng đường thẳng.

### Sai số tái tạo (Reconstruction Error)

Việc giảm chiều của bạn tốt đến đâu? Bạn đã nén 784 chiều xuống 50. Bạn đã mất gì?

Hãy đo sai số tái tạo:
1. Chiếu dữ liệu xuống $k$ chiều: $X_{\text{reduced}} = X W_k$
2. Tái tạo: $\hat{X} = X_{\text{reduced}} W_k^T$
3. Tính MSE: $\text{mean}((X - \hat{X})^2)$

Với PCA, sai số tái tạo có mối quan hệ gọn gàng với phương sai được giải thích:

```math
\begin{aligned}
\text{Sai số tái tạo} &= \text{tổng các trị riêng KHÔNG được giữ lại} \\
\text{Tổng phương sai} &= \text{tổng của TẤT CẢ các trị riêng} \\
\text{Phần bị mất} &= \frac{\text{tổng các trị riêng bị bỏ}}{\text{tổng tất cả các trị riêng}}
\end{aligned}
```

Tỷ lệ phương sai được giải thích của mỗi thành phần là:

```math
\text{explained\_ratio}_k = \frac{\text{trị riêng}_k}{\sum \text{tất cả các trị riêng}}
```

Vẽ phương sai giải thích tích lũy theo số thành phần cho bạn đường cong "khuỷu tay". Số thành phần phù hợp là nơi mà:
- Đường cong đi ngang (lợi ích giảm dần)
- Phương sai tích lũy vượt ngưỡng của bạn (thường là 0.90 hoặc 0.95)
- Hiệu năng của tác vụ phía sau đi ngang

Sai số tái tạo hữu ích hơn việc chỉ để chọn $k$. Bạn có thể dùng nó để phát hiện bất thường: các mẫu có sai số tái tạo cao là các điểm ngoại lai không khớp với không gian con đã học. Đây là nền tảng của phát hiện bất thường dựa trên PCA trong các hệ thống thực tế.

```figure
pca-axes
```

## Xây dựng

Bản chuyển sang TypeScript nằm ở `code/dim_reduction.ts`. Các demo MNIST cần scikit-learn, nên chỉ chạy được bằng Python.

```bash
python3 code/dim_reduction.py
npx tsx code/dim_reduction.ts
```

### Bước 1: PCA từ đầu

```python
import numpy as np

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.eigenvalues = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        cov_matrix = np.cov(X_centered, rowvar=False)

        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        sorted_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_idx]
        eigenvectors = eigenvectors[:, sorted_idx]

        self.components = eigenvectors[:, :self.n_components].T
        self.eigenvalues = eigenvalues[:self.n_components]
        total_var = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.eigenvalues / total_var

        return self

    def transform(self, X):
        X_centered = X - self.mean
        return X_centered @ self.components.T

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
```

### Bước 2: Kiểm thử trên dữ liệu tổng hợp

```python
np.random.seed(42)
n_samples = 500

t = np.random.uniform(0, 2 * np.pi, n_samples)
x1 = 3 * np.cos(t) + np.random.normal(0, 0.2, n_samples)
x2 = 3 * np.sin(t) + np.random.normal(0, 0.2, n_samples)
x3 = 0.5 * x1 + 0.3 * x2 + np.random.normal(0, 0.1, n_samples)

X_synthetic = np.column_stack([x1, x2, x3])

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_synthetic)

print(f"Original shape: {X_synthetic.shape}")
print(f"Reduced shape:  {X_reduced.shape}")
print(f"Explained variance ratios: {pca.explained_variance_ratio_}")
print(f"Total variance captured: {sum(pca.explained_variance_ratio_):.4f}")
```

### Bước 3: Các chữ số MNIST trong 2D

```python
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
X_mnist = mnist.data[:5000].astype(float)
y_mnist = mnist.target[:5000].astype(int)

pca_mnist = PCA(n_components=50)
X_pca50 = pca_mnist.fit_transform(X_mnist)
print(f"50 components capture {sum(pca_mnist.explained_variance_ratio_):.2%} of variance")

pca_2d = PCA(n_components=2)
X_pca2d = pca_2d.fit_transform(X_mnist)
print(f"2 components capture {sum(pca_2d.explained_variance_ratio_):.2%} of variance")
```

### Bước 4: So sánh với sklearn

```python
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.manifold import TSNE

sklearn_pca = SklearnPCA(n_components=2)
X_sklearn_pca = sklearn_pca.fit_transform(X_mnist)

print(f"\nOur PCA explained variance:     {pca_2d.explained_variance_ratio_}")
print(f"Sklearn PCA explained variance: {sklearn_pca.explained_variance_ratio_}")

diff = np.abs(np.abs(X_pca2d) - np.abs(X_sklearn_pca))
print(f"Max absolute difference: {diff.max():.10f}")

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_mnist)
print(f"\nt-SNE output shape: {X_tsne.shape}")
```

### Bước 5: So sánh với UMAP

```python
try:
    from umap import UMAP

    reducer = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    X_umap = reducer.fit_transform(X_mnist)
    print(f"UMAP output shape: {X_umap.shape}")
except ImportError:
    print("Install umap-learn: pip install umap-learn")
```

## Ứng dụng

PCA làm bước tiền xử lý trước một bộ phân loại:

```python
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X_mnist, y_mnist, test_size=0.2, random_state=42
)

results = {}
for k in [10, 30, 50, 100, 200]:
    pca_k = SklearnPCA(n_components=k)
    X_tr = pca_k.fit_transform(X_train)
    X_te = pca_k.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_train)
    acc = accuracy_score(y_test, clf.predict(X_te))
    var_captured = sum(pca_k.explained_variance_ratio_)
    results[k] = (acc, var_captured)
    print(f"k={k:>3d}  accuracy={acc:.4f}  variance={var_captured:.4f}")
```

Hiệu năng đi ngang từ rất sớm, trước khi đạt 784 chiều. Điểm đi ngang đó chính là điểm vận hành của bạn.

## Triển khai

Bài học này tạo ra:
- `outputs/skill-dimensionality-reduction.md` - một skill để chọn kỹ thuật giảm chiều phù hợp cho một tác vụ cụ thể

## Bài tập

1. Sửa lớp PCA để hỗ trợ `inverse_transform`. Tái tạo các chữ số MNIST từ 10, 50 và 200 thành phần. In ra sai số tái tạo (bình phương chênh lệch trung bình so với bản gốc) cho từng trường hợp.

2. Chạy t-SNE trên cùng tập con MNIST với các giá trị perplexity là 5, 30 và 100. Mô tả đầu ra thay đổi như thế nào. Vì sao perplexity ảnh hưởng đến độ chặt của cụm?

3. Lấy một tập dữ liệu có 50 đặc trưng, trong đó chỉ 5 đặc trưng mang thông tin (tạo bằng `sklearn.datasets.make_classification`). Áp dụng PCA và kiểm tra xem đường cong phương sai được giải thích có nhận diện đúng rằng dữ liệu thực chất là 5 chiều hay không.

### Gợi ý

**Bài tập 1.** Đọc `inverse_transform` trong lớp `PCA` và khớp một mô hình cho mỗi số thành phần. Tính `reconstruction_error` cho 10, 50 và 200 thành phần; sai số phải giảm khi số thành phần tăng.

**Bài tập 2.** Khớp `sklearn.manifold.TSNE` ba lần trên cùng tập con, chỉ thay đổi `perplexity`, và dùng cùng một `random_state`. Perplexity thấp chỉ xét ít láng giềng, nên kỳ vọng các nhóm nhỏ và chặt; perplexity cao xét nhiều láng giềng hơn, nên kỳ vọng các nhóm lớn hơn và mượt hơn.

**Bài tập 3.** Gọi `make_classification(n_features=50, n_informative=5, n_redundant=45)`, khớp `PCA` và in ra phương sai giải thích tích lũy. Các đặc trưng dư thừa là tổ hợp tuyến tính của các đặc trưng mang thông tin, nên đường cong đạt gần 1.0 tại 5 thành phần. Sau đó thử `n_redundant=0`: 45 đặc trưng còn lại là nhiễu độc lập, và đường cong không đi ngang.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Thực chất nó có nghĩa là |
|------|----------------|----------------------|
| Curse of dimensionality (lời nguyền chiều cao) | "Quá nhiều đặc trưng" | Khoảng cách, thể tích và mật độ dữ liệu đều hành xử phản trực giác khi số chiều tăng. Mô hình cần lượng dữ liệu tăng theo cấp số nhân để bù lại. |
| PCA | "Giảm số chiều" | Xoay hệ tọa độ sao cho các trục thẳng hàng với các hướng có phương sai cực đại, rồi bỏ các trục có phương sai thấp. |
| Principal component (thành phần chính) | "Một hướng quan trọng" | Một vector riêng của ma trận hiệp phương sai. Hướng trong không gian đặc trưng mà dữ liệu biến thiên nhiều nhất. |
| Explained variance ratio (tỷ lệ phương sai được giải thích) | "Thành phần này chứa bao nhiêu thông tin" | Phần tổng phương sai được nắm bắt bởi một thành phần chính. Cộng $k$ tỷ lệ đầu tiên để biết $k$ thành phần giữ lại được bao nhiêu. |
| Covariance matrix (ma trận hiệp phương sai) | "Các đặc trưng tương quan như thế nào" | Một ma trận đối xứng trong đó phần tử $(i,j)$ đo mức độ đặc trưng $i$ và đặc trưng $j$ biến thiên cùng nhau. Các phần tử đường chéo là phương sai riêng lẻ. |
| t-SNE | "Cái biểu đồ cụm đó" | Một phương pháp phi tuyến ánh xạ dữ liệu nhiều chiều xuống 2D bằng cách bảo toàn xác suất lân cận theo cặp. Tốt cho trực quan hóa, không dành cho tiền xử lý. |
| UMAP | "t-SNE nhanh hơn" | Một phương pháp phi tuyến dựa trên phân tích dữ liệu tô-pô. Bảo toàn cả cấu trúc cục bộ và một phần cấu trúc toàn cục. Mở rộng tốt hơn t-SNE. |
| Perplexity | "Một núm vặn của t-SNE" | Điều khiển số láng giềng hiệu dụng mà mỗi điểm xét đến. Perplexity thấp tập trung vào cấu trúc rất cục bộ. Perplexity cao nắm bắt các mẫu rộng hơn. |
| Manifold (đa tạp) | "Bề mặt mà dữ liệu nằm trên đó" | Một bề mặt có số chiều thấp hơn được nhúng trong không gian có số chiều cao hơn. Một tờ giấy bị vò nát trong 3D là một đa tạp 2D. |

## Đọc thêm

- [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100) (Shlens) - suy diễn PCA rõ ràng từ nền tảng
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) (Wattenberg et al.) - hướng dẫn tương tác về các cạm bẫy và cách chọn tham số của t-SNE
- [UMAP documentation](https://umap-learn.readthedocs.io/) - lý thuyết và hướng dẫn thực hành từ chính các tác giả UMAP
