# Vectơ, Ma trận & Các phép toán

> Mọi mạng nơ-ron thực chất chỉ là phép nhân ma trận kèm theo vài bước phụ trợ.

**Loại bài học:**  Xây dựng (Build)
**Languages:** Python, Julia
**Kiến thức tiên quyết:** Giai đoạn 1, Bài  01 (Trực quan về Đại số tuyến tính)
**Time:** ~60 minutes

## Mục tiêu bài học

- Xây dựng lớp Matrix (Ma trận) với các phép toán theo từng phần tử, nhân ma trận, chuyển vị, định thức và ma trận nghịch đảo.
- Phân biệt phép nhân theo từng phần tử (element-wise) với phép nhân ma trận (matrix multiplication) và giải thích khi nào áp dụng từng loại.
- Triển khai một lớp mạng nơ-ron dày đặc (dense layer) đơn lẻ (`relu(W @ x + b)`) chỉ sử dụng lớp Matrix tự viết từ đầu
- Giải thích các quy tắc phát sóng (broadcasting) và cách phép cộng độ lệch (bias) hoạt động trong các framework mạng nơ-ron

## Vấn đề đặt ra

Bạn muốn xây dựng một mạng nơ-ron. Bạn đọc mã nguồn và thấy dòng này:

```
output = activation(weights @ input + bias)
```

Ký hiệu `@` là phép nhân ma trận. `weights` (trọng số) là một ma trận. `input` (đầu vào) là một vectơ. Nếu bạn không biết các phép toán đó làm gì, dòng code này trông như một phép màu. Nếu bạn đã biết, nó chính là toàn bộ quá trình lan truyền tiến (forward pass) của một lớp chỉ gói gọn trong ba phép toán.

Mọi hình ảnh mà mô hình của bạn xử lý đều là một ma trận chứa các giá trị điểm ảnh. Mọi từ nhúng (word embedding) đều là một vectơ. Mọi lớp của mọi mạng nơ-ron đều là một phép biến đổi ma trận. Bạn không thể xây dựng các hệ thống AI nếu không thành thạo các phép toán ma trận, giống như việc bạn không thể viết code mà không hiểu về biến.

Bài học này sẽ giúp bạn xây dựng sự thành thạo đó từ con số không.

## Khái niệm

### Vectơ: danh sách các con số có thứ tự

Vectơ là một danh sách các con số có hướng và độ lớn. Trong AI, vectơ đại diện cho các điểm dữ liệu, đặc trưng (features) hoặc tham số.

```
v = [3, 4]        -- vectơ 2D
w = [1, 0, -2]    -- vectơ 3D
```

Một vectơ 2D `[3, 4]` trỏ tới tọa độ (3, 4) trên mặt phẳng. Độ dài (độ lớn) của nó là 5 (theo tam giác vuông 3-4-5).

### Ma trận: các lưới chứa số

Ma trận là một lưới 2D gồm các hàng và cột. Một ma trận $m \times n$ có $m$ hàng và  $n$ cột.

```math
A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \quad \text{2x3 matrix (2 rows, 3 columns)}
```

Trong mạng nơ-ron, các ma trận trọng số biến đổi vectơ đầu vào thành vectơ đầu ra. Một lớp có 784 đầu vào và 128 đầu ra sẽ sử dụng một ma trận trọng số kích thước 128x784.

### Tại sao hình dạng (shape) lại quan trọng

Phép nhân ma trận có một quy tắc nghiêm ngặt: `(m x n) @ (n x p) = (m x p)`. Các chiều ở giữa (chiều trong) phải khớp nhau.

```
(128 x 784) @ (784 x 1) = (128 x 1)
  trọng số     đầu vào     đầu ra

Các chiều trong: 784 = 784  -- hợp lệ
```

Nếu bạn gặp lỗi không khớp hình dạng (shape mismatch) trong PyTorch, thì đây chính là lý do.

### Bản đồ các phép toán

| Phép toán | Chức năng | Ứng dụng trong mạng nơ-ron |
|-----------|-------------|-------------------|
| Cộng (Addition) | Kết hợp từng phần tử tương ứng | Cộng độ lệch (bias) vào đầu ra |
| Nhân vô hướng (Scalar multiply) | Nhân mọi phần tử với một số | Tốc độ học (learning rate) * đạo hàm (gradients) |
| Nhân ma trận (Matrix multiply) | Biến đổi vectơ | Lan truyền tiến (forward pass) qua lớp |
| Chuyển vị (Transpose) | Đảo ngược hàng và cột | Lan truyền ngược (backpropagation) |
| Định thức (Determinant) | Giá trị tóm tắt bằng một con số | Kiểm tra tính khả nghịch của ma trận |
| Nghịch đảo (Inverse) | Hoàn tác một phép biến đổi | Giải hệ phương trình tuyến tính |
| Đơn vị (Identity) | Ma trận "không làm gì cả" | Khởi tạo tham số, kết nối phần dư (residual connections) |

### Nhân theo từng phần tử và Nhân ma trận

Sự khác biệt này liên tục khiến người mới bắt đầu nhầm lẫn.

Nhân theo từng phần tử (Element-wise): nhân các vị trí tương ứng với nhau. Cả hai ma trận phải có cùng kích thước (shape).

```math
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} * \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 5 & 12 \\ 21 & 32 \end{bmatrix}
```

Nhân ma trận (Matrix multiplication): tích vô hướng của các hàng và cột. Các chiều ở giữa phải khớp nhau.

```math
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} @ \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix} = \begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8 \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
```

Khác phép toán, khác kết quả, và khác quy tắc.

### Phát sóng (Broadcasting)

Khi bạn cộng một vectơ độ lệch (bias) vào một ma trận đầu ra, hình dạng của chúng không khớp nhau. Cơ chế Broadcasting sẽ kéo giãn mảng nhỏ hơn cho vừa vặn.

```
| 1  2  3 |   +   [10, 20, 30]
| 4  5  6 |

Broadcasting kéo giãn vectơ qua các hàng:

| 1  2  3 |   | 10  20  30 |   | 11  22  33 |
| 4  5  6 | + | 10  20  30 | = | 14  25  36 |
```

Mọi framework hiện đại đều thực hiện việc này một cách tự động. Hiểu rõ nó giúp bạn tránh bối rối khi thấy kích thước có vẻ sai nhưng code vẫn chạy.

```figure
vector-projection
```

## Xây dựng (Build It)

### Bước 1: Lớp Vector

```python
class Vector:
    def __init__(self, data):
        self.data = list(data)
        self.size = len(self.data)

    def __repr__(self):
        return f"Vector({self.data})"

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.data, other.data)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar):
        return Vector([x * scalar for x in self.data])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.data, other.data))

    def magnitude(self):
        return sum(x ** 2 for x in self.data) ** 0.5
```

### Bước 2: Lớp Matrix với các phép toán cốt lõi

```python
class Matrix:
    def __init__(self, data):
        self.data = [list(row) for row in data]
        self.rows = len(self.data)
        self.cols = len(self.data[0])
        self.shape = (self.rows, self.cols)

    def __repr__(self):
        rows_str = "\n  ".join(str(row) for row in self.data)
        return f"Matrix({self.shape}):\n  {rows_str}"

    def __add__(self, other):
        return Matrix([
            [self.data[i][j] + other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def __sub__(self, other):
        return Matrix([
            [self.data[i][j] - other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def scalar_multiply(self, scalar):
        return Matrix([
            [self.data[i][j] * scalar for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def element_wise_multiply(self, other):
        return Matrix([
            [self.data[i][j] * other.data[i][j] for j in range(self.cols)]
            for i in range(self.rows)
        ])

    def matmul(self, other):
        return Matrix([
            [
                sum(self.data[i][k] * other.data[k][j] for k in range(self.cols))
                for j in range(other.cols)
            ]
            for i in range(self.rows)
        ])

    def transpose(self):
        return Matrix([
            [self.data[j][i] for j in range(self.rows)]
            for i in range(self.cols)
        ])

    def determinant(self):
        if self.shape == (1, 1):
            return self.data[0][0]
        if self.shape == (2, 2):
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        det = 0
        for j in range(self.cols):
            minor = Matrix([
                [self.data[i][k] for k in range(self.cols) if k != j]
                for i in range(1, self.rows)
            ])
            det += ((-1) ** j) * self.data[0][j] * minor.determinant()
        return det

    def inverse_2x2(self):
        det = self.determinant()
        if det == 0:
            raise ValueError("Matrix is singular, no inverse exists")
        return Matrix([
            [self.data[1][1] / det, -self.data[0][1] / det],
            [-self.data[1][0] / det, self.data[0][0] / det]
        ])

    @staticmethod
    def identity(n):
        return Matrix([
            [1 if i == j else 0 for j in range(n)]
            for i in range(n)
        ])
```

### Bước 3: Chạy thử nghiệm

```python
A = Matrix([[1, 2], [3, 4]])
B = Matrix([[5, 6], [7, 8]])

print("A + B =", (A + B).data)
print("A @ B =", A.matmul(B).data)
print("A^T =", A.transpose().data)
print("det(A) =", A.determinant())
print("A^-1 =", A.inverse_2x2().data)

I = Matrix.identity(2)
print("A @ A^-1 =", A.matmul(A.inverse_2x2()).data)
```

### Bước 4: Kết nối với mạng nơ-ron

```python
import random

inputs = Matrix([[0.5], [0.8], [0.2]])
weights = Matrix([
    [random.uniform(-1, 1) for _ in range(3)]
    for _ in range(2)
])
bias = Matrix([[0.1], [0.1]])

def relu_matrix(m):
    return Matrix([[max(0, val) for val in row] for row in m.data])

pre_activation = weights.matmul(inputs) + bias
output = relu_matrix(pre_activation)

print(f"Input shape: {inputs.shape}")
print(f"Weight shape: {weights.shape}")
print(f"Output shape: {output.shape}")
print(f"Output: {output.data}")
```

Đây là một lớp dày đặc đơn lẻ: `output = relu(W @ x + b)`. Mọi lớp dày đặc trong mọi mạng nơ-ron đều thực hiện chính xác điều này.

## Ứng dụng thực tế (Use It)

NumPy thực hiện tất cả những điều trên chỉ với ít dòng code hơn và tốc độ nhanh hơn gấp nhiều lần.

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("A + B =\n", A + B)
print("A * B (element-wise) =\n", A * B)
print("A @ B (matrix multiply) =\n", A @ B)
print("A^T =\n", A.T)
print("det(A) =", np.linalg.det(A))
print("A^-1 =\n", np.linalg.inv(A))
print("I =\n", np.eye(2))

inputs = np.random.randn(3, 1)
weights = np.random.randn(2, 3)
bias = np.array([[0.1], [0.1]])
output = np.maximum(0, weights @ inputs + bias)

print(f"\nNeural network layer: {weights.shape} @ {inputs.shape} = {output.shape}")
print(f"Output:\n{output}")
```

Toán tử `@` trong Python gọi phương thức `__matmul__`. NumPy triển khai nó bằng các thư viện BLAS tối ưu được viết bằng C và Fortran. Cùng một phép toán, nhưng nhanh hơn gấp 100 lần.

Cơ chế Broadcasting trong NumPy:

```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])
bias = np.array([10, 20, 30])
print(matrix + bias)
```

NumPy tự động phát sóng (broadcast) mảng bias 1D qua cả hai hàng. Đây là cách phép cộng bias hoạt động trong mọi framework mạng nơ-ron.

## Đóng gói (Ship It)

Bài học này tạo ra một prompt để giảng dạy các phép toán ma trận thông qua trực quan hình học. Xem tại `outputs/prompt-matrix-operations.md`.

Lớp Matrix được xây dựng ở đây là nền tảng cho framework mạng nơ-ron thu nhỏ mà chúng ta sẽ xây dựng trong Giai đoạn 3, Bài 10.

## Bài tập

1. **Kiểm tra ma trận nghịch đảo.** Nhân `A @ A.inverse_2x2()` và xác nhận rằng bạn nhận được ma trận đơn vị. Thử nghiệm với ba ma trận 2x2 khác nhau. Điều gì xảy ra khi định thức bằng không?

2. **Triển khai nghịch đảo cho ma trận 3x3.** Mở rộng lớp Matrix để tính nghịch đảo cho ma trận 3x3 bằng phương pháp ma trận phụ hợp (adjugate method). Kiểm tra kết quả với hàm `np.linalg.inv` của NumPy.

3. **Xây dựng mạng hai lớp.** Chỉ sử dụng lớp Matrix của bạn (không dùng NumPy), hãy tạo một mạng nơ-ron hai lớp: đầu vào (3) -> lớp ẩn (4) -> đầu ra (2). Khởi tạo trọng số ngẫu nhiên, chạy lan truyền tiến và xác minh tất cả kích thước (shape) đều chính xác.

### Gợi ý

**Bài tập 1.** Nhân `A @ A.inverse_2x2()` cho ba ma trận và so sánh từng ô với ma trận đơn vị trong sai số `1e-9`. Với một ma trận có định thức bằng 0, chẳng hạn như [[1, 2], [2, 4]], `inverse_2x2` sẽ báo lỗi `ValueError`, và đây là kết quả đúng như mong đợi.

**Bài tập 2.** Tính ma trận phần bù đại số (cofactor matrix) 3x3, chuyển vị nó để thu được ma trận phụ hợp (adjugate), sau đó chia từng ô cho `determinant()`. Kiểm tra xem `A @ A_inv` có ra ma trận đơn vị không và từng ô có khớp với `np.linalg.inv(A)` trong sai số `1e-9` hay không.

**Bài tập 3.** Viết ra kích thước của từng ma trận trước khi bạn nhân: `W1` là 4x3 và `W2` là 2x4, tương tự như trong `demo_neural_network_layer`. Một đầu vào 3x1 phải cho ra một vectơ ẩn 4x1 và một đầu ra 2x1.

## Thuật ngữ chính

| Thuật ngữ | Cách mọi người hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Vectơ (Vector) | "Một mũi tên" | Một danh sách các con số có thứ tự. Trong AI: một điểm trong không gian nhiều chiều. |
| Ma trận (Matrix) | "Một bảng số" | Một phép biến đổi tuyến tính. Nó ánh xạ các vectơ từ không gian này sang không gian khác. |
| Nhân ma trận (Matrix multiply) | "Chỉ là nhân các con số" | Tích vô hướng giữa mọi hàng của ma trận thứ nhất với mọi cột của ma trận thứ hai. Thứ tự nhân rất quan trọng |
| Chuyển vị (Transpose) | "Lật ngược nó lại" | Hoán đổi hàng và cột. Biến ma trận m × n thành n × m. Cực kỳ quan trọng trong lan truyền ngược |
| Định thức (Determinant) | "Một con số rút ra từ ma trận" | Đo lường mức độ ma trận co giãn diện tích (2D) hoặc thể tích (3D). Bằng 0 nghĩa là phép biến đổi làm bẹp mất một chiều không gian |
| Nghịch đảo (Inverse) | "Hoàn tác ma trận" | Ma trận đảo ngược phép biến đổi. Chỉ tồn tại khi định thức khác 0 |
| Ma trận đơn vị (Identity matrix) | "Ma trận nhàm chán" | Ma trận tương đương với việc nhân với số 1. Được dùng trong các kết nối phần dư (ResNets) |
| Phát sóng (Broadcasting) | "Sửa kích thước thần kỳ" | Kéo giãn một mảng nhỏ hơn để khớp với mảng lớn hơn bằng cách lặp lại dọc theo các chiều bị thiếu |
| Theo từng phần tử (Element-wise) | "Phép nhân thông thường" | Nhân các vị trí tương ứng. Cả hai mảng phải có cùng kích thước (hoặc có thể broadcast được) |

## Đọc thêm

- [3Blue1Brown: Bản chất của Đại số tuyến tính (Essence of Linear Algebra)](https://www.3blue1brown.com/topics/linear-algebra) - trực quan hình học cho mọi phép toán được đề cập ở đây
- [Tài liệu NumPy về broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) - các quy tắc chính xác mà NumPy tuân theo
- [Tài liệu ôn tập Đại số tuyến tính CS229 của Stanford](http://cs229.stanford.edu/section/cs229-linalg.pdf) - tài liệu tham khảo ngắn gọn về đại số tuyến tính dành riêng cho Học máy (ML)
