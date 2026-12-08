# Trực giác về Đại số Tuyến tính

> Mọi mô hình AI thực chất chỉ là toán ma trận khoác lên mình một chiếc mũ hào nhoáng

**Type:** Learn
**Languages:** Python, Julia
**Điều kiện tiên quyết:** Giai đoạn 0
**Time:** ~60 minutes

## Mục tiêu học tập

- Tự cài đặt các phép toán vector và ma trận (cộng, tích vô hướng, nhân ma trận) từ đầu bằng Python
- Giải thích được ý nghĩa hình học của tích vô hướng, phép chiếu và quá trình trực giao hóa Gram-Schmidt
- Xác định tính độc lập tuyến tính, hạng (rank) và cơ sở (basis) của một tập vector bằng phép khử hàng
- Kết nối các khái niệm đại số tuyến tính với các ứng dụng AI: embeddings, điểm chú ý (attention scores) và LoRA

## Vấn đề đặt ra

Hãy mở bất kỳ bài báo nghiên cứu nào về Machine Learning (ML). Ngay trong trang đầu tiên, bạn sẽ bắt gặp hàng loạt vector, ma trận, tích vô hướng và các phép biến đổi. Nếu không có trực giác về đại số tuyến tính, chúng chỉ là những ký hiệu vô hồn. Khi có trực giác này, bạn sẽ thấy được mạng nơ-ron thực sự đang làm gì — đó là dịch chuyển các điểm trong không gian.

Bạn không cần phải trở thành một nhà toán học. Bạn chỉ cần nhìn thấy ý nghĩa hình học của các phép toán này, sau đó tự tay lập trình lại chúng.

## Khái niệm

### Vector là các Điểm (và Hướng)

Một vector đơn giản chỉ là một danh sách các con số. Nhưng những con số đó mang một ý nghĩa cụ thể — chúng là tọa độ trong không gian.

**Vector 2D [3, 2]:**

| x | y | Điểm |
|---|---|-------|
| 3 | 2 | Vector hướng từ gốc tọa độ (0,0) đến điểm (3, 2) trên mặt phẳng |

Vector này có độ lớn là $\sqrt{3^2 + 2^2} = \sqrt{13}$ và hướng lên trên sang bên phải.

Trong AI, vector đại diện cho mọi thứ:
- Một từ → một vector gồm 768 con số ("ý nghĩa" của từ đó trong không gian embedding)
- Một bức ảnh → một vector gồm hàng triệu giá trị điểm ảnh (pixel)
- Một người dùng → một vector thể hiện các sở thích

### Ma trận là các Phép biến đổi

Một ma trận biến đổi vector này thành vector khác. Nó có thể xoay, co giãn, kéo dài hoặc chiếu vector.

```mermaid
graph LR
    subgraph Trước biến đổi
        A["Điểm A"]
        B["Điểm B"]
    end
    subgraph Matrix["Phép nhân ma trận"]
        M["M (Phép biến đổi)"]
    end
    subgraph Sau biến đổi
        A2["Điểm A'"]
        B2["Điểm B'"]
    end
    A --> M
    B --> M
    M --> A2
    M --> B2
```

Trong AI, ma trận CHÍNH LÀ mô hình:
- Trọng số mạng nơ-ron (weights) → các ma trận biến đổi đầu vào thành đầu ra
- Điểm chú ý (attention scores) → các ma trận quyết định xem mô hình nên tập trung vào đâu
- Embeddings → các ma trận ánh xạ các từ thành vector

### Tích vô hướng đo lường Độ tương đồng

Tích vô hướng (dot product) của hai vector cho bạn biết mức độ giống nhau giữa chúng.

```math
\begin{aligned}
a \cdot b &= a_1 \times b_1 + a_2 \times b_2 + \cdots + a_n \times b_n \\[4pt]
\text{Same direction:} \quad a \cdot b &> 0 \quad \text{(similar)} \\
\text{Perpendicular:} \quad a \cdot b &= 0 \quad \text{(unrelated)} \\
\text{Opposite direction:} \quad a \cdot b &< 0 \quad \text{(dissimilar)}
\end{aligned}
```

Đây chính xác là cách các công cụ tìm kiếm, hệ thống gợi ý và RAG hoạt động -- tìm ra các vector có tích vô hướng lớn.

### Độc lập tuyến tính

Các vector được gọi là độc lập tuyến tính nếu không có vector nào trong tập hợp có thể biểu diễn dưới dạng tổ hợp tuyến tính của các vector còn lại. Nếu $v_1, v_2, v_3$ độc lập tuyến tính, chúng tạo thành (span) một không gian 3 chiều (3D). Nếu một vector là tổ hợp của các vector kia, chúng chỉ tạo thành một mặt phẳng.

Tại sao điều này quan trọng với AI: ma trận đặc trưng (feature matrix) của bạn nên có các cột độc lập tuyến tính. Nếu hai đặc trưng tương quan hoàn hảo với nhau (phụ thuộc tuyến tính), mô hình sẽ không thể phân biệt tác động riêng lẻ của từng đặc trưng. Điều này gây ra hiện tượng đa cộng tuyến (multicollinearity) trong hồi quy --  ma trận trọng số trở nên mất ổn định, và những thay đổi nhỏ ở đầu vào có thể tạo ra biến động dữ dội ở đầu ra.

**Ví dụ cụ thể:**

```
v1 = [1, 0, 0]
v2 = [0, 1, 0]
v3 = [2, 1, 0]   # v3 = 2*v1 + v2
```

$v_1$ and $v_2$ độc lập tuyến tính -- không vector nào là bội số hay tổ hợp của vector kia. Nhưng $v_3 = 2 v_1 + v_2$, do đó $\lbrace v_1, v_2, v_3 \rbrace$ là một tập phụ thuộc tuyến tính. Cả ba vector này đều nằm trên mặt phẳng xy. Dù kết hợp chúng theo cách nào, bạn cũng không thể vươn tới điểm [0, 0, 1]. Bạn có ba vector nhưng chỉ có hai chiều tự do.

Trong một bộ dữ liệu: nếu `feature_3 = 2*feature_1 + feature_2`, việc thêm `feature_3` không mang lại bất kỳ thông tin mới nào cho mô hình. Tệ hơn, nó làm cho hệ phương trình chuẩn (normal equations) bị suy biến -- không tồn tại nghiệm duy nhất cho bộ trọng số.

### Cơ sở (Basis) và Hạng (Rank)

Cơ sở là một tập hợp tối thiểu gồm các vector độc lập tuyến tính có khả năng sinh ra toàn bộ không gian. Số lượng vector cơ sở chính là số chiều (dimension) của không gian đó.

Cơ sở chuẩn của không gian 3D là {[1,0,0], [0,1,0], [0,0,1]}. Tuy nhiên, bất kỳ ba vector độc lập tuyến tính nào trong không gian 3D cũng tạo thành một cơ sở hợp lệ. Việc chọn cơ sở thực chất là chọn hệ tọa độ.

Hạng (rank) của một ma trận = số cột độc lập tuyến tính = số hàng độc lập tuyến tính. Nếu $\text{rank} < \min(\text{rows}, \text{cols})$, ma trận bị thiếu hạng (rank-deficient). Điều này có nghĩa là:
- Hệ phương trình có vô số nghiệm (hoặc vô nghiệm)
- Thông tin bị mất mát trong quá trình biến đổi
- Ma trận không thể khả nghịch (không có ma trận nghịch đảo)

| Tình huống | Hạng (Rank) | Ý nghĩa đối với ML |
|-----------|------|---------------------|
| Đầy đủ hạng $(\text{rank} = \min(m, n))$ | Tối đa có thể | Khi số hàng lớn hơn hoặc bằng số cột (đầy đủ hạng cột), nghiệm bình phương tối thiểu là duy nhất. Khi số hàng ít hơn số cột, có vô số nghiệm khớp chính xác |
| Thiếu hạng $(\text{rank} < \min(m, n))$ | Dưới mức tối đa | Các đặc trưng bị dư thừa. Có vô số nghiệm trọng số. Cần sử dụng điều chuẩn (regularization) |
| Hạng 1 | 1 | Mọi cột đều là bản sao nhân tỉ lệ của một vector duy nhất. Toàn bộ dữ liệu nằm trên một đường thẳng |
| Gần thiếu hạng (các giá trị kỳ dị nhỏ) | Thấp về mặt số học | Ma trận có điều kiện xấu (ill-conditioned). Nhiễu rất nhỏ ở đầu vào cũng gây ra thay đổi lớn ở đầu ra. Hãy dùng cắt cụt SVD hoặc hồi quy Ridge |

### Phép chiếu (Projection)

Chiếu vector **a** lên vector **b** sẽ cho ra thành phần của **a** nằm theo phương của **b**:

```math
\mathop{\mathrm{proj}}_b(a) = \frac{a \cdot b}{b \cdot b} \, b
```

Phần dư $(a - \mathop{\mathrm{proj}}_b(a))$ sẽ vuông góc với $b$. Phép phân rã trực giao này là nền tảng của phương pháp khớp bình phương tối thiểu (least-squares fitting).

Phép chiếu xuất hiện ở khắp mọi nơi trong ML:
- Hồi quy tuyến tính tối thiểu hóa khoảng cách từ các điểm quan sát đến không gian cột -- nghiệm tìm được CHÍNH LÀ một phép chiếu
- PCA chiếu dữ liệu lên các phương có phương sai lớn nhất
- Cơ chế Attention trong Transformer tính toán phép chiếu của các truy vấn (queries) lên các khóa (keys)

```mermaid
graph LR
    subgraph Projection["Phép chiếu của a lên b"]
        direction TB
        O["Gốc tọa độ"] --> |"b (phương)"| B["b"]
        O --> |"a (ban đầu)"| A["a"]
        O --> |"proj_b(a)"| P["hình chiếu"]
        A -.-> |"phần dư (vuông góc)"| P
    end
```

**Ví dụ:** $a = [3, 4]$, $b = [1, 0]$

$\mathop{\mathrm{proj}}_b(a) = (3 \cdot 1 + 4 \cdot 0) / (1 \cdot 1 + 0 \cdot 0) \cdot [1, 0] = 3 \cdot [1, 0] = [3, 0]$

Phép chiếu này loại bỏ thành phần y. Đây chính là giảm chiều dữ liệu (dimensionality reduction) ở dạng đơn giản nhất -- vứt bỏ những chiều không gian mà bạn không quan tâm

### Quá trình Gram-Schmidt

Đây là quá trình chuyển đổi một tập hợp bất kỳ gồm các vector độc lập tuyến tính thành một cơ sở trực chuẩn (orthonormal basis). Trực chuẩn nghĩa là mọi vector đều có độ dài bằng 1 và từng cặp vector đều vuông góc với nhau.

Thuật toán:
1. Lấy vector đầu tiên, chuẩn hóa (normalize) nó về độ dài 1
2. Lấy vector thứ hai, trừ đi hình chiếu của nó lên vector thứ nhất, sau đó chuẩn hóa
3. Lấy vector thứ ba, trừ đi hình chiếu của nó lên tất cả các vector trước đó, sau đó chuẩn hóa
4. Lặp lại cho các vector còn lại

```
Đầu vào:  v1, v2, v3, ... (độc lập tuyến tính)

u1 = v1 / |v1|

w2 = v2 - (v2 dot u1) * u1
u2 = w2 / |w2|

w3 = v3 - (v3 dot u1) * u1 - (v3 dot u2) * u2
u3 = w3 / |w3|

Đầu ra: u1, u2, u3, ... (cơ sở trực chuẩn)
```

Đây chính là cách phân rã QR (QR decomposition) hoạt động bên dưới. Q là cơ sở trực chuẩn, còn R lưu giữ các hệ số chiếu. Phân rã QR được dùng trong:
- Giải hệ phương trình tuyến tính (ổn định hơn phép khử Gauss)
- Tính trị riêng (thuật toán QR)
- Hồi quy bình phương tối thiểu (phương pháp tính toán số tiêu chuẩn)

```figure
eigen-directions
```

## Thực hành xây dựng (Build It)

### Bước 1: Tự viết Vector từ đầu (Python)

```python
class Vector:
    def __init__(self, components):
        self.components = list(components)
        self.dim = len(self.components)

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.components, other.components)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.components, other.components)])

    def dot(self, other):
        return sum(a * b for a, b in zip(self.components, other.components))

    def magnitude(self):
        return sum(x**2 for x in self.components) ** 0.5

    def normalize(self):
        mag = self.magnitude()
        return Vector([x / mag for x in self.components])

    def cosine_similarity(self, other):
        return self.dot(other) / (self.magnitude() * other.magnitude())

    def __repr__(self):
        return f"Vector({self.components})"


a = Vector([1, 2, 3])
b = Vector([4, 5, 6])

print(f"a + b = {a + b}")
print(f"a · b = {a.dot(b)}")
print(f"|a| = {a.magnitude():.4f}")
print(f"độ tương đồng cosine = {a.cosine_similarity(b):.4f}")
```

### Bước 2: Tự viết Ma trận từ đầu (Python)

```python
class Matrix:
    def __init__(self, rows):
        self.rows = [list(row) for row in rows]
        self.shape = (len(self.rows), len(self.rows[0]))

    def __matmul__(self, other):
        if isinstance(other, Vector):
            return Vector([
                sum(self.rows[i][j] * other.components[j] for j in range(self.shape[1]))
                for i in range(self.shape[0])
            ])
        rows = []
        for i in range(self.shape[0]):
            row = []
            for j in range(other.shape[1]):
                row.append(sum(
                    self.rows[i][k] * other.rows[k][j]
                    for k in range(self.shape[1])
                ))
            rows.append(row)
        return Matrix(rows)

    def transpose(self):
        return Matrix([
            [self.rows[j][i] for j in range(self.shape[0])]
            for i in range(self.shape[1])
        ])

    def __repr__(self):
        return f"Matrix({self.rows})"


rotation_90 = Matrix([[0, -1], [1, 0]])
point = Vector([3, 1])

rotated = rotation_90 @ point
print(f"Ban đầu: {point}")
print(f"Sau khi xoay 90°: {rotated}")
```

### Bước 3: Tại sao điều này quan trọng với AI

```python
import random

random.seed(42)
weights = Matrix([[random.gauss(0, 0.1) for _ in range(3)] for _ in range(2)])
input_vector = Vector([1.0, 0.5, -0.3])

output = weights @ input_vector
print(f"Đầu vào (3D): {input_vector}")
print(f"Đầu ra (2D): {output}")
print("Đây chính là cách một tầng mạng nơ-ron hoạt động -- phép nhân ma trận.")
```

### Bước 4: Phiên bản Julia

```julia
a = [1.0, 2.0, 3.0]
b = [4.0, 5.0, 6.0]

println("a + b = ", a + b)
println("a · b = ", a ⋅ b)       # Julia hỗ trợ các toán tử ký tự unicode
println("|a| = ", √(a ⋅ a))
println("cosine = ", (a ⋅ b) / (√(a ⋅ a) * √(b ⋅ b)))

# Phép nhân ma trận với vector
W = [0.1 -0.2 0.3; 0.4 0.5 -0.1]
x = [1.0, 0.5, -0.3]
println("Wx = ", W * x)
println("Đây là một tầng mạng nơ-ron.")
```

### Bước 5: Độc lập tuyến tính và Phép chiếu từ đầu (Python)

```python
def is_linearly_independent(vectors):
    n = len(vectors)
    dim = len(vectors[0].components)
    mat = Matrix([v.components[:] for v in vectors])
    rows = [row[:] for row in mat.rows]
    rank = 0
    for col in range(dim):
        pivot = None
        for row in range(rank, len(rows)):
            if abs(rows[row][col]) > 1e-10:
                pivot = row
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        scale = rows[rank][col]
        rows[rank] = [x / scale for x in rows[rank]]
        for row in range(len(rows)):
            if row != rank and abs(rows[row][col]) > 1e-10:
                factor = rows[row][col]
                rows[row] = [rows[row][j] - factor * rows[rank][j] for j in range(dim)]
        rank += 1
    return rank == n


def project(a, b):
    scalar = a.dot(b) / b.dot(b)
    return Vector([scalar * x for x in b.components])


def gram_schmidt(vectors):
    orthonormal = []
    for v in vectors:
        w = v
        for u in orthonormal:
            proj = project(w, u)
            w = w - proj
        if w.magnitude() < 1e-10:
            continue
        orthonormal.append(w.normalize())
    return orthonormal


v1 = Vector([1, 0, 0])
v2 = Vector([1, 1, 0])
v3 = Vector([1, 1, 1])
basis = gram_schmidt([v1, v2, v3])
for i, u in enumerate(basis):
    print(f"u{i+1} = {u}")
    print(f"  |u{i+1}| = {u.magnitude():.6f}")

print(f"u1 · u2 = {basis[0].dot(basis[1]):.6f}")
print(f"u1 · u3 = {basis[0].dot(basis[2]):.6f}")
print(f"u2 · u3 = {basis[1].dot(basis[2]):.6f}")
```

## Ứng dụng thực tế (Use It)

Bây giờ hãy làm điều tương tự với NumPy -- thư viện bạn sẽ thực sự dùng trong công việc thực tế:

```python
import numpy as np

a = np.array([1, 2, 3], dtype=float)
b = np.array([4, 5, 6], dtype=float)

print(f"a + b = {a + b}")
print(f"a · b = {np.dot(a, b)}")
print(f"|a| = {np.linalg.norm(a):.4f}")
print(f"cosine = {np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)):.4f}")

W = np.random.randn(2, 3) * 0.1
x = np.array([1.0, 0.5, -0.3])
print(f"Wx = {W @ x}")
```

### Hạng, Phép chiếu và Phân rã QR với NumPy

```python
import numpy as np

A = np.array([[1, 2], [2, 4]])
print(f"Hạng (Rank): {np.linalg.matrix_rank(A)}")

a = np.array([3, 4])
b = np.array([1, 0])
proj = (np.dot(a, b) / np.dot(b, b)) * b
print(f"Hình chiếu của {a} lên {b}: {proj}")

Q, R = np.linalg.qr(np.random.randn(3, 3))
print(f"Q là ma trận trực giao: {np.allclose(Q @ Q.T, np.eye(3))}")
print(f"R là ma trận tam giác trên: {np.allclose(R, np.triu(R))}")
```

### PyTorch -- Tensor chính là Vector có tích hợp Autodiff

```python
import torch

x = torch.randn(3, requires_grad=True)
y = torch.tensor([1.0, 0.0, 0.0])

similarity = torch.dot(x, y)
similarity.backward()

print(f"x = {x.data}")
print(f"y = {y.data}")
print(f"tích vô hướng = {similarity.item():.4f}")
print(f"d(dot)/dx = {x.grad}")
```

Đạo hàm (gradient) của tích vô hướng theo x chính là y. PyTorch đã tự động tính toán điều này. Mọi phép toán trong mạng nơ-ron đều được xây dựng từ những thao tác như thế này -- nhân ma trận, tích vô hướng, phép chiếu -- và cơ chế đạo hàm tự động (autodiff) sẽ theo dõi gradient xuyên suốt tất cả chúng.

Bạn vừa tự xây dựng từ đầu những gì NumPy làm chỉ trong một dòng lệnh. Giờ thì bạn đã hiểu rõ điều gì đang diễn ra bên dưới bề mặt.

## Đóng gói sản phẩm (Ship It)

Bài học này tạo ra:
- `outputs/prompt-linear-algebra-tutor.md` -- một câu lệnh (prompt) giúp trợ lý AI giảng dạy đại số tuyến tính thông qua trực giác hình học

## Kết nối với AI (Connections)

Mọi thứ trong bài học này đều kết nối trực tiếp với các thành phần cụ thể của AI hiện đại:

| Khái niệm | Nơi xuất hiện trong AI |
|---------|------------------|
| Tích vô hướng (Dot product) | Điểm chú ý (attention scores) trong Transformer, độ tương đồng cosine trong RAG |
| Phép nhân ma trận | Mọi tầng mạng nơ-ron, mọi phép biến đổi tuyến tính |
| Độc lập tuyến tính | Lựa chọn đặc trưng (feature selection), tránh hiện tượng đa cộng tuyến |
| Hạng (Rank) | Xác định hệ phương trình có nghiệm hay không, kỹ thuật LoRA (tinh chỉnh hạng thấp) |
| Phép chiếu | Hồi quy tuyến tính (chiếu lên không gian cột), phân tích thành phần chính PCA |
| Gram-Schmidt / QR | Các bộ giải toán học số, tính toán trị riêng |
| Cơ sở trực chuẩn | Tính toán số ổn định, các phép biến đổi làm trắng dữ liệu (whitening transforms) |

LoRA rất đáng được nhắc đến đặc biệt. Kỹ thuật này tinh chỉnh (fine-tune) các mô hình ngôn ngữ lớn bằng cách phân rã phần cập nhật trọng số thành các ma trận hạng thấp. Thay vì cập nhật trực tiếp một ma trận trọng số kích thước 4096x4096 (16 triệu tham số), LoRA chỉ cập nhật hai ma trận kích thước 4096x16 và 16x4096 (131 nghìn tham số). Ràng buộc hạng 16 có nghĩa là LoRA giả định phần cập nhật trọng số chỉ nằm trong một không gian con 16 chiều của không gian 4096 chiều đầy đủ. Đó chính là đại số tuyến tính đang phát huy sức mạnh thực sự.

## Bài tập

1. Cài đặt phương thức `Vector.angle_between(other)` 1. trả về góc (tính bằng độ) giữa hai vector
2. Tạo một ma trận co giãn 2D giúp nhân đôi tọa độ x và nhân ba tọa độ y, sau đó áp dụng nó lên vector [1, 1]
3. Cho trước 5 vector ngẫu nhiên giống như vector từ vựng (50 chiều), hãy tìm ra hai vector giống nhau nhất bằng độ tương đồng cosine
4. Kiểm chứng rằng đầu ra của thuật toán Gram-Schmidt thực sự trực chuẩn: kiểm tra xem mọi cặp vector có tích vô hướng bằng 0 và mọi vector đều có độ dài bằng 1 hay không
5. Tạo một ma trận 3x3 có hạng bằng 2. Kiểm tra lại bằng phương thức `rank()`. Sau đó giải thích xem các cột của ma trận này tạo thành đối tượng hình học gì.
6. Chiếu vector [1, 2, 3] lên vector [1, 1, 1]. Kết quả này biểu diễn điều gì về mặt hình học?


### Gợi ý

**Bài tập 1.** Bắt đầu từ hàm  `cosine_similarity`, giới hạn giá trị trong khoảng từ -1 đến 1, sau đó lấy hàm arccos và chuyển đổi từ radian sang độ. Kiểm tra xem `Vector([1, 0])` và  `Vector([0, 1])` gcó cho kết quả là 90 và một vector với chính nó có cho kết quả là 0 hay không.

**Bài tập 2.** Đặt hai hệ số co giãn lên đường chéo chính của ma trận 2x2 và đặt số 0 vào hai ô còn lại. Kết quả cho vector [1, 1] phải là [2, 3].

**Bài tập 3.** Tính độ tương đồng cosine cho từng cặp trong số 5 vector (tổng cộng 10 cặp) và giữ lại giá trị lớn nhất. Hãy kiểm tra vòng lặp của bạn trước với một vector so với chính nó, kết quả bắt buộc phải bằng 1.

**Bài tập 4.** Chạy  `gram_schmidt` trên ba vector độc lập tuyến tính, sau đó tính `dot`  cho từng cặp và `magnitude` cho từng vector. So sánh với một sai số cho phép như `1e-9`, vì số thực dấu phẩy động (floating point) sẽ không cho ra số 0 tuyệt đối.

**Bài tập 5.** Tạo hàng thứ ba hoặc cột thứ ba bằng tổng của hai hàng/cột đầu tiên để một phương bị lặp lại. Hàm `rank()` phải trả về 2, và khi đó các cột sẽ tạo thành một mặt phẳng đi qua gốc tọa độ.

**Bài tập 6.** Tính hệ số tỉ lệ $\frac{a \cdot b}{b \cdot b}$ rồi nhân với $b$, hoặc gọi hàm `project_onto`. Kiểm tra xem phần dư a trừ đi hình chiếu có tích vô hướng bằng 0 với [1, 1, 1] hay không.

## Thuật ngữ chính

| Thuật ngữ | Cách mọi người hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Vector | "Một mũi tên" | Một danh sách các con số biểu diễn một điểm hoặc một hướng trong không gian n chiều |
| Ma trận (Matrix) | "Một bảng các con số" | Một phép biến đổi ánh xạ các vector từ không gian này sang không gian khác |
| Tích vô hướng (Dot product) | "Nhân rồi cộng lại" | Thước đo mức độ thẳng hàng của hai vector -- cốt lõi của tìm kiếm tương đồng |
| Embedding | "Phép thuật AI nào đó" | Một vector đại diện cho ý nghĩa của một đối tượng (từ ngữ, hình ảnh, người dùng) |
| Độc lập tuyến tính | "Chúng không chồng chéo" | Không có vector nào trong tập hợp có thể viết dưới dạng tổ hợp của các vector khác |
| Hạng (Rank) | "Có bao nhiêu chiều" | Số lượng cột (hoặc hàng) độc lập tuyến tính trong một ma trận |
| Phép chiếu (Projection) | "Cái bóng" | Thành phần của một vector nằm theo phương của một vector khác |
| Cơ sở (Basis) | "Các trục tọa độ" | Một tập hợp tối thiểu các vector độc lập tuyến tính sinh ra toàn bộ không gian |
| Trực chuẩn (Orthonormal) | "Các vector đơn vị vuông góc" | Các vector đôi một vuông góc với nhau và mỗi vector đều có độ dài bằng 1 |

## Tóm tắt

| Công thức | Ý nghĩa |
|---------|---------|
| $a \cdot b = \sum_i a_i b_i$ | Tích vô hướng. Đo lường sự thẳng hàng và là cốt lõi của điểm chú ý (attention scores) cũng như độ tương đồng cosine |
| $\cos\theta = \frac{a \cdot b}{\lvert a\rvert \lvert b\rvert}$ | Góc giữa hai vector. Bằng 1 là cùng hướng, bằng 0 là trực giao (vuông góc) |
| $\lvert a\rvert = \sqrt{a \cdot a}$ | Độ lớn (chiều dài) của vector |
| $y = Ax, y_i = \sum_j A_{ij} x_j$ | Tích ma trận - vector. Một tầng mạng nơ-ron áp dụng phép này cho mọi đầu vào |
| $\text{proj}_b a = \frac{a \cdot b}{b \cdot b} b$ | Phép chiếu của $a$ lên $b$, phần thành phần của $a$ nằm dọc theo $b$ |
| $b^\perp = a - \text{proj}_b a$ | Thành phần của $a$ vuông góc với $b$, được dùng trong thuật toán Gram-Schmidt |
| $\text{rank}(A) \leq \min(m,n)$ | Hạng của ma trận, số cột độc lập tuyến tính. Quyết định xem hệ $Ax = b$ có nghiệm hay không |
| $\Delta W = BA$, $B$ is 4096×16, $A$ is 16×4096 | Cập nhật hạng thấp. LoRA thay thế bản cập nhật 4096×4096 (16 triệu tham số) bằng hai nhân tử hạng 16 (131 nghìn tham số) |
| Orthonormal basis: $\lvert v_i\rvert = 1, v_i \cdot v_j = 0$ | Các phép biến đổi ổn định và khả nghịch như làm trắng dữ liệu (whitening) và phân rã QR |
