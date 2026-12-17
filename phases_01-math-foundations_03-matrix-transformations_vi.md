# Phép biến đổi Ma trận (Matrix Transformations)

> Ma trận là một cỗ máy định hình lại không gian. Hiểu được nó làm gì với từng điểm, bạn sẽ hiểu được toàn bộ phép biến đổi.

**Loại bài:** Thực hành xây dựng (Build)
**Languages:** Python, Julia
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 01-02 (Trực giác Đại số tuyến tính, Các phép toán trên Vectơ & Ma trận)
**Time:** ~75 minutes

## Mục tiêu học tập

- Xây dựng các ma trận xoay (rotation), co giãn (scaling), trượt (shearing) và phản xạ (reflection), sau đó áp dụng chúng lên các điểm trong không gian 2D và 3D.
- Kết hợp nhiều phép biến đổi bằng phép nhân ma trận và kiểm chứng rằng thứ tự thực hiện có ảnh hưởng đến kết quả.
- Tính giá trị riêng (eigenvalues) và vectơ riêng (eigenvectors) của ma trận 2x2 từ phương trình đặc trưng.
- Giải thích lý do tại sao giá trị riêng quyết định các hướng của PCA, tính ổn định của mạng RNN và hành vi của phân cụm phổ (spectral clustering).

## Vấn đề đặt ra

Bạn đọc về PCA và thấy cụm từ "tìm các vectơ riêng của ma trận hiệp phương sai". Bạn đọc về tính ổn định của mô hình và thấy "kiểm tra xem tất cả các giá trị riêng có độ lớn nhỏ hơn 1 hay không". Bạn đọc về tăng cường dữ liệu (data augmentation) và thấy "áp dụng một phép xoay ngẫu nhiên". Tất cả những điều này đều trở nên vô nghĩa cho đến khi bạn hiểu được ma trận tác động lên không gian về mặt hình học như thế nào.

Ma trận không chỉ là những bảng số. Chúng là những cỗ máy không gian. Ma trận xoay làm quay các điểm. Ma trận co giãn kéo căng chúng ra. Ma trận trượt làm nghiêng chúng đi. Mọi phép biến đổi mà một mạng nơ-ron áp dụng lên dữ liệu đều là một trong những phép toán này hoặc là sự kết hợp của chúng. Bài học này sẽ cụ thể hóa các phép toán đó.

## Khái niệm

### Phép biến đổi dưới dạng ma trận

Mọi phép biến đổi tuyến tính trong không gian 2D đều có thể được viết dưới dạng một ma trận 2x2. Ma trận này cho bạn biết chính xác vị trí mới của các vectơ cơ sở [1, 0] và [0, 1] sau biến đổi. Mọi thứ khác đều suy ra từ đây.

```mermaid
graph LR
    subgraph Before["Cơ sở tiêu chuẩn"]
        e1["e1 = [1, 0] (dọc theo trục x))"]
        e2["e2 = [0, 1] (dọc theo trục y)"]
    end
    subgraph Transform["Ma trận M"]
        M["M = các cột là các vectơ cơ sở mới"]
    end
    subgraph After["Sau phép biến đổi M"]
        e1p["e1' = cơ sở x mới"]
        e2p["e2' = cơ sở y mới"]
    end
    e1 --> M --> e1p
    e2 --> M --> e2p
```

### Phép xoay (Rotation)

Phép xoay 2D một góc $\theta$ giữ nguyên khoảng cách và góc giữa các điểm. Nó di chuyển mọi điểm dọc theo một cung tròn.

```mermaid
graph LR
    subgraph Before["Trước khi xoay"]
        A["A(2, 1)"]
        B["B(0, 2)"]
    end
    subgraph Rot["Xoay 45 độ"]
        R["R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]"]
    end
    subgraph After["Sau khi xoay"]
        Ap["A'(0.71, 2.12)"]
        Bp["B'(-1.41, 1.41)"]
    end
    A --> R --> Ap
    B --> R --> Bp
```

Trong không gian 3D, bạn xoay quanh một trục. Mỗi trục có một ma trận xoay riêng:

```math
\begin{aligned}
R_z(\theta) &= \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix} \quad \text{Xoay quanh trục z-axis (x-y mặt phẳng, z giữ nguyên)} \\[6pt]
R_x(\theta) &= \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\theta & -\sin\theta \\ 0 & \sin\theta & \cos\theta \end{bmatrix} \quad \text{Xoay quanh trục x-axis (y-z mặt phẳng, x giữ nguyên)} \\[6pt]
R_y(\theta) &= \begin{bmatrix} \cos\theta & 0 & \sin\theta \\ 0 & 1 & 0 \\ -\sin\theta & 0 & \cos\theta \end{bmatrix} \quad \text{Xoay quanh trục y-axis (x-z mặt phẳng, y giữ nguyên)}
\end{aligned}
```

### Phép co giãn (Scaling)

Phép co giãn kéo dài hoặc nén lại dọc theo từng trục một cách độc lập.

```mermaid
graph LR
    subgraph Before["Trước khi co giãn"]
        A["A(2, 1)"]
        B["B(0, 2)"]
    end
    subgraph Scale["Co giãn sx=2, sy=0.5"]
        S["S = [[2, 0], [0, 0.5]]"]
    end
    subgraph After["Sau khi co giãn"]
        Ap["A'(4, 0.5)"]
        Bp["B'(0, 1)"]
    end
    A --> S --> Ap
    B --> S --> Bp
```

### Phép trượt (Shearing)

Phép trượt làm nghiêng một trục trong khi giữ cố định trục còn lại. Nó biến hình chữ nhật thành hình bình hành.

```mermaid
graph LR
    subgraph Before["Trước khi trượt"]
        A["A(1, 0)"]
        B["B(0, 1)"]
    end
    subgraph Shear["Trượt theo phương x, k=1"]
        Sh["Shx = [[1, k], [0, 1]]"]
    end
    subgraph After["Sau khi trượt"]
        Ap["A(1, 0) không đổi"]
        Bp["B'(1, 1) bị dịch chuyển"]
    end
    A --> Sh --> Ap
    B --> Sh --> Bp
```

Các ma trận trượt:
- `Shx = [[1, k], [0, 1]]` dịch chuyển $x$ một lượng bằng $k \cdot y$
- `Shy = [[1, 0], [k, 1]]` dịch chuyển $y$ một lượng bằng $k \cdot x$

### Phép phản xạ (Reflection)

Phép phản xạ lấy đối xứng các điểm qua một trục hoặc một đường thẳng.

```mermaid
graph LR
    subgraph Before["Trước khi phản xạ"]
        A["A(2, 1)"]
    end
    subgraph Reflect["Phản xạ qua trục y"]
        R["[[-1, 0], [0, 1]]"]
    end
    subgraph After["Sau khi phản xạ"]
        Ap["A'(-2, 1)"]
    end
    A --> R --> Ap
```

Các ma trận phản xạ:
- Phản xạ qua trục y: `[[-1, 0], [0, 1]]`
- Phản xạ qua trục x: `[[1, 0], [0, -1]]`

### Phép hợp thành: xâu chuỗi các phép biến đổi (Composition)

Áp dụng phép biến đổi A rồi đến B cũng giống như nhân hai ma trận của chúng với nhau: `result = B @ A @ point`. Thứ tự thực hiện rất quan trọng. Xoay rồi co giãn sẽ cho kết quả khác với co giãn rồi xoay.

```mermaid
graph LR
    subgraph Path1["Xoay 90 độ rồi Co giãn (2, 0.5)"]
        P1["(1, 0)"] -->|"Xoay 90"| P2["(0, 1)"] -->|"Co giãn"| P3["(0, 0.5)"]
    end
```

Ma trận hợp thành: `S @ R = [[0, -2], [0.5, 0]]`

```mermaid
graph LR
    subgraph Path2["Co giãn (2, 0.5) rồi Xoay 90 độ"]
        Q1["(1, 0)"] -->|"Co giãn"| Q2["(2, 0)"] -->|"Xoay 90"| Q3["(0, 2)"]
    end
```

Ma trận hợp thành: `R @ S = [[0, -0.5], [2, 0]]`

Kết quả hoàn toàn khác nhau. Phép nhân ma trận không có tính chất giao hoán.

### Giá trị riêng và vectơ riêng (Eigenvalues & Eigenvectors)

Hầu hết các vectơ đều bị đổi hướng khi chịu tác động của một ma trận. Vectơ riêng là trường hợp đặc biệt: ma trận chỉ co giãn chúng chứ không bao giờ làm xoay hướng của chúng. Hệ số co giãn đó chính là giá trị riêng.

```
A @ v = lambda * v

v là vectơ riêng (phương được giữ nguyên)
lambda là giá trị riêng (mức độ kéo giãn của vectơ)

Ví dụ: A = | 2  1 |
           | 1  2 |

Vectơ riêng [1, 1] với giá trị riêng 3:
  A @ [1,1] = [3, 3] = 3 * [1, 1]     (cùng hướng, giãn ra 3 lần)

Vectơ riêng [1, -1] với giá trị riêng 1:
  A @ [1,-1] = [1, -1] = 1 * [1, -1]  (cùng hướng, giữ nguyên độ dài)
```

Ma trận này kéo giãn không gian gấp 3 lần dọc theo phương [1, 1] và giữ nguyên phương [1, -1]. Mọi hướng khác đều là sự kết hợp của hai hướng này.

### Phân rã trị riêng (Eigendecomposition)

Nếu một ma trận có $n$ vectơ riêng độc lập tuyến tính, nó có thể được phân rã thành:

```
A = V @ D @ V^(-1)

V = ma trận có các cột là các vectơ riêng
D = ma trận đường chéo chứa các giá trị riêng
V^(-1) = ma trận nghịch đảo của V

Điều này có nghĩa là: xoay sang hệ tọa độ vectơ riêng, co giãn dọc theo từng trục, rồi xoay ngược trở lại.
```

### Tại sao giá trị riêng lại quan trọng

**PCA (Phân tích thành phần chính).** Các vectơ riêng của ma trận hiệp phương sai chính là các thành phần chính. Các giá trị riêng cho biết mỗi thành phần giữ lại bao nhiêu phương sai (thông tin). Sắp xếp theo giá trị riêng giảm dần, giữ lại $k$ thành phần đầu tiên, và bạn đã thực hiện xong việc giảm chiều dữ liệu.

**Tính ổn định (Stability).** Trong các mạng hồi quy (RNN) và các hệ thống động lực học, các giá trị riêng có độ lớn > 1 sẽ khiến đầu ra bùng nổ. Độ lớn < 1 sẽ khiến chúng tiêu biến. Đây chính là vấn đề bùng nổ/tiêu biến gradient (vanishing/exploding gradient) được tóm gọn trong một câu.

**Các phương pháp phổ (Spectral methods).** Mạng nơ-ron đồ thị (GNN) sử dụng các giá trị riêng của ma trận kề. Phân cụm phổ sử dụng các giá trị riêng của ma trận Laplacian. Các vectơ riêng sẽ hé lộ cấu trúc của đồ thị.

### Định thức là hệ số co giãn thể tích

Định thức (determinant) của một ma trận biến đổi cho biết nó làm thay đổi diện tích (trong 2D) hoặc thể tích (trong 3D) bao nhiêu lần.

```
det = 1:   diện tích được bảo toàn (phép xoay)
det = 2:   diện tích tăng gấp đôi
det = 0:   không gian bị ép xuống chiều thấp hơn (ma trận suy biến / singular)
det = -1:  diện tích được bảo toàn nhưng hướng bị lật ngược (phép phản xạ)

| det(Rotation) | = 1        (always)
| det(Scale sx, sy) | = sx * sy
| det(Shear) | = 1           (bảo toàn diện tích)
| det(Reflection) | = -1     (lật ngược hướng)
```

```figure
matrix-transform
```

## Thực hành xây dựng (Build It)

### Bước 1: Xây dựng các ma trận biến đổi từ đầu (Python)

```python
import math

def rotation_2d(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s], [s, c]]

def scaling_2d(sx, sy):
    return [[sx, 0], [0, sy]]

def shearing_2d(kx, ky):
    return [[1, kx], [ky, 1]]

def reflection_x():
    return [[1, 0], [0, -1]]

def reflection_y():
    return [[-1, 0], [0, 1]]

def mat_vec_mul(matrix, vector):
    return [
        sum(matrix[i][j] * vector[j] for j in range(len(vector)))
        for i in range(len(matrix))
    ]

def mat_mul(a, b):
    rows_a, cols_b = len(a), len(b[0])
    cols_a = len(a[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(cols_a)) for j in range(cols_b)]
        for i in range(rows_a)
    ]

point = [1.0, 0.0]
angle = math.pi / 4

rotated = mat_vec_mul(rotation_2d(angle), point)
print(f"Xoay (1,0) góc 45 độ: ({rotated[0]:.4f}, {rotated[1]:.4f})")

scaled = mat_vec_mul(scaling_2d(2, 3), [1.0, 1.0])
print(f"Co giãn (1,1) theo (2,3): ({scaled[0]:.1f}, {scaled[1]:.1f})")

sheared = mat_vec_mul(shearing_2d(1, 0), [1.0, 1.0])
print(f"Trượt (1,1) kx=1: ({sheared[0]:.1f}, {sheared[1]:.1f})")

reflected = mat_vec_mul(reflection_y(), [2.0, 1.0])
print(f"Phản xạ (2,1) qua trục y: ({reflected[0]:.1f}, {reflected[1]:.1f})")
```

### Bước 2: Kết hợp các phép biến đổi

```python
R = rotation_2d(math.pi / 2)
S = scaling_2d(2, 0.5)

rotate_then_scale = mat_mul(S, R)
scale_then_rotate = mat_mul(R, S)

point = [1.0, 0.0]
result1 = mat_vec_mul(rotate_then_scale, point)
result2 = mat_vec_mul(scale_then_rotate, point)

print(f"Xoay 90 độ rồi co giãn: ({result1[0]:.2f}, {result1[1]:.2f})")
print(f"Co giãn rồi xoay 90 độ: ({result2[0]:.2f}, {result2[1]:.2f})")
print(f"Có giống nhau không? {result1 == result2}")
```

### Bước 3: Tính giá trị riêng từ đầu (ma trận 2x2)

Đối với ma trận 2x2 `[[a, b], [c, d]]`, các giá trị riêng là nghiệm của phương trình đặc trưng: $\lambda^2 - (a+d)\lambda + (ad - bc) = 0$.

```python
def eigenvalues_2x2(matrix):
    a, b = matrix[0]
    c, d = matrix[1]
    trace = a + d
    det = a * d - b * c
    discriminant = trace ** 2 - 4 * det
    if discriminant < 0:
        real = trace / 2
        imag = (-discriminant) ** 0.5 / 2
        return (complex(real, imag), complex(real, -imag))
    sqrt_disc = discriminant ** 0.5
    return ((trace + sqrt_disc) / 2, (trace - sqrt_disc) / 2)

def eigenvector_2x2(matrix, eigenvalue):
    a, b = matrix[0]
    c, d = matrix[1]
    if abs(b) > 1e-10:
        v = [b, eigenvalue - a]
    elif abs(c) > 1e-10:
        v = [eigenvalue - d, c]
    else:
        if abs(a - eigenvalue) < 1e-10:
            v = [1, 0]
        else:
            v = [0, 1]
    mag = (v[0] ** 2 + v[1] ** 2) ** 0.5
    return [v[0] / mag, v[1] / mag]

A = [[2, 1], [1, 2]]
vals = eigenvalues_2x2(A)
print(f"Matrix: {A}")
print(f"Giá trị riêng: {vals[0]:.4f}, {vals[1]:.4f}")

for val in vals:
    vec = eigenvector_2x2(A, val)
    result = mat_vec_mul(A, vec)
    scaled = [val * vec[0], val * vec[1]]
    print(f"  lambda={val:.1f}, v={[round(x,4) for x in vec]}")
    print(f"    A@v = {[round(x,4) for x in result]}")
    print(f"    l*v = {[round(x,4) for x in scaled]}")
```

### Bước 4: Định thức là hệ số co giãn thể tích

```python
def det_2x2(matrix):
    return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

print(f"det(xoay 45 độ)  = {det_2x2(rotation_2d(math.pi/4)):.4f}")
print(f"det(co giãn 2,3) = {det_2x2(scaling_2d(2, 3)):.1f}")
print(f"det(trượt kx=1)  = {det_2x2(shearing_2d(1, 0)):.1f}")
print(f"det(phản xạ y)   = {det_2x2(reflection_y()):.1f}")

singular = [[1, 2], [2, 4]]
print(f"det(suy biến)    = {det_2x2(singular):.1f}")
print("Ma trận suy biến: các cột tỷ lệ với nhau, không gian bị ép thành một đường thẳng.")
```

## Ứng dụng thực tế (Use It)

NumPy xử lý tất cả các phép toán này bằng các hàm được tối ưu hóa.

```python
import numpy as np

theta = np.pi / 4
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])

point = np.array([1.0, 0.0])
print(f"Xoay (1,0) góc 45 độ: {R @ point}")

S = np.diag([2.0, 3.0])
composed = S @ R
print(f"Co giãn(2,3) sau khi Xoay(45): {composed @ point}")

A = np.array([[2, 1], [1, 2]], dtype=float)
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"\Giá trị riêng: {eigenvalues}")
print(f"Vectơ riêng (các cột):\n{eigenvectors}")

for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    lam = eigenvalues[i]
    print(f"  A @ v{i} = {A @ v}, lambda * v{i} = {lam * v}")

print(f"\ndet(R) = {np.linalg.det(R):.4f}")
print(f"det(S) = {np.linalg.det(S):.1f}")

B = np.array([[3, 1], [0, 2]], dtype=float)
vals, vecs = np.linalg.eig(B)
D = np.diag(vals)
V = vecs
reconstructed = V @ D @ np.linalg.inv(V)
print(f"\nPhân rã trị riêng A = V @ D @ V^-1:")
print(f"Ma trận gốc:\n{B}")
print(f"Ma trận tái tạo:\n{reconstructed}")
```

### Xoay trong không gian 3D với NumPy

```python
def rotation_3d_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def rotation_3d_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

point_3d = np.array([1.0, 0.0, 0.0])
rotated_z = rotation_3d_z(np.pi / 2) @ point_3d
rotated_x = rotation_3d_x(np.pi / 2) @ point_3d

print(f"\nĐiểm 3D: {point_3d}")
print(f"Xoay 90 độ quanh trục z: {np.round(rotated_z, 4)}")
print(f"Xoay 90 độ quanh trục x: {np.round(rotated_x, 4)}")
```

## Tổng kết (Ship It)

Bài học này xây dựng nền tảng hình học cho PCA (Giai đoạn 2) và phân tích trọng số mạng nơ-ron. Đoạn mã tính giá trị riêng/vectơ riêng được xây dựng ở đây chính là thuật toán cốt lõi đằng sau việc giảm chiều dữ liệu, phân cụm phổ và phân tích tính ổn định trong các hệ thống Học máy (ML) thực tế.

## Bài tập

1. Áp dụng các phép xoay, co giãn và trượt lên một hình vuông đơn vị (có các đỉnh tại [0,0], [1,0], [1,1], [0,1]). In ra tọa độ các đỉnh sau biến đổi cho từng trường hợp. Kiểm chứng rằng phép xoay bảo toàn khoảng cách giữa các đỉnh.

2. Tìm các giá trị riêng của ma trận [[4, 2], [1, 3]] bằng cách tính tay thông qua phương trình đặc trưng. Sau đó kiểm tra lại bằng hàm tự viết từ đầu của bạn và bằng NumPy.

3. Tạo một phép hợp thành gồm ba phép biến đổi (xoay 30 độ, co giãn theo [1.5, 0.8], trượt với kx=0.3) và áp dụng nó lên 8 điểm nằm trên một đường tròn. In ra tọa độ trước và sau biến đổi. Tính định thức của ma trận hợp thành và kiểm chứng rằng nó bằng tích của các định thức thành phần.

### Gợi ý

**Bài tập 1.** Áp dụng `rotation_2d`, `scaling_2d`, và `shearing_2d`  lên từng đỉnh bằng hàm `mat_vec_mul`. Đối với phép xoay, tính độ dài 4 cạnh và 2 đường chéo trước và sau khi xoay; từng giá trị phải giữ nguyên không đổi.

**Bài tập 2.** Viết phương trình đặc trưng $\lambda^2 - (\text{trace})\lambda + \det = 0$ và giải phương trình đó. Kiểm tra xem tổng hai nghiệm có bằng vết của ma trận (trace = 7) và tích hai nghiệm có bằng định thức (det = 10) hay không, sau đó đối chiếu với hàm `eigenvalues_2x2` và `np.linalg.eigvals`.

**Bài tập 3.** Xây dựng ba ma trận, sử dụng `shearing_2d(0.3, 0)` cho phép trượt, nhân chúng với nhau bằng `mat_mul` theo đúng thứ tự áp dụng, rồi áp dụng kết quả lên 8 điểm $(\cos\theta, \sin\theta)$. Phép xoay có định thức bằng 1 và phép trượt có định thức bằng 1, do đó `det_2x2` của ma trận hợp thành phải bằng $1.5 \times 0.8 = 1.2$.

## Thuật ngữ chính

| Thuật ngữ | Cách nói thông thường | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Rotation matrix (Ma trận xoay) | "Làm quay mọi thứ" | Một ma trận trực giao di chuyển các điểm dọc theo các cung tròn trong khi vẫn bảo toàn khoảng cách và góc. Định thức luôn bằng 1 |
| Scaling matrix (Ma trận co giãn) | "Làm mọi thứ to ra" | Một ma trận đường chéo kéo giãn hoặc nén lại một cách độc lập dọc theo từng trục. Định thức bằng tích của các hệ số co giãn |
| Shearing matrix (Ma trận trượt) | "Làm nghiêng mọi thứ" | Một ma trận dịch chuyển một tọa độ tỷ lệ thuận với tọa độ kia, biến hình chữ nhật thành hình bình hành. Định thức bằng 1 |
| Reflection (Phép phản xạ) | "Soi gương mọi thứ" | Một ma trận lật ngược không gian qua một trục hoặc một mặt phẳng. Định thức bằng -1. |
| Composition (Phép hợp thành) | "Làm hai việc cùng lúc" | Nhân các ma trận biến đổi với nhau để xâu chuỗi các thao tác. Thứ tự rất quan trọng: B @ A nghĩa là áp dụng A trước, sau đó mới đến B |
| Eigenvector (Vectơ riêng) | "Hướng đặc biệt" | Một phương mà ma trận chỉ làm co giãn chứ không bao giờ làm xoay. Là "dấu vân tay" của phép biến đổi |
| Eigenvalue (Giá trị riêng) | "Mức độ kéo giãn" | Hệ số vô hướng mà ma trận dùng để co giãn vectơ riêng của nó. Có thể là số âm (đảo chiều) hoặc số phức (xoay) |
| Eigendecomposition (Phân rã trị riêng) | "Tách rời ma trận" | Viết một ma trận dưới dạng $V D V^{-1}$, tách nó thành các hướng và độ lớn co giãn cơ bản |
| Determinant (Định thức) | "Một con số từ ma trận" | Hệ số mà phép biến đổi dùng để co giãn diện tích (2D) hoặc thể tích (3D). Bằng 0 nghĩa là phép biến đổi không thể đảo ngược |
| Characteristic equation (Phương trình đặc trưng) | "Nơi sinh ra giá trị riêng" | $\det(A - \lambda I) = 0$. Đa thức có các nghiệm chính là các giá trị riêng |

## Đọc thêm

- [3Blue1Brown: Linear Transformations](https://www.3blue1brown.com/lessons/linear-transformations) -- trực giác hình ảnh về cách ma trận định hình lại không gian
- [3Blue1Brown: Eigenvectors and Eigenvalues](https://www.3blue1brown.com/lessons/eigenvalues) -- lời giải thích trực quan hay nhất về ý nghĩa hình học của vectơ riêng
- [MIT 18.06 Lecture 21: Eigenvalues and Eigenvectors](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) -- bài giảng kinh điển của giáo sư Gilbert Strang
