# Hệ phương trình tuyến tính

> Giải $Ax = b$ là bài toán lâu đời nhất trong toán học mà vẫn đang vận hành mạng nơ-ron của bạn.

**Loại:** Build (Xây dựng)
**Ngôn ngữ:** Python, TypeScript
**Điều kiện tiên quyết:** Giai đoạn 1, các Bài 01 (Trực giác đại số tuyến tính), 02 (Vector & Ma trận), 03 (Phép biến đổi ma trận)
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Giải $Ax = b$ bằng phép khử Gauss với pivot từng phần (partial pivoting) và thế ngược
- Phân tách ma trận bằng các phân tích LU, QR và Cholesky, đồng thời giải thích khi nào mỗi loại là phù hợp
- Suy ra hệ phương trình chuẩn (normal equations) cho bài toán bình phương tối thiểu và nối chúng với hồi quy tuyến tính và hồi quy ridge
- Chẩn đoán các hệ có điều kiện kém (ill-conditioned) bằng số điều kiện và áp dụng điều chuẩn (regularization) để ổn định chúng

## Vấn đề

Mỗi lần bạn huấn luyện một mô hình hồi quy tuyến tính, bạn đang giải một hệ phương trình tuyến tính. Mỗi lần bạn tính một phép khớp bình phương tối thiểu, bạn đang giải một hệ phương trình tuyến tính. Mỗi lần một lớp mạng nơ-ron tính `y = Wx + b`, nó đang tính một vế của một hệ phương trình tuyến tính. Khi bạn thêm điều chuẩn, bạn đang sửa đổi hệ đó. Khi bạn dùng quá trình Gauss (Gaussian process), bạn đang phân tách một ma trận. Khi bạn nghịch đảo ma trận hiệp phương sai để tính khoảng cách Mahalanobis, bạn đang giải một hệ phương trình tuyến tính.

Phương trình $Ax = b$ xuất hiện ở khắp mọi nơi. $A$ là ma trận các hệ số đã biết. $b$ là vector các kết quả đã biết. $x$ là vector các ẩn mà bạn muốn tìm. Trong hồi quy tuyến tính, $A$ là ma trận dữ liệu của bạn, $b$ là vector mục tiêu, và $x$ là vector trọng số. Toàn bộ mô hình rút gọn thành: tìm $x$ sao cho $Ax$ càng gần $b$ càng tốt.

Bài học này tự xây dựng từ con số không mọi phương pháp chính để giải phương trình đó. Bạn sẽ hiểu vì sao có phương pháp nhanh còn phương pháp khác ổn định, vì sao có phương pháp chỉ dùng được cho hệ vuông còn phương pháp khác xử lý được cả hệ quá xác định, và vì sao số điều kiện của ma trận quyết định liệu nghiệm của bạn có ý nghĩa gì hay không.

## Khái niệm

### Ý nghĩa hình học của Ax = b

Một hệ phương trình tuyến tính có một cách lý giải hình học. Mỗi phương trình định nghĩa một siêu phẳng. Nghiệm là điểm (hoặc tập điểm) nơi tất cả các siêu phẳng gặp nhau.

```
2x + y = 5          Hai đường thẳng trong mặt phẳng 2D.
x - y  = 1          Chúng cắt nhau tại x=2, y=1.
```

```mermaid
graph LR
    A["2x + y = 5"] --- S["Nghiệm: (2, 1)"]
    B["x - y = 1"] --- S
```

Ba điều có thể xảy ra:

```mermaid
graph TD
    subgraph "Một nghiệm"
        A1["Các đường thẳng cắt nhau tại một điểm duy nhất"]
    end
    subgraph "Vô nghiệm"
        A2["Các đường thẳng song song — không có giao điểm"]
    end
    subgraph "Vô số nghiệm"
        A3["Các đường thẳng trùng nhau — mọi điểm đều là nghiệm"]
    end
```

Ở dạng ma trận, "một nghiệm" nghĩa là $A$ khả nghịch. "Vô nghiệm" nghĩa là hệ không nhất quán. "Vô số nghiệm" nghĩa là $A$ có không gian hạt nhân (null space). Phần lớn các bài toán ML rơi vào nhóm "không có nghiệm chính xác" vì bạn có nhiều phương trình (điểm dữ liệu) hơn ẩn (tham số). Đó chính là lúc bình phương tối thiểu xuất hiện.

### Góc nhìn cột và góc nhìn hàng

Có hai cách để đọc $Ax = b$.

**Góc nhìn hàng.** Mỗi hàng của $A$ định nghĩa một phương trình. Mỗi phương trình là một siêu phẳng. Nghiệm là nơi chúng cùng gặp nhau.

**Góc nhìn cột.** Mỗi cột của $A$ là một vector. Câu hỏi trở thành: tổ hợp tuyến tính nào của các cột của $A$ tạo ra $b$?

```
A = | 2  1 |    b = | 5 |
    | 1 -1 |        | 1 |

Góc nhìn hàng: giải đồng thời 2x + y = 5 và x - y = 1.

Góc nhìn cột: tìm x1, x2 sao cho:
  x1 * [2, 1] + x2 * [1, -1] = [5, 1]
  2 * [2, 1] + 1 * [1, -1] = [4+1, 2-1] = [5, 1]   kiểm tra.
```

Góc nhìn cột là nền tảng hơn. Nếu $b$ nằm trong không gian cột của $A$ thì hệ có nghiệm. Nếu $b$ không nằm trong đó, bạn đi tìm điểm gần nhất trong không gian cột. Điểm gần nhất đó chính là nghiệm bình phương tối thiểu.

### Phép khử Gauss

Phép khử Gauss biến $Ax = b$ thành một hệ tam giác trên $Ux = c$ mà bạn giải bằng cách thế ngược. Đây là phương pháp trực tiếp nhất.

Thuật toán:

```
1. Với mỗi cột k (cột pivot):
   a. Tìm phần tử lớn nhất trong cột k tại hàng k hoặc bên dưới (pivot từng phần).
   b. Đổi hàng đó với hàng k.
   c. Với mỗi hàng i bên dưới k:
      - Tính hệ số nhân m = A[i][k] / A[k][k]
      - Trừ m lần hàng k khỏi hàng i.
2. Thế ngược: giải từ phương trình cuối cùng trở lên.
```

Ví dụ:

```
Ban đầu:
| 2  1  1 | 8 |       R2 = R2 - (2)R1     | 2  1   1 |  8 |
| 4  3  3 |20 |  -->  R3 = R3 - (1)R1 --> | 0  1   1 |  4 |
| 2  3  1 |12 |                            | 0  2   0 |  4 |

                       R3 = R3 - (2)R2     | 2  1   1 |  8 |
                                       --> | 0  1   1 |  4 |
                                           | 0  0  -2 | -4 |

Thế ngược:
  -2 * x3 = -4    -->  x3 = 2
  x2 + 2  = 4     -->  x2 = 2
  2*x1 + 2 + 2 = 8 --> x1 = 2
```

Phép khử Gauss tốn $O(n^3)$ phép toán. Với một hệ $1000 \times 1000$, đó là khoảng một tỷ phép toán dấu phẩy động. Nhanh, nhưng bạn có thể làm tốt hơn nếu cần giải nhiều hệ với cùng ma trận $A$.

### Pivot từng phần: vì sao nó quan trọng

Nếu không có pivot, phép khử Gauss có thể thất bại hoặc cho ra kết quả rác. Nếu phần tử pivot bằng 0, bạn chia cho 0. Nếu nó nhỏ, bạn khuếch đại sai số làm tròn.

```
Pivot xấu:                       Có pivot từng phần:
| 0.001  1 | 1.001 |            Đổi hàng trước:
| 1      1 | 2     |            | 1      1 | 2     |
                                 | 0.001  1 | 1.001 |
m = 1/0.001 = 1000              m = 0.001/1 = 0.001
R2 = R2 - 1000*R1               R2 = R2 - 0.001*R1
| 0.001  1     | 1.001   |      | 1      1     | 2     |
| 0     -999   | -999.0  |      | 0      0.999 | 0.999 |

x2 = 1.000 (đúng)               x2 = 1.000 (đúng)
x1 = (1.001 - 1)/0.001          x1 = (2 - 1)/1 = 1.000 (đúng)
   = 0.001/0.001 = 1.000        Ổn định vì hệ số nhân nhỏ.
```

Trong số học dấu phẩy động với độ chính xác hữu hạn, phiên bản không pivot có thể mất các chữ số có nghĩa. Pivot từng phần luôn chọn pivot lớn nhất hiện có để giảm thiểu sai số bị khuếch đại.

### Phân tích LU

Phân tích LU phân tách $A$ thành ma trận tam giác dưới $L$ và ma trận tam giác trên $U$: $A = LU$. Ma trận $L$ lưu các hệ số nhân từ phép khử Gauss. Ma trận $U$ là kết quả của phép khử.

```
A = L @ U

| 2  1  1 |   | 1  0  0 |   | 2  1   1 |
| 4  3  3 | = | 2  1  0 | @ | 0  1   1 |
| 2  3  1 |   | 1  2  1 |   | 0  0  -2 |
```

Vì sao phải phân tích thay vì chỉ khử? Bởi vì khi đã có $L$ và $U$, việc giải $Ax = b$ với bất kỳ $b$ mới nào chỉ tốn $O(n^2)$:

```math
\begin{aligned}
Ax &= b \\
LUx &= b \\
&\text{Let } y = Ux\text{:} \\
Ly &= b \quad \text{(forward substitution, } O(n^2)\text{)} \\
Ux &= y \quad \text{(back substitution, } O(n^2)\text{)}
\end{aligned}
```

Chi phí $O(n^3)$ được trả một lần trong lúc phân tích. Mọi lần giải sau đó đều chỉ tốn $O(n^2)$. Nếu bạn cần giải 1000 hệ với cùng $A$ nhưng khác các vector $b$, LU tiết kiệm cho bạn một hệ số 1000/3 trong tổng công việc.

Với pivot từng phần, bạn thu được $PA = LU$ trong đó $P$ là ma trận hoán vị ghi lại các lần đổi hàng.

### Phân tích QR

Phân tích QR phân tách $A$ thành ma trận trực giao $Q$ và ma trận tam giác trên $R$: $A = QR$.

Ma trận trực giao có tính chất $Q^T Q = I$. Các cột của nó là những vector trực chuẩn. Nhân với $Q$ bảo toàn độ dài và góc.

```
A = Q @ R

Q có các cột trực chuẩn: Q^T Q = I
R là ma trận tam giác trên

Để giải Ax = b:
  QRx = b
  Rx = Q^T b    (chỉ cần nhân với Q^T, không cần nghịch đảo)
  Thế ngược để được x.
```

QR ổn định về mặt số học hơn LU khi giải các bài toán bình phương tối thiểu. Quá trình Gram-Schmidt dựng $Q$ theo từng cột:

```
Cho các cột a1, a2, ... của A:

q1 = a1 / ||a1||

q2 = a2 - (a2 . q1) * q1        (trừ hình chiếu lên q1)
q2 = q2 / ||q2||                (chuẩn hóa)

q3 = a3 - (a3 . q1) * q1 - (a3 . q2) * q2
q3 = q3 / ||q3||

R[i][j] = qi . aj    for i <= j
```

Mỗi bước loại bỏ thành phần dọc theo tất cả các vector $q$ trước đó, chỉ để lại hướng trực giao mới.

### Phân tích Cholesky

Khi $A$ đối xứng ($A = A^T$) và xác định dương (mọi giá trị riêng đều dương), bạn có thể phân tách nó thành $A = L L^T$ với $L$ là ma trận tam giác dưới. Đây là phân tích Cholesky.

```
A = L @ L^T

| 4  2 |   | 2  0 |   | 2  1 |
| 2  5 | = | 1  2 | @ | 0  2 |

L[i][i] = sqrt(A[i][i] - sum(L[i][k]^2 for k < i))
L[i][j] = (A[i][j] - sum(L[i][k]*L[j][k] for k < j)) / L[j][j]    for i > j
```

Cholesky nhanh gấp đôi LU và chỉ cần một nửa bộ nhớ. Nó chỉ dùng được cho ma trận đối xứng xác định dương, nhưng loại ma trận này xuất hiện liên tục:

- Ma trận hiệp phương sai là đối xứng nửa xác định dương (sẽ xác định dương khi có điều chuẩn).
- Ma trận kernel trong quá trình Gauss là đối xứng xác định dương.
- Ma trận Hessian của một hàm lồi tại điểm cực tiểu là đối xứng xác định dương.
- $A^T A$ thì luôn là đối xứng nửa xác định dương.

Trong quá trình Gauss, bạn phân tách ma trận kernel $K$ bằng Cholesky, rồi giải $K \alpha = y$ để thu được giá trị trung bình dự đoán. Hệ số Cholesky cũng cho bạn log-determinant dùng cho marginal likelihood: $\log \det(K) = 2 \sum \log(\mathop{\mathrm{diag}}(L))$.

### Bình phương tối thiểu: khi Ax = b không có nghiệm chính xác

Nếu $A$ có kích thước $m \times n$ với $m > n$ (nhiều phương trình hơn ẩn), hệ là quá xác định. Không có nghiệm chính xác. Thay vào đó, bạn cực tiểu hóa sai số bình phương:

```
cực tiểu hóa ||Ax - b||^2

Đây chính là tổng bình phương các phần dư:
  sum((A[i,:] @ x - b[i])^2 for i in range(m))
```

Nghiệm cực tiểu thỏa mãn hệ phương trình chuẩn:

```math
A^T A x = A^T b
```

Cách suy ra: khai triển $\lVert Ax - b \rVert^2 = (Ax - b)^T (Ax - b) = x^T A^T A x - 2 x^T A^T b + b^T b$. Lấy gradient theo $x$ và đặt nó bằng 0: $2 A^T A x - 2 A^T b = 0$.

```
Hệ ban đầu (quá xác định, 4 phương trình, 2 ẩn):
| 1  1 |         | 3 |
| 1  2 | x     = | 5 |       Không có x nào thỏa mãn đồng thời cả 4 phương trình.
| 1  3 |         | 6 |
| 1  4 |         | 8 |

Hệ phương trình chuẩn:
A^T A = | 4  10 |    A^T b = | 22 |
        | 10 30 |            | 63 |

Giải: x = [1.5, 1.7]

Đây là hồi quy tuyến tính. x[0] là hệ số chặn, x[1] là hệ số góc.
```

### Hệ phương trình chuẩn = hồi quy tuyến tính

Mối liên hệ là chính xác tuyệt đối. Trong hồi quy tuyến tính, ma trận dữ liệu $X$ của bạn có một hàng cho mỗi mẫu và một cột cho mỗi đặc trưng. Vector mục tiêu $y$ có một phần tử cho mỗi mẫu. Vector trọng số $w$ thỏa mãn:

```math
\begin{aligned}
X^T X w &= X^T y \\
w &= (X^T X)^{-1} X^T y
\end{aligned}
```

Đây chính là nghiệm dạng đóng của bài toán hồi quy tuyến tính. Mỗi lần gọi `sklearn.linear_model.LinearRegression.fit()` đều tính ra nghiệm này (hoặc một dạng tương đương qua QR hay SVD).

Thêm một số hạng điều chuẩn $\lambda I$ vào ma trận và bạn có hồi quy ridge:

```math
\begin{aligned}
(X^T X + \lambda I) w &= X^T y \\
w &= (X^T X + \lambda I)^{-1} X^T y
\end{aligned}
```

Điều chuẩn làm cho ma trận có điều kiện tốt hơn (dễ nghịch đảo chính xác hơn) và ngăn quá khớp bằng cách co các trọng số về phía 0. Ma trận $X^T X + \lambda I$ luôn đối xứng xác định dương khi $\lambda > 0$, nên bạn có thể dùng Cholesky để giải.

### Giả nghịch đảo (Moore-Penrose)

Giả nghịch đảo $A^+$ tổng quát hóa phép nghịch đảo ma trận cho cả ma trận không vuông và ma trận suy biến. Với mọi ma trận $A$:

```math
\begin{aligned}
x &= A^+ b \\[4pt]
\text{where } A^+ &= V \Sigma^+ U^T \quad \text{(computed via SVD)}
\end{aligned}
```

$\Sigma^+$ được tạo bằng cách lấy nghịch đảo của từng giá trị kỳ dị khác 0 rồi chuyển vị kết quả. Nếu $A = U \Sigma V^T$ thì $A^+ = V \Sigma^+ U^T$.

```
A = U Sigma V^T        (SVD)

Sigma = | 5  0 |       Sigma+ = | 1/5  0  0 |
        | 0  2 |                | 0  1/2  0 |
        | 0  0 |

A+ = V Sigma+ U^T
```

Giả nghịch đảo cho nghiệm bình phương tối thiểu có chuẩn nhỏ nhất. Nếu hệ có:
- Một nghiệm: $A^+ b$ cho nghiệm đó.
- Không có nghiệm: $A^+ b$ cho nghiệm bình phương tối thiểu.
- Vô số nghiệm: $A^+ b$ cho nghiệm có $\lVert x \rVert$ nhỏ nhất.

`np.linalg.lstsq` và `np.linalg.pinv` của NumPy đều dùng SVD bên trong.

### Số điều kiện

Số điều kiện đo mức độ nhạy cảm của nghiệm trước những thay đổi nhỏ của đầu vào. Với một ma trận $A$, số điều kiện là:

```math
\kappa(A) = \lVert A \rVert \cdot \lVert A^{-1} \rVert = \frac{\sigma_{\max}}{\sigma_{\min}}
```

trong đó $\sigma_{\max}$ và $\sigma_{\min}$ là giá trị kỳ dị lớn nhất và nhỏ nhất.

```
Điều kiện tốt (kappa ~ 1):           Điều kiện kém (kappa ~ 10^15):
Thay đổi nhỏ ở b -->                 Thay đổi nhỏ ở b -->
thay đổi nhỏ ở x                     thay đổi lớn ở x

| 2  0 |   kappa = 2/1 = 2          | 1   1          |   kappa ~ 10^15
| 0  1 |   an toàn để giải          | 1   1+10^(-15) |   nghiệm là rác
```

Các quy tắc kinh nghiệm:
- $\kappa < 100$: an toàn, nghiệm chính xác.
- $\kappa \approx 10^k$: bạn mất khoảng $k$ chữ số chính xác do số học dấu phẩy động của mình.
- $\kappa \approx 10^{16}$ (với float64): nghiệm vô nghĩa. Ma trận thực chất đã suy biến.

Trong ML, tình trạng điều kiện kém xảy ra khi các đặc trưng gần như cộng tuyến. Điều chuẩn (thêm $\lambda I$) cải thiện số điều kiện từ $\sigma_{\max} / \sigma_{\min}$ thành $(\sigma_{\max} + \lambda) / (\sigma_{\min} + \lambda)$.

### Phương pháp lặp: gradient liên hợp

Với những hệ thưa rất lớn (hàng triệu ẩn), các phương pháp trực tiếp như LU hay Cholesky trở nên quá đắt đỏ. Phương pháp lặp xấp xỉ nghiệm bằng cách cải thiện dần một phỏng đoán ban đầu qua nhiều vòng lặp.

Gradient liên hợp (CG) giải $Ax = b$ khi $A$ đối xứng xác định dương. Nó tìm ra nghiệm chính xác trong tối đa $n$ vòng lặp (trong số học chính xác), nhưng thường hội tụ nhanh hơn nhiều nếu các giá trị riêng của $A$ tụ lại thành cụm.

```
Phác thảo thuật toán:
  x0 = phỏng đoán ban đầu (thường là 0)
  r0 = b - A x0           (phần dư)
  p0 = r0                 (hướng tìm kiếm)

  Với k = 0, 1, 2, ...:
    alpha = (rk . rk) / (pk . A pk)
    x_{k+1} = xk + alpha * pk
    r_{k+1} = rk - alpha * A pk
    beta = (r_{k+1} . r_{k+1}) / (rk . rk)
    p_{k+1} = r_{k+1} + beta * pk
    nếu ||r_{k+1}|| < dung sai: dừng
```

CG được dùng trong:
- Tối ưu hóa quy mô lớn (phương pháp Newton-CG)
- Giải các bài toán rời rạc hóa PDE
- Các phương pháp kernel khi ma trận kernel quá lớn để phân tách
- Tiền điều kiện (preconditioning) cho các bộ giải lặp khác

Tốc độ hội tụ phụ thuộc vào số điều kiện. Hệ có điều kiện tốt hơn thì hội tụ nhanh hơn, và đó là một lý do nữa khiến điều chuẩn có ích.

### Bức tranh toàn cảnh: dùng phương pháp nào khi nào

| Phương pháp | Yêu cầu | Chi phí | Khi nào dùng |
|--------|-------------|------|----------|
| Khử Gauss | $A$ vuông, không suy biến | $O(n^3)$ | Giải một lần một hệ vuông |
| Phân tích LU | $A$ vuông, không suy biến | Phân tích $O(n^3)$ + giải $O(n^2)$ | Nhiều lần giải với cùng $A$ |
| Phân tích QR | Mọi $A$ ($m \ge n$) | $O(mn^2)$ | Bình phương tối thiểu, ổn định về số học |
| Cholesky | $A$ đối xứng xác định dương | $O(n^3/3)$ | Ma trận hiệp phương sai, quá trình Gauss, hồi quy ridge |
| Hệ phương trình chuẩn | Quá xác định ($m > n$) | $O(mn^2 + n^3)$ | Hồi quy tuyến tính ($n$ nhỏ) |
| SVD / giả nghịch đảo | Mọi $A$ | $O(mn^2)$ | Hệ thiếu hạng, nghiệm có chuẩn nhỏ nhất |
| Gradient liên hợp | Đối xứng xác định dương, $A$ thưa | $O(n \cdot k \cdot \text{nnz})$ | Hệ thưa lớn, $k$ = số vòng lặp |

### Liên hệ với ML

Mọi phương pháp trong bài học này đều xuất hiện trong ML thực tế:

**Hồi quy tuyến tính.** Nghiệm dạng đóng giải hệ phương trình chuẩn $X^T X w = X^T y$. Việc này được thực hiện qua Cholesky (nếu $n$ nhỏ), QR (nếu cần ổn định số học) hoặc SVD (nếu ma trận có thể thiếu hạng).

**Hồi quy ridge.** Thêm $\lambda I$ vào $X^T X$. Hệ đã điều chuẩn $(X^T X + \lambda I) w = X^T y$ luôn giải được bằng Cholesky vì $X^T X + \lambda I$ đối xứng xác định dương khi $\lambda > 0$.

**Quá trình Gauss.** Giá trị trung bình dự đoán đòi hỏi giải $K \alpha = y$ với $K$ là ma trận kernel. Phân tách Cholesky của $K$ là cách tiếp cận tiêu chuẩn. Log marginal likelihood dùng $\log \det(K) = 2 \sum \log(\mathop{\mathrm{diag}}(L))$.

**Khởi tạo mạng nơ-ron.** Khởi tạo trực giao dùng phân tích QR để tạo ra các ma trận trọng số có các cột trực chuẩn. Điều này ngăn tín hiệu bị suy sụp trong các mạng sâu.

**Tiền điều kiện.** Các bộ tối ưu quy mô lớn dùng Cholesky không đầy đủ hoặc LU không đầy đủ làm tiền điều kiện cho các bộ giải gradient liên hợp.

**Kỹ thuật đặc trưng.** Số điều kiện của $X^T X$ cho bạn biết các đặc trưng của mình có cộng tuyến hay không. Nếu $\kappa$ lớn, hãy bỏ bớt đặc trưng hoặc thêm điều chuẩn.

```figure
linear-system-conditioning
```

## Tự xây dựng

### Bước 1: Khử Gauss với pivot từng phần

```python
import numpy as np

def gaussian_elimination(A, b):
    n = len(b)
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    for k in range(n):
        max_row = k + np.argmax(np.abs(Ab[k:, k]))
        Ab[[k, max_row]] = Ab[[max_row, k]]

        if abs(Ab[k, k]) < 1e-12:
            raise ValueError(f"Matrix is singular or nearly singular at pivot {k}")

        for i in range(k + 1, n):
            m = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= m * Ab[k, k:]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - Ab[i, i+1:n] @ x[i+1:n]) / Ab[i, i]

    return x
```

### Bước 2: Phân tích LU

```python
def lu_decompose(A):
    n = A.shape[0]
    L = np.eye(n)
    U = A.astype(float).copy()
    P = np.eye(n)

    for k in range(n):
        max_row = k + np.argmax(np.abs(U[k:, k]))
        if max_row != k:
            U[[k, max_row]] = U[[max_row, k]]
            P[[k, max_row]] = P[[max_row, k]]
            if k > 0:
                L[[k, max_row], :k] = L[[max_row, k], :k]

        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]

    return P, L, U

def lu_solve(P, L, U, b):
    n = len(b)
    Pb = P @ b.astype(float)

    y = np.zeros(n)
    for i in range(n):
        y[i] = Pb[i] - L[i, :i] @ y[:i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]

    return x
```

### Bước 3: Phân tích Cholesky

```python
def cholesky(A):
    n = A.shape[0]
    L = np.zeros_like(A, dtype=float)

    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            if i == j:
                if s <= 0:
                    raise ValueError("Matrix is not positive definite")
                L[i, j] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]

    return L
```

### Bước 4: Bình phương tối thiểu qua hệ phương trình chuẩn

```python
def least_squares_normal(A, b):
    AtA = A.T @ A
    Atb = A.T @ b
    return gaussian_elimination(AtA, Atb)

def ridge_regression(A, b, lam):
    n = A.shape[1]
    AtA = A.T @ A + lam * np.eye(n)
    Atb = A.T @ b
    L = cholesky(AtA)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (Atb[i] - L[i, :i] @ y[:i]) / L[i, i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - L.T[i, i+1:] @ x[i+1:]) / L.T[i, i]
    return x
```

### Bước 5: Số điều kiện

```python
def condition_number(A):
    U, S, Vt = np.linalg.svd(A)
    return S[0] / S[-1]
```

## Sử dụng

Ghép các mảnh lại với nhau cho hồi quy tuyến tính và hồi quy ridge trên dữ liệu thật:

```python
np.random.seed(42)
X_raw = np.random.randn(100, 3)
w_true = np.array([2.0, -1.0, 0.5])
y = X_raw @ w_true + np.random.randn(100) * 0.1

X = np.column_stack([np.ones(100), X_raw])

w_ols = least_squares_normal(X, y)
print(f"OLS weights (ours):    {w_ols}")

w_np = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"OLS weights (numpy):   {w_np}")
print(f"Max difference: {np.max(np.abs(w_ols - w_np)):.2e}")

w_ridge = ridge_regression(X, y, lam=1.0)
print(f"Ridge weights (ours):  {w_ridge}")

from sklearn.linear_model import Ridge
ridge_sk = Ridge(alpha=1.0, fit_intercept=False)
ridge_sk.fit(X, y)
print(f"Ridge weights (sklearn): {ridge_sk.coef_}")
```

## Hoàn thiện

Bài học này tạo ra:
- `code/linear_systems.py` chứa các cài đặt viết từ đầu của phép khử Gauss, phân tích LU, phân tích Cholesky, bình phương tối thiểu và hồi quy ridge
- `code/linear_systems.ts`, bản chuyển sang TypeScript của cùng tệp đó. Nó so sánh với các bộ giải tham chiếu nhỏ viết từ đầu, vì TypeScript không có NumPy.
- Một minh họa chạy được cho thấy hệ phương trình chuẩn và LinearRegression của sklearn cho ra cùng một bộ trọng số

## Bài tập

1. Giải hệ `[[1,2,3],[4,5,6],[7,8,10]] x = [6, 15, 27]` bằng phép khử Gauss của bạn, bộ giải LU của bạn và `np.linalg.solve`. Kiểm tra rằng cả ba cho cùng một đáp án trong phạm vi dung sai của số dấu phẩy động.

2. Sinh một ma trận ngẫu nhiên X kích thước 50x5 và mục tiêu y = X @ w_true + noise. Giải tìm w bằng hệ phương trình chuẩn, QR (qua `np.linalg.qr`), SVD (qua `np.linalg.svd`) và `np.linalg.lstsq`. So sánh cả bốn nghiệm. Đo số điều kiện của $X^T X$ và giải thích nó ảnh hưởng thế nào đến việc bạn nên tin phương pháp nào.

3. Tạo một ma trận gần suy biến bằng cách làm cho hai cột gần như giống hệt nhau (ví dụ: cột 2 = cột 1 + 1e-10 * nhiễu). Tính số điều kiện của nó. Giải $Ax = b$ có và không có điều chuẩn (thêm $0.01 I$). So sánh các nghiệm và các phần dư. Giải thích vì sao điều chuẩn có ích.

4. Cài đặt thuật toán gradient liên hợp cho một ma trận đối xứng xác định dương ngẫu nhiên kích thước 100x100. Đếm xem nó cần bao nhiêu vòng lặp để hội tụ tới dung sai 1e-8. So sánh với giới hạn lý thuyết là $n$ vòng lặp.

5. Đo thời gian chạy bộ giải Cholesky của bạn so với bộ giải LU của bạn và so với `np.linalg.solve` trên các ma trận đối xứng xác định dương kích thước 10, 50, 200, 500. Vẽ biểu đồ kết quả. Xác nhận rằng Cholesky nhanh hơn LU khoảng 2 lần.

### Gợi ý

**Bài tập 1.** Gọi `gaussian_elimination(A, b)`, rồi `lu_decompose(A)` tiếp theo là `lu_solve(P, L, U, b)`, rồi `np.linalg.solve(A, b)`. Kiểm tra từng đáp án bằng `np.allclose(A @ x, b)` và so sánh ba đáp án với nhau bằng `np.allclose`.

**Bài tập 2.** Dùng `least_squares_normal` cho hệ phương trình chuẩn và ba hàm NumPy cho các phương pháp còn lại. Cả bốn đáp án đều nên gần với `w_true`. So sánh `condition_number(X.T @ X)` với `condition_number(X)`: cái thứ nhất là bình phương của cái thứ hai, nên hệ phương trình chuẩn mất độ chính xác nhiều nhất.

**Bài tập 3.** Hãy kỳ vọng một số điều kiện trên $10^{9}$. Giải bằng `np.linalg.solve` và bằng `ridge_regression(A, b, 0.01)`, rồi so sánh `np.linalg.norm(x)` và chuẩn của phần dư cho từng nghiệm. Cả hai phần dư đều có thể nhỏ, nhưng nghiệm không được điều chuẩn thường có những phần tử rất lớn.

**Bài tập 4.** Tạo một ma trận đối xứng xác định dương bằng `B @ B.T + n * np.eye(n)` để mọi giá trị riêng đều dương. Thêm một biến đếm vào vòng lặp trong bản sao `conjugate_gradient` của bạn, rồi kiểm tra rằng chuẩn phần dư cuối cùng nhỏ hơn 1e-8 và số đếm không vượt quá 100.

**Bài tập 5.** Dùng cùng các ma trận `B @ B.T + n * np.eye(n)` cho cả ba bộ giải và đo thời gian mỗi lần giải bằng `time.perf_counter`, lấy kết quả tốt nhất trong vài lần chạy. Cholesky cần khoảng một nửa lượng phép tính so với LU, nên tỷ lệ này rõ nhất ở các kích thước lớn hơn.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Hệ phương trình tuyến tính | "Giải tìm x" | Một tập các phương trình tuyến tính $Ax = b$. Tìm $x$ nghĩa là tìm đầu vào tạo ra đầu ra $b$ dưới phép biến đổi $A$. |
| Khử Gauss | "Rút gọn hàng" | Đặt về 0 một cách có hệ thống các phần tử dưới đường chéo bằng các phép biến đổi hàng, tạo ra một hệ tam giác trên giải được bằng thế ngược. $O(n^3)$. |
| Pivot từng phần | "Đổi hàng để ổn định" | Trước khi khử ở cột $k$, đổi hàng có giá trị tuyệt đối lớn nhất trong cột đó lên vị trí pivot. Ngăn việc chia cho số nhỏ. |
| Phân tích LU | "Phân tách thành tam giác" | Viết $A = LU$ với $L$ là tam giác dưới (lưu các hệ số nhân) và $U$ là tam giác trên (ma trận sau khi khử). Phân bổ chi phí $O(n^3)$ cho nhiều lần giải. |
| Phân tích QR | "Phân tách trực giao" | Viết $A = QR$ với $Q$ có các cột trực chuẩn và $R$ là tam giác trên. Ổn định hơn LU cho bài toán bình phương tối thiểu. |
| Phân tích Cholesky | "Căn bậc hai của ma trận" | Với $A$ đối xứng xác định dương, viết $A = LL^T$. Chỉ tốn một nửa chi phí so với LU. Dùng cho ma trận hiệp phương sai, ma trận kernel và hồi quy ridge. |
| Bình phương tối thiểu | "Khớp tốt nhất khi không thể chính xác" | Cực tiểu hóa tổng bình phương các phần dư $\lVert Ax - b \rVert^2$ khi hệ quá xác định (nhiều phương trình hơn ẩn). |
| Hệ phương trình chuẩn | "Lối tắt giải tích" | $A^T A x = A^T b$. Đặt gradient của $\lVert Ax - b \rVert^2$ bằng 0. Đây CHÍNH LÀ nghiệm dạng đóng của hồi quy tuyến tính. |
| Giả nghịch đảo | "Phép nghịch đảo cho ma trận không vuông" | $A^+ = V \Sigma^+ U^T$ qua SVD. Cho nghiệm bình phương tối thiểu có chuẩn nhỏ nhất với mọi ma trận, dù vuông hay chữ nhật, suy biến hay không. |
| Số điều kiện | "Câu trả lời này đáng tin đến mức nào" | $\kappa = \sigma_{\max} / \sigma_{\min}$. Đo độ nhạy cảm với nhiễu ở đầu vào. Mất khoảng $\log_{10}(\kappa)$ chữ số chính xác. |
| Hồi quy ridge | "Bình phương tối thiểu có điều chuẩn" | Giải $(X^T X + \lambda I) w = X^T y$. Thêm $\lambda I$ cải thiện điều kiện và co các trọng số về phía 0. Ngăn quá khớp. |
| Gradient liên hợp | "Ax=b kiểu lặp cho ma trận lớn" | Một bộ giải lặp cho các hệ đối xứng xác định dương. Hội tụ trong tối đa $n$ bước. Thực dụng với các hệ thưa lớn khi việc phân tách trở nên quá đắt. |
| Hệ quá xác định | "Nhiều dữ liệu hơn tham số" | $m > n$ trong một hệ $m\text{-by-}n$. Không tồn tại nghiệm chính xác. Bình phương tối thiểu tìm xấp xỉ tốt nhất. Đây là mọi bài toán hồi quy. |
| Thế ngược | "Giải từ dưới lên" | Cho một hệ tam giác trên, giải phương trình cuối cùng trước rồi thế dần ngược lên. $O(n^2)$. |
| Thế xuôi | "Giải từ trên xuống" | Cho một hệ tam giác dưới, giải phương trình đầu tiên trước rồi thế dần xuôi xuống. $O(n^2)$. Dùng ở bước L của phép giải LU. |

## Đọc thêm

- [MIT 18.06: Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) (Gilbert Strang) -- khóa học kinh điển về hệ phương trình tuyến tính và phân tách ma trận
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) (Trefethen & Bau) -- tài liệu tham chiếu tiêu chuẩn để hiểu về ổn định số học, điều kiện số và vì sao các thuật toán thất bại
- [Matrix Computations](https://www.press.jhu.edu/books/title/10678/matrix-computations) (Golub & Van Loan) -- tài liệu tra cứu mang tính bách khoa cho mọi thuật toán ma trận
- [3Blue1Brown: Inverse Matrices](https://www.3blue1brown.com/lessons/inverse-matrices) -- trực giác thị giác về ý nghĩa hình học của việc giải $Ax = b$
