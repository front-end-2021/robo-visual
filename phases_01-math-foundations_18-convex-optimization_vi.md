# Tối ưu hóa lồi (Convex Optimization)

> Các bài toán lồi chỉ có một thung lũng. Mạng nơ-ron có hàng triệu thung lũng. Hiểu rõ sự khác biệt này rất quan trọng.

**Loại:** Thực hành xây dựng (Build)
**Ngôn ngữ:** Python, TypeScript
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 04 (Giải tích cho ML), Bài 08 (Tối ưu hóa)
**Thời lượng:** ~90 phút

## Mục tiêu học tập

- Kiểm tra một hàm có lồi hay không bằng định nghĩa, đạo hàm bậc hai và tiêu chuẩn ma trận Hessian
- Cài đặt phương pháp Newton và so sánh tốc độ hội tụ bậc hai của nó với gradient descent
- Giải các bài toán tối ưu hóa có ràng buộc bằng nhân tử Lagrange và diễn giải các điều kiện KKT
- Giải thích tại sao bề mặt hàm mất mát của mạng nơ-ron không lồi nhưng SGD vẫn tìm được các nghiệm tốt

## Vấn đề

Bài 08 đã hướng dẫn bạn về gradient descent, momentum và Adam. Các bộ tối ưu hóa đó đi xuống dốc trên bất kỳ bề mặt nào. Nhưng chúng không đi kèm bất kỳ sự đảm bảo nào. Gradient descent trên một bề mặt không lồi có thể rơi vào một cực tiểu cục bộ xấu, bị mắc kẹt tại một điểm yên ngựa, hoặc dao động mãi mãi. Bạn vẫn dùng nó vì mạng nơ-ron là bài toán không lồi và không có lựa chọn thay thế nào khác.

Tuy nhiên, rất nhiều bài toán trong học máy là bài toán lồi. Hồi quy tuyến tính, hồi quy logistic, SVM, LASSO, hồi quy ridge. Đối với những bài toán này, tồn tại một điều mạnh mẽ hơn: tối ưu hóa có đảm bảo toán học. Một bài toán lồi không có thung lũng giả: mọi cực tiểu cục bộ đều là cực tiểu toàn cục. Với một hàm lồi trơn có cực tiểu, gradient descent với kích thước bước phù hợp sẽ hội tụ về đúng cực tiểu đó. Không cần khởi động lại ngẫu nhiên. Không cần lịch trình điều chỉnh tốc độ học. Không cần cầu may.

Hiểu về tính lồi mang lại ba lợi ích. Thứ nhất, nó cho bạn biết khi nào bài toán của bạn dễ (lồi) hay khó (không lồi). Thứ hai, nó cung cấp cho bạn các công cụ nhanh hơn như phương pháp Newton cho bài toán lồi. Thứ ba, nó giải thích các khái niệm xuất hiện xuyên suốt ML: điều chuẩn (regularization) dưới góc nhìn ràng buộc, tính đối ngẫu (duality) trong SVM, và lý do tại sao học sâu vẫn hoạt động hiệu quả dù vi phạm mọi tính chất tốt đẹp mà tính lồi mang lại.

## Khái niệm

### Tập lồi

Một tập $S$ là tập lồi nếu với bất kỳ hai điểm nào thuộc $S$, đoạn thẳng nối giữa chúng cũng nằm hoàn toàn trong $S$.

| Tập lồi | Không lồi |
|---|---|
| **Hình chữ nhật**: bất kỳ hai điểm nào bên trong đều có thể nối với nhau bằng một đoạn thẳng nằm trọn bên trong | **Hình ngôi sao/lưỡi liềm**: đoạn thẳng nối hai điểm bên trong có thể đi ra ngoài tập hợp |
| **Hình tam giác**: tính chất tương tự đúng với mọi điểm bên trong | **Hình vành khăn (donut/annulus)**: lỗ hổng ở giữa khiến một số đoạn thẳng rời khỏi tập hợp |
| Đoạn thẳng nối bất kỳ hai điểm nào luôn nằm trong tập hợp | Đoạn thẳng nối một số cặp điểm bị thoát ra ngoài tập hợp |

Phép kiểm tra hình thức: với mọi điểm $x, y$ thuộc $S$ và mọi $t \in [0, 1]$, điểm $tx + (1-t)y$ cũng thuộc $S$.

Ví dụ về các tập lồi:
- Một đường thẳng, một mặt phẳng, toàn bộ không gian $\mathbb{R}^n$
- Một hình cầu (hình tròn, mặt cầu, siêu cầu)
- Một nửa không gian: $\lbrace x : a^T x \le b \rbrace$
- Giao của một số lượng bất kỳ các tập lồi

Ví dụ về các tập không lồi:
- Hình vành khăn (annulus)
- Hợp của hai hình tròn rời nhau
- Bất kỳ tập hợp nào có "vết lõm" hoặc "lỗ hổng"

### Hàm lồi

Một hàm $f$ là hàm lồi nếu miền xác định của nó là một tập lồi và với mọi hai điểm $x, y$ trong miền xác định cũng như mọi $t \in [0, 1]$:

```math
f(tx + (1-t)y) \le t f(x) + (1-t) f(y)
```

Về mặt hình học: đoạn thẳng nối bất kỳ hai điểm nào trên đồ thị đều nằm phía trên hoặc trùng với đồ thị.

| Tính chất | Hàm lồi | Hàm không lồi |
|---|---|---|
| **Phép thử đoạn thẳng** | Đoạn thẳng nối hai điểm bất kỳ trên đồ thị nằm **trên hoặc trùng** với đường cong | Đoạn thẳng nối một số điểm trên đồ thị bị chìm **dưới** đường cong |
| **Hình dạng** | Một lòng chảo/thung lũng duy nhất cong hướng lên trên | Nhiều đỉnh và thung lũng với độ cong hỗn hợp |
| **Cực tiểu cục bộ** | Mọi cực tiểu cục bộ đều là cực tiểu toàn cục | Có thể tồn tại nhiều cực tiểu cục bộ ở các độ cao khác nhau |

Các hàm lồi phổ biến:
- $f(x) = x^2$ (parabol)
- $f(x) = \lvert x \rvert$ (giá trị tuyệt đối)
- $f(x) = e^x$ (hàm mũ)
- $f(x) = \max(0, x)$ (ReLU, dù là hàm tuyến tính từng khúc)
- $f(x) = -\log(x)$ với $x > 0$ (log âm)
- Bất kỳ hàm tuyến tính nào $f(x) = a^T x + b$ (vừa lồi vừa lõm)

### Kiểm tra tính lồi

Ba phép kiểm tra thực tế, từ dễ nhất đến chặt chẽ nhất.

**Phép thử 1: Kiểm tra đạo hàm bậc hai (1 chiều).** Nếu $f''(x) \ge 0$ với mọi $x$, thì $f$ là hàm lồi.

- $f(x) = x^2$: $f''(x) = 2 \ge 0$. Lồi.
- $f(x) = x^3$: $f''(x) = 6x$. Âm khi $x < 0$. Không lồi.
- $f(x) = e^x$: $f''(x) = e^x > 0$. Lồi.

**Phép thử 2: Kiểm tra ma trận Hessian (nhiều biến).** Nếu ma trận Hessian $H(x)$ là nửa xác định dương với mọi $x$, thì $f$ là hàm lồi. Ma trận Hessian là ma trận của các đạo hàm riêng bậc hai.

**Phép thử 3: Kiểm tra theo định nghĩa.** Kiểm tra trực tiếp bất đẳng thức $f(tx + (1-t)y) \le t f(x) + (1-t) f(y)$. Hữu ích cho các hàm khó tính đạo hàm.

### Tại sao tính lồi lại quan trọng

Định lý trung tâm của tối ưu hóa lồi:

**Đối với một hàm lồi, mọi cực tiểu cục bộ đều là cực tiểu toàn cục.**

Điều này có nghĩa là gradient descent không thể bị mắc kẹt trong một cực tiểu cục bộ xấu. Mọi cực tiểu mà nó có thể đạt tới đều có cùng giá trị hàm mất mát. Với một hàm lồi trơn có cực tiểu, gradient descent với kích thước bước phù hợp được đảm bảo hội tụ đến giá trị tối ưu.

```mermaid
graph LR
    subgraph "Lồi: MỘT đáp án"
        direction TB
        C1["Bề mặt hàm mất mát không có thung lũng giả"] --> C2["Gradient descent với bước phù hợp hội tụ về cực tiểu toàn cục"]
    end
    subgraph "Không lồi: NHIỀU cạm bẫy"
        direction TB
        N1["Bề mặt hàm mất mát có nhiều thung lũng và đỉnh"] --> N2["Gradient descent có thể bị kẹt ở cực tiểu cục bộ"]
        N2 --> N3["Có thể bỏ lỡ cực tiểu toàn cục"]
    end
```

Hệ quả:
- Không cần khởi động lại ngẫu nhiên
- Không cần các lịch trình điều chỉnh tốc độ học phức tạp
- Có thể chứng minh sự hội tụ (tốc độ phụ thuộc vào tính chất của hàm)
- Nghiệm là duy nhất (ngoại trừ các vùng phẳng)

### Bài toán lồi và không lồi trong ML

| Bài toán | Có lồi không? | Lý do |
|---------|---------|-----|
| Hồi quy tuyến tính (MSE) | Có | Hàm mất mát là hàm bậc hai theo trọng số |
| Hồi quy logistic | Có | Log-loss là hàm lồi theo trọng số |
| SVM (hinge loss) | Có | Cực đại của các hàm tuyến tính |
| LASSO (hồi quy L1) | Có | Tổng các hàm lồi là hàm lồi |
| Hồi quy Ridge (L2) | Có | Bậc hai + bậc hai = lồi |
| Mạng nơ-ron (mọi hàm mất mát) | Không | Các hàm kích hoạt phi tuyến tạo ra bề mặt không lồi |
| Phân cụm k-means | Không | Bước gán nhãn rời rạc |
| Phân tích ma trận (Matrix factorization) | Không | Tích của các ẩn số |

Các mô hình tuyến tính với hàm mất mát lồi đều là bài toán lồi. Ngay khoảnh khắc bạn thêm các tầng ẩn với hàm kích hoạt phi tuyến, tính lồi sẽ bị phá vỡ.

### Ma trận Hessian

Ma trận Hessian $H$ của một hàm $f: \mathbb{R}^n \to \mathbb{R}$ là ma trận cỡ $n \times n$ chứa các đạo hàm riêng bậc hai.

```math
H_{ij} = \frac{\partial^2 f}{\partial x_i \, \partial x_j}
```

Với $f(x, y) = x^2 + 3xy + y^2$:

```math
\begin{gathered}
\begin{aligned}
\frac{\partial f}{\partial x} &= 2x + 3y & \frac{\partial^2 f}{\partial x^2} &= 2 & \frac{\partial^2 f}{\partial x \, \partial y} &= 3 \\
\frac{\partial f}{\partial y} &= 3x + 2y & \frac{\partial^2 f}{\partial y \, \partial x} &= 3 & \frac{\partial^2 f}{\partial y^2} &= 2
\end{aligned} \\[8pt]
H = \begin{bmatrix} 2 & 3 \\ 3 & 2 \end{bmatrix}
\end{gathered}
```

Ma trận Hessian cho bạn biết về độ cong:
- Tất cả giá trị riêng đều dương: hàm cong lên theo mọi hướng (lồi tại điểm đó)
- Tất cả giá trị riêng đều âm: hàm cong xuống theo mọi hướng (lõm, một cực đại cục bộ)
- Dấu lẫn lộn: điểm yên ngựa (cong lên theo một số hướng, cong xuống theo các hướng khác)
- Giá trị riêng bằng 0: phẳng theo hướng đó (suy biến)

Để hàm là lồi, ma trận Hessian phải nửa xác định dương (tất cả giá trị riêng $\ge 0$) ở mọi nơi, không chỉ tại một điểm.

### Phương pháp Newton

Gradient descent sử dụng thông tin bậc nhất (gradient). Phương pháp Newton sử dụng thông tin bậc hai (ma trận Hessian). Nó khớp một xấp xỉ bậc hai tại điểm hiện tại và nhảy thẳng đến cực tiểu của hàm bậc hai đó.

```math
\begin{aligned}
\text{Update rule:} \quad & x_{\text{new}} = x - H^{-1} \cdot \text{gradient} \\
\text{Compare to gradient descent:} \quad & x_{\text{new}} = x - \text{lr} \cdot \text{gradient}
\end{aligned}
```

Phương pháp Newton thay thế tốc độ học vô hướng bằng nghịch đảo ma trận Hessian. Điều này tự động điều chỉnh kích thước bước và hướng đi dựa trên độ cong cục bộ.

```mermaid
graph TD
    subgraph "Gradient Descent"
        GD1["Bắt đầu"] --> GD2["Bước 1"]
        GD2 --> GD3["Bước 2"]
        GD3 --> GD4["..."]
        GD4 --> GD5["Bước ~500: Hội tụ"]
        GD_note["Đi theo gradient một cách mù quáng — nhiều bước nhỏ"]
    end
    subgraph "Phương pháp Newton"
        NM1["Bắt đầu"] --> NM2["Bước 1"]
        NM2 --> NM3["..."]
        NM3 --> NM4["Bước ~5: Hội tụ"]
        NM_note["Dùng độ cong để tạo các bước tối ưu"]
    end
```

Ưu điểm:
- Hội tụ bậc hai khi ở gần cực tiểu (sai số bình phương sau mỗi bước)
- Không cần tinh chỉnh tốc độ học
- Bất biến theo tỷ lệ (hoạt động tốt bất kể cách bạn tham số hóa bài toán)

Nhược điểm:
- Tính toán ma trận Hessian tốn $O(n^2)$ bộ nhớ và $O(n^3)$ để nghịch đảo
- Với một mạng nơ-ron có 1 triệu trọng số, con số đó là $10^{12}$ phần tử và $10^{18}$ phép toán
- Không khả thi cho học sâu

### Tối ưu hóa có ràng buộc

Tối ưu hóa không ràng buộc: cực tiểu hóa $f(x)$ trên mọi $x$.
Tối ưu hóa có ràng buộc: cực tiểu hóa $f(x)$ thỏa mãn các ràng buộc.

Các bài toán thực tế luôn có ràng buộc. Bạn muốn tối thiểu hóa chi phí nhưng ngân sách có hạn. Bạn muốn tối thiểu hóa sai số nhưng độ phức tạp của mô hình bị giới hạn.

```mermaid
graph LR
    subgraph "Không ràng buộc"
        U1["Hàm mất mát"] --> U2["Cực tiểu tự do: điểm thấp nhất trên bề mặt hàm mất mát"]
    end
    subgraph "Có ràng buộc"
        C1["Hàm mất mát"] --> C2["Cực tiểu có ràng buộc: điểm thấp nhất trong miền khả thi"]
        C3["Biên ràng buộc giới hạn không gian tìm kiếm"]
    end
```

### Nhân tử Lagrange

Phương pháp nhân tử Lagrange chuyển một bài toán có ràng buộc thành một bài toán không ràng buộc.

Bài toán: cực tiểu hóa $f(x)$ thỏa mãn $g(x) = 0$.

Lời giải: đưa thêm một biến mới (nhân tử Lagrange $\lambda$) và giải bài toán không ràng buộc:

```math
L(x, \lambda) = f(x) + \lambda g(x)
```

Tại nghiệm, gradient của $L$ bằng không:

```math
\begin{aligned}
\frac{\partial L}{\partial x} &= \frac{\partial f}{\partial x} + \lambda \frac{\partial g}{\partial x} = 0 \\
\frac{\partial L}{\partial \lambda} &= g(x) = 0
\end{aligned}
```

Trực giác hình học: tại cực tiểu có ràng buộc, gradient của $f$ phải song song với gradient của ràng buộc $g$. Nếu chúng không song song, bạn có thể di chuyển dọc theo mặt ràng buộc để tiếp tục giảm $f$.

```mermaid
graph LR
    A["Các đường đồng mức của f(x,y): các hình elip đồng tâm"] --- S["Điểm nghiệm"]
    B["Đường cong ràng buộc g(x,y) = 0"] --- S
    S --- C["Tại điểm nghiệm, gradient của f song song với gradient của g"]
```

Ví dụ: cực tiểu hóa $f(x,y) = x^2 + y^2$ thỏa mãn $x + y = 1$.

```math
\begin{aligned}
L &= x^2 + y^2 + \lambda(x + y - 1) \\[4pt]
\frac{\partial L}{\partial x} &= 2x + \lambda = 0 \implies x = -\lambda/2 \\
\frac{\partial L}{\partial y} &= 2y + \lambda = 0 \implies y = -\lambda/2 \\
\frac{\partial L}{\partial \lambda} &= x + y - 1 = 0 \\[4pt]
&\text{From first two: } x = y \\
&\text{Substituting: } 2x = 1, \text{ so } x = y = 0.5, \ \lambda = -1
\end{aligned}
```

Điểm gần gốc tọa độ nhất trên đường thẳng $x + y = 1$ là $(0.5, 0.5)$.

### Điều kiện KKT

Các điều kiện Karush-Kuhn-Tucker mở rộng nhân tử Lagrange sang các ràng buộc bất đẳng thức.

Bài toán: cực tiểu hóa $f(x)$ thỏa mãn $g_i(x) \le 0$ với $i = 1, \ldots, m$.

Các điều kiện KKT (điều kiện cần cho tính tối ưu):

```math
\begin{aligned}
&\text{1. Stationarity:} && \frac{\partial f}{\partial x} + \sum_i \lambda_i \frac{\partial g_i}{\partial x} = 0 \\
&\text{2. Primal feasibility:} && g_i(x) \le 0 \quad \text{for all } i \\
&\text{3. Dual feasibility:} && \lambda_i \ge 0 \quad \text{for all } i \\
&\text{4. Complementary slackness:} && \lambda_i \, g_i(x) = 0 \quad \text{for all } i
\end{aligned}
```

Điều kiện bù (complementary slackness) là điểm mấu chốt: hoặc là ràng buộc đang hoạt động ($g_i = 0$, nghiệm nằm ngay trên biên), hoặc là nhân tử bằng không (ràng buộc không có tác động). Một ràng buộc không ảnh hưởng đến nghiệm sẽ có $\lambda = 0$.

Các điều kiện KKT giữ vai trò trung tâm trong SVM. Các vector hỗ trợ (support vectors) chính là những điểm dữ liệu mà tại đó ràng buộc hoạt động ($\lambda > 0$). Mọi điểm dữ liệu khác đều có $\lambda = 0$ và không ảnh hưởng đến biên quyết định.

### Điều chuẩn dưới góc nhìn tối ưu hóa có ràng buộc

Điều chuẩn L1 và L2 không phải là những thủ thuật tùy tiện. Chúng thực chất là các bài toán tối ưu hóa có ràng buộc được ngụy trang.

**Điều chuẩn L2 (Ridge):**

```math
\begin{aligned}
&\text{minimize } \text{Loss}(w) \text{ subject to } \lVert w \rVert^2 \le t \\[4pt]
&\text{Equivalent unconstrained form:} \\
&\text{minimize } \text{Loss}(w) + \lambda \lVert w \rVert^2
\end{aligned}
```

Ràng buộc $\lVert w \rVert^2 \le t$ định nghĩa một hình cầu (hình tròn trong 2D, mặt cầu trong 3D). Nghiệm là nơi các đường đồng mức của hàm mất mát chạm vào hình cầu này đầu tiên.

**Điều chuẩn L1 (LASSO):**

```math
\begin{aligned}
&\text{minimize } \text{Loss}(w) \text{ subject to } \lVert w \rVert_1 \le t \\[4pt]
&\text{Equivalent unconstrained form:} \\
&\text{minimize } \text{Loss}(w) + \lambda \lVert w \rVert_1
\end{aligned}
```

Ràng buộc $\lVert w \rVert_1 \le t$ định nghĩa một hình thoi (hình vuông xoay trong 2D).

| Tính chất | Ràng buộc L2 (hình tròn) | Ràng buộc L1 (hình thoi) |
|---|---|---|
| **Hình dạng ràng buộc** | Hình tròn (hình cầu trong không gian nhiều chiều) | Hình thoi (hình vuông xoay trong 2D) |
| **Điểm tiếp xúc của đường đồng mức** | Biên trơn — bất kỳ điểm nào trên đường tròn | Góc nhọn — thẳng hàng với một trục tọa độ |
| **Hành vi của nghiệm** | Trọng số nhỏ nhưng khác không | Một số trọng số bằng đúng không (thưa) |
| **Kết quả** | Thu nhỏ trọng số (weight shrinkage) | Lựa chọn đặc trưng (feature selection) |

Điều này giải thích tại sao L1 tạo ra các mô hình thưa (lựa chọn đặc trưng) trong khi L2 chỉ thu nhỏ các trọng số. Hình thoi có các góc nhọn nằm thẳng hàng với các trục tọa độ. Các đường đồng mức hàm mất mát có nhiều khả năng chạm vào một góc nhọn hơn, khiến một hoặc nhiều trọng số bị đưa về đúng bằng không.

### Tính đối ngẫu

Mọi bài toán tối ưu hóa có ràng buộc (bài toán gốc — primal) đều có một bài toán song hành (bài toán đối ngẫu — dual). Với các bài toán lồi, bài toán gốc và bài toán đối ngẫu có cùng giá trị tối ưu. Đây là tính đối ngẫu mạnh (strong duality).

Hàm đối ngẫu Lagrange:

```math
\begin{aligned}
&\text{Primal:} && \text{minimize } f(x) \text{ subject to } g(x) \le 0 \\
&\text{Lagrangian:} && L(x, \lambda) = f(x) + \lambda g(x) \\
&\text{Dual function:} && d(\lambda) = \min_x L(x, \lambda) \\
&\text{Dual problem:} && \text{maximize } d(\lambda) \text{ subject to } \lambda \ge 0
\end{aligned}
```

Tại sao tính đối ngẫu lại quan trọng:
- Bài toán đối ngẫu đôi khi dễ giải hơn bài toán gốc
- SVM được giải ở dạng đối ngẫu, nơi bài toán chỉ phụ thuộc vào tích vô hướng giữa các điểm dữ liệu (cho phép áp dụng thủ thuật hạt nhân — kernel trick)
- Bài toán đối ngẫu cung cấp một cận dưới cho giá trị tối ưu của bài toán gốc, hữu ích để kiểm tra chất lượng nghiệm

Riêng với SVM:

```
Bài toán gốc (Primal): tìm w, b để cực đại hóa lề 2/||w|| thỏa mãn
        y_i(w^T x_i + b) >= 1 với mọi i

Bài toán đối ngẫu (Dual): cực đại hóa sum(alpha_i) - 0.5 * sum_ij(alpha_i * alpha_j * y_i * y_j * x_i^T x_j)
        thỏa mãn alpha_i >= 0 và sum(alpha_i * y_i) = 0

Bài toán đối ngẫu chỉ liên quan đến các tích vô hướng x_i^T x_j.
Thay x_i^T x_j bằng K(x_i, x_j) để thu được thủ thuật hạt nhân (kernel trick).
```

### Tại sao học sâu vẫn hoạt động dù không lồi

Các hàm mất mát của mạng nơ-ron có tính không lồi rất phức tạp. Theo mọi thước đo cổ điển, việc tối ưu hóa chúng đáng lẽ phải thất bại. Thế nhưng stochastic gradient descent vẫn tìm ra các nghiệm tốt một cách đáng tin cậy. Một số yếu tố giải thích điều này.

**Hầu hết các cực tiểu cục bộ đều đủ tốt.** Trong không gian nhiều chiều, các điểm tới hạn ngẫu nhiên (nơi gradient bằng không) phần lớn áp đảo là điểm yên ngựa, chứ không phải cực tiểu cục bộ. Số ít cực tiểu cục bộ tồn tại lại có xu hướng sở hữu giá trị hàm mất mát rất gần với cực tiểu toàn cục. Khả năng bị kẹt vào một cực tiểu cục bộ tồi tệ là cực kỳ thấp khi không gian tham số có hàng triệu chiều.

**Điểm yên ngựa, không phải cực tiểu cục bộ, mới là rào cản thực sự.** Trong một hàm có $n$ tham số, một điểm yên ngựa có sự pha trộn giữa các hướng cong dương và cong âm. Với một điểm tới hạn ngẫu nhiên trong không gian nhiều chiều, xác suất để tất cả $n$ giá trị riêng đều dương (cực tiểu cục bộ) xấp xỉ $2^{-n}$. Gần như mọi điểm tới hạn đều là điểm yên ngựa. Nhiễu của SGD giúp thoát khỏi chúng.

**Quá tham số hóa (overparameterization) làm mượt bề mặt hàm mất mát.** Các mạng có nhiều tham số hơn số mẫu huấn luyện sở hữu bề mặt hàm mất mát mượt mà hơn và kết nối tốt hơn. Các mạng rộng hơn có ít cực tiểu cục bộ xấu hơn. Điều này trái với trực giác nhưng lại nhất quán trên thực nghiệm.

**Cấu trúc bề mặt hàm mất mát:**

| Tính chất | Không gian ít chiều | Không gian nhiều chiều |
|---|---|---|
| **Bề mặt** | Nhiều đỉnh và thung lũng cô lập | Các thung lũng kết nối mượt mà |
| **Cực tiểu** | Nhiều cực tiểu cục bộ cô lập | Ít cực tiểu cục bộ xấu; phần lớn gần tối ưu |
| **Điều hướng** | Khó tìm cực tiểu toàn cục | Nhiều con đường dẫn đến nghiệm tốt |
| **Điểm tới hạn** | Hỗn hợp giữa cực tiểu cục bộ và điểm yên ngựa | Phần lớn áp đảo là điểm yên ngựa, không phải cực tiểu cục bộ |

**Nhiễu ngẫu nhiên đóng vai trò như điều chuẩn ngầm.** Mini-batch SGD bổ sung nhiễu giúp ngăn mô hình dừng lại ở các cực tiểu nhọn (sharp minima). Cực tiểu nhọn gây quá khớp (overfit); cực tiểu phẳng (flat minima) tổng quát hóa tốt hơn. Nhiễu giúp định hướng quá trình tối ưu hóa về các vùng phẳng trên bề mặt hàm mất mát.

### Các phương pháp bậc hai trong thực tế

Phương pháp Newton thuần túy không khả thi cho các mô hình lớn. Một số phép xấp xỉ giúp tận dụng thông tin bậc hai hiệu quả hơn.

**L-BFGS (Limited-memory BFGS):** Xấp xỉ nghịch đảo ma trận Hessian bằng cách sử dụng $m$ hiệu gradient gần nhất. Chỉ đòi hỏi $O(mn)$ bộ nhớ thay vì $O(n^2)$. Hoạt động tốt cho các bài toán lên đến ~10.000 tham số. Được dùng trong ML cổ điển (hồi quy logistic, CRF) nhưng không dùng cho học sâu.

**Natural gradient:** Sử dụng ma trận thông tin Fisher (kỳ vọng của ma trận Hessian của hàm log-likelihood) thay cho ma trận Hessian tiêu chuẩn. Cách này tính đến cấu trúc hình học của các phân phối xác suất. K-FAC (Kronecker-Factored Approximate Curvature) xấp xỉ ma trận Fisher dưới dạng tích Kronecker, giúp nó trở nên khả thi cho mạng nơ-ron.

**Tối ưu hóa không cần Hessian (Hessian-free optimization):** Sử dụng gradient liên hợp (conjugate gradient) để giải $Hx = g$ mà không bao giờ cần tạo ra ma trận $H$. Chỉ cần tích giữa Hessian và vector, vốn có thể tính trong thời gian $O(n)$ thông qua đạo hàm tự động.

**Xấp xỉ đường chéo:** Moment bậc hai của Adam là một xấp xỉ đường chéo cho đường chéo chính của ma trận Hessian. AdaHessian mở rộng ý tưởng này bằng cách sử dụng các phần tử đường chéo thực sự của Hessian thông qua bộ ước lượng Hutchinson.

| Phương pháp | Bộ nhớ | Chi phí mỗi bước | Khi nào nên dùng |
|--------|--------|--------------|-------------|
| Gradient descent | $O(n)$ | $O(n)$ | Cơ sở (baseline), mô hình lớn |
| Phương pháp Newton | $O(n^2)$ | $O(n^3)$ | Bài toán lồi nhỏ |
| L-BFGS | $O(mn)$ | $O(mn)$ | Bài toán lồi cỡ vừa |
| Adam | $O(n)$ | $O(n)$ | Mặc định cho học sâu |
| K-FAC | $O(n)$ | $O(n)$ mỗi tầng | Nghiên cứu, huấn luyện batch lớn |

```figure
convex-vs-nonconvex
```

## Thực hành xây dựng

### Bước 1: Bộ kiểm tra tính lồi

Xây dựng một hàm kiểm tra tính lồi bằng thực nghiệm thông qua việc lấy mẫu các điểm và kiểm tra định nghĩa.

```python
import random
import math

def check_convexity(f, dim, bounds=(-5, 5), samples=1000):
    violations = 0
    for _ in range(samples):
        x = [random.uniform(*bounds) for _ in range(dim)]
        y = [random.uniform(*bounds) for _ in range(dim)]
        t = random.uniform(0, 1)
        mid = [t * xi + (1 - t) * yi for xi, yi in zip(x, y)]
        lhs = f(mid)
        rhs = t * f(x) + (1 - t) * f(y)
        if lhs > rhs + 1e-10:
            violations += 1
    return violations == 0, violations
```

### Bước 2: Phương pháp Newton trong 2D

Cài đặt phương pháp Newton sử dụng ma trận Hessian tường minh. So sánh tốc độ hội tụ với gradient descent.

```python
def newtons_method(f, grad_f, hessian_f, x0, steps=50, tol=1e-12):
    x = list(x0)
    history = [x[:]]
    for _ in range(steps):
        g = grad_f(x)
        H = hessian_f(x)
        det = H[0][0] * H[1][1] - H[0][1] * H[1][0]
        if abs(det) < 1e-15:
            break
        H_inv = [
            [H[1][1] / det, -H[0][1] / det],
            [-H[1][0] / det, H[0][0] / det],
        ]
        dx = [
            H_inv[0][0] * g[0] + H_inv[0][1] * g[1],
            H_inv[1][0] * g[0] + H_inv[1][1] * g[1],
        ]
        x = [x[0] - dx[0], x[1] - dx[1]]
        history.append(x[:])
        if sum(gi ** 2 for gi in g) < tol:
            break
    return history
```

### Bước 3: Bộ giải nhân tử Lagrange

Giải bài toán tối ưu hóa có ràng buộc bằng cách sử dụng gradient descent trên hàm Lagrange.

```python
def lagrange_solve(f_grad, g_val, g_grad, x0, lr=0.01,
                   lr_lambda=0.01, steps=5000):
    x = list(x0)
    lam = 0.0
    history = []
    for _ in range(steps):
        fg = f_grad(x)
        gv = g_val(x)
        gg = g_grad(x)
        x = [
            xi - lr * (fgi + lam * ggi)
            for xi, fgi, ggi in zip(x, fg, gg)
        ]
        lam = lam + lr_lambda * gv
        history.append((x[:], lam, gv))
    return history
```

### Bước 4: So sánh phương pháp bậc nhất và bậc hai

Chạy gradient descent và phương pháp Newton trên cùng một hàm bậc hai. Đếm số bước cần thiết để hội tụ.

```python
def quadratic(x):
    return 5 * x[0] ** 2 + x[1] ** 2

def quadratic_grad(x):
    return [10 * x[0], 2 * x[1]]

def quadratic_hessian(x):
    return [[10, 0], [0, 2]]
```

Phương pháp Newton sẽ hội tụ chỉ trong 1 bước (nó cho nghiệm chính xác với hàm bậc hai). Gradient descent sẽ mất hàng trăm bước bởi vì các giá trị riêng của ma trận Hessian chênh lệch nhau 5 lần, tạo ra một thung lũng kéo dài.

## Ứng dụng thực tế

Phân tích tính lồi áp dụng trực tiếp khi lựa chọn các mô hình và bộ giải trong ML.

Đối với các bài toán lồi (hồi quy logistic, SVM, LASSO):
- Sử dụng các bộ giải chuyên dụng (liblinear, CVXPY, scipy.optimize.minimize với method='L-BFGS-B')
- Kỳ vọng một nghiệm toàn cục duy nhất
- Các phương pháp bậc hai khả thi và nhanh chóng

Đối với các bài toán không lồi (mạng nơ-ron):
- Sử dụng các phương pháp bậc nhất (SGD, Adam)
- Chấp nhận rằng nghiệm phụ thuộc vào khởi tạo và tính ngẫu nhiên
- Tận dụng quá tham số hóa, nhiễu và lịch trình tốc độ học làm điều chuẩn ngầm
- Không lãng phí thời gian tìm kiếm cực tiểu toàn cục. Một cực tiểu cục bộ tốt là đủ.

```python
from scipy.optimize import minimize

result = minimize(
    fun=lambda w: sum((y - X @ w) ** 2) + 0.1 * sum(w ** 2),
    x0=np.zeros(d),
    method='L-BFGS-B',
    jac=lambda w: -2 * X.T @ (y - X @ w) + 0.2 * w,
)
```

Với SVM, công thức dạng đối ngẫu cho phép bạn sử dụng thủ thuật hạt nhân:

```python
from sklearn.svm import SVC

svm = SVC(kernel='rbf', C=1.0)
svm.fit(X_train, y_train)
print(f"Support vectors: {svm.n_support_}")
```

## Bài tập

1. **Bộ sưu tập kiểm tra tính lồi.** Kiểm tra tính lồi của các hàm sau bằng bộ kiểm tra: $f(x) = x^4$, $f(x) = \sin(x)$, $f(x,y) = x^2 + y^2$, $f(x,y) = xy$, $f(x) = \max(x, 0)$. Giải thích tại sao mỗi kết quả lại hợp lý.

2. **Cuộc đua giữa Newton và gradient descent.** Chạy cả hai phương pháp trên hàm $f(x,y) = 50x^2 + y^2$ từ điểm xuất phát $(10, 10)$. Mỗi phương pháp cần bao nhiêu bước để đạt giá trị hàm mất mát < 1e-10? Điều gì xảy ra với gradient descent khi chỉ số điều kiện (tỷ số giữa giá trị riêng lớn nhất và nhỏ nhất của ma trận Hessian) tăng lên?

3. **Hình học của nhân tử Lagrange.** Cực tiểu hóa $f(x,y) = (x-3)^2 + (y-3)^2$ thỏa mãn $x + 2y = 4$. Xác minh nghiệm bằng cách kiểm tra xem gradient của $f$ có song song với gradient của $g$ tại điểm nghiệm hay không.

4. **Ràng buộc điều chuẩn.** Cài đặt bài toán tối ưu hóa có ràng buộc L1: cực tiểu hóa $(x-3)^2 + (y-2)^2$ thỏa mãn $\lvert x \rvert + \lvert y \rvert \le 1$. Chứng minh rằng nghiệm có một tọa độ bằng không (tính thưa sinh ra từ ràng buộc hình thoi).

5. **Phân tích giá trị riêng của ma trận Hessian.** Tính ma trận Hessian của hàm Rosenbrock tại (1,1) và tại (-1,1). Tính các giá trị riêng tại cả hai điểm. Các giá trị riêng cho bạn biết điều gì về độ cong tại điểm cực tiểu so với khi ở xa nó?

### Gợi ý

**Bài tập 1.** Hãy dự đoán từng kết quả trước khi chạy `check_convexity`: trong 1 chiều, hãy xem dấu của $f''(x)$; trong 2 chiều, hãy xem các giá trị riêng của ma trận Hessian. Với $f(x,y) = xy$, ma trận Hessian có các giá trị riêng là 1 và -1, do đó bộ kiểm tra phải báo rằng hàm này không lồi.

**Bài tập 2.** Gọi `optimize_gd` và `newtons_method` cùng với gradient và Hessian của $f$. Phương pháp Newton giải một hàm bậc hai trong một bước. Với gradient descent, tốc độ học phải nhỏ hơn $2/100$ do số hạng $50x^2$, vì vậy hướng $y$ di chuyển rất chậm. Lặp lại với $100x^2$ và đếm lại số bước.

**Bài tập 3.** Sử dụng `lagrange_solve` với $g(x,y) = x + 2y - 4$. Tại đáp án thu được, kiểm tra xem $x + 2y = 4$ và $\nabla f = (2(x-3), 2(y-3))$ có là bội số của $\nabla g = (1, 2)$ hay không.

**Bài tập 4.** Cực tiểu không ràng buộc (3, 2) nằm ngoài hình thoi, nên đáp án sẽ nằm trên biên của nó. Sử dụng gradient descent có chiếu (projected gradient descent): thực hiện một bước gradient, sau đó chiếu ngược trở lại miền $\lvert x \rvert + \lvert y \rvert \le 1$. Kiểm tra xem kết quả có thỏa mãn dấu bằng của ràng buộc không và so sánh với `demo_regularization_geometry`.

**Bài tập 5.** Gọi `rosenbrock_hessian` tại mỗi điểm và truyền kết quả vào `hessian_eigenvalues_2d`. Tại (1, 1), cả hai giá trị riêng đều dương và tỷ số giữa chúng rất lớn, vì vậy thung lũng rất hẹp theo một hướng và phẳng theo hướng còn lại. So sánh tỷ số đó với tỷ số tại (-1, 1).

## Thuật ngữ chính

| Thuật ngữ | Ý nghĩa |
|------|---------------|
| Tập lồi (Convex set) | Tập hợp mà đoạn thẳng nối bất kỳ hai điểm nào trong tập cũng nằm hoàn toàn bên trong tập đó |
| Hàm lồi (Convex function) | Hàm mà đoạn thẳng nối hai điểm bất kỳ trên đồ thị của nó nằm phía trên hoặc trùng với đồ thị. Tương đương với việc ma trận Hessian nửa xác định dương ở mọi nơi |
| Cực tiểu cục bộ (Local minimum) | Điểm thấp hơn tất cả các điểm lân cận. Với hàm lồi, mọi cực tiểu cục bộ đều là cực tiểu toàn cục |
| Cực tiểu toàn cục (Global minimum) | Điểm thấp nhất của hàm trên toàn bộ miền xác định của nó |
| Ma trận Hessian (Hessian matrix) | Ma trận chứa tất cả các đạo hàm riêng bậc hai. Mã hóa thông tin về độ cong |
| Nửa xác định dương (Positive semidefinite) | Ma trận có tất cả các giá trị riêng đều không âm. Là phiên bản nhiều chiều của điều kiện "đạo hàm bậc hai >= 0" |
| Chỉ số điều kiện (Condition number) | Tỷ số giữa giá trị riêng lớn nhất và nhỏ nhất của ma trận Hessian. Chỉ số điều kiện cao đồng nghĩa với thung lũng kéo dài và gradient descent hội tụ chậm |
| Phương pháp Newton (Newton's method) | Bộ tối ưu hóa bậc hai sử dụng nghịch đảo ma trận Hessian để xác định hướng và kích thước bước. Có tốc độ hội tụ bậc hai gần cực tiểu |
| Nhân tử Lagrange (Lagrange multiplier) | Biến được đưa thêm vào để chuyển một bài toán tối ưu hóa có ràng buộc thành bài toán không ràng buộc |
| Điều kiện KKT (KKT conditions) | Điều kiện cần cho tính tối ưu với các ràng buộc bất đẳng thức. Tổng quát hóa nhân tử Lagrange |
| Điều kiện bù (Complementary slackness) | Tại nghiệm, hoặc là ràng buộc đang hoạt động hoặc là nhân tử của nó bằng không. Không bao giờ cả hai cùng khác không |
| Tính đối ngẫu (Duality) | Mọi bài toán có ràng buộc đều có một bài toán đối ngẫu song hành. Với bài toán lồi, cả hai có cùng giá trị tối ưu |
| Đối ngẫu mạnh (Strong duality) | Giá trị tối ưu của bài toán gốc và bài toán đối ngẫu bằng nhau. Đúng với các bài toán lồi thỏa mãn điều kiện Slater |
| L-BFGS | Phương pháp bậc hai xấp xỉ, lưu trữ $m$ hiệu gradient gần nhất thay vì toàn bộ ma trận Hessian |
| Điểm yên ngựa (Saddle point) | Điểm mà tại đó gradient bằng không nhưng là cực tiểu theo một số hướng và là cực đại theo các hướng khác |
| Quá tham số hóa (Overparameterization) | Sử dụng nhiều tham số hơn số lượng mẫu huấn luyện. Giúp làm mượt bề mặt hàm mất mát và giảm các cực tiểu cục bộ xấu |

## Tài liệu đọc thêm

- [Boyd & Vandenberghe: Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/) - cuốn giáo trình tiêu chuẩn, có sẵn miễn phí trực tuyến
- [Bottou, Curtis, Nocedal: Optimization Methods for Large-Scale Machine Learning (2018)](https://arxiv.org/abs/1606.04838) - cầu nối giữa lý thuyết tối ưu hóa lồi và thực tiễn học sâu
- [Choromanska et al.: The Loss Surfaces of Multilayer Networks (2015)](https://arxiv.org/abs/1412.0233) - lý giải vì sao bề mặt hàm mất mát không lồi của mạng nơ-ron không tệ như vẻ bề ngoài
- [Nocedal & Wright: Numerical Optimization](https://link.springer.com/book/10.1007/978-0-387-40065-5) - tài liệu tham khảo toàn diện về phương pháp Newton, L-BFGS và tối ưu hóa có ràng buộc
