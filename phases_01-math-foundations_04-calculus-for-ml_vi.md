# Giải tích cho Học máy (Calculus for Machine Learning)

> Đạo hàm cho bạn biết hướng nào đang đi xuống dốc. Đó là tất cả những gì một mạng nơ-ron cần để học.

**Loại:** Lý thuyết & Thực hành (Learn)
**Language:** Python
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 01-03
**Time:** ~60 minutes

## Mục tiêu học tập

- Tính đạo hàm số (numerical) và đạo hàm giải tích (analytical) cho các hàm phổ biến trong ML ($x^2$, sigmoid, cross-entropy)
- Tự cài đặt thuật toán hạ gradient (gradient descent) từ đầu để tối thiểu hóa hàm mất mát trong không gian 1D và 2D
- Tìm đạo hàm của mô hình hồi quy tuyến tính và huấn luyện nó thông qua việc cập nhật trọng số thủ công
- Giải thích ma trận Hessian, xấp xỉ chuỗi Taylor và mối liên hệ của chúng với các phương pháp tối ưu hóa

## Vấn đề đặt ra

Bạn có một mạng nơ-ron với hàng triệu trọng số. Mỗi trọng số giống như một núm vặn. Bạn cần tìm ra hướng vặn cho từng chiếc núm một để giúp mô hình bớt sai đi một chút. Giải tích sẽ chỉ cho bạn hướng đi đó.

Nếu không có giải tích, việc huấn luyện mạng nơ-ron đồng nghĩa với việc thử thay đổi ngẫu nhiên và cầu may. Với đạo hàm, bạn biết chính xác mỗi trọng số ảnh hưởng đến sai số như thế nào. Bạn vặn đúng chiều cho mọi chiếc núm, ở mọi thời điểm.

## Khái niệm cốt lõi

### Đạo hàm là gì?

Đạo hàm đo lường tốc độ biến thiên. Với một hàm số $y = f(x)$, đạo hàm $f'(x)$ cho bạn biết: nếu bạn nhích $x$ đi một lượng siêu nhỏ, thì $y$ sẽ thay đổi bao nhiêu?

Về mặt hình học, đạo hàm là độ dốc của đường tiếp tuyến tại một điểm.

**$f(x) = x^2$:**

| $x$ | $f(x)$ | $f'(x)$ (độ dốc) |
|---|------|---------------|
| 0 | 0    | 0 (phẳng, ở ngay đáy) |
| 1 | 1    | 2 |
| 2 | 4    | 4 (độ dốc tiếp tuyến tại điểm này) |
| 3 | 9    | 6 |

Tại $x=2$, độ dốc là 4. Nếu bạn dịch chuyển $x$ sang phải một chút xíu, $y$ sẽ tăng lên khoảng 4 lần lượng đó. Tại $x=0$, độ dốc bằng 0. Bạn đang đứng ở đáy của cái bát.

Định nghĩa chính thức:

```math
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
```

Trong lập trình, bạn bỏ qua giới hạn ($ \lim $) và chỉ cần dùng một giá trị $h$. Đó chính là đạo hàm số (numerical derivative).

### Đạo hàm riêng: xét từng biến một

Các hàm số thực tế có rất nhiều đầu vào. Hàm mất mát của mạng nơ-ron phụ thuộc vào hàng ngàn trọng số. Đạo hàm riêng giữ cố định tất cả các biến ngoại trừ một biến, sau đó lấy đạo hàm theo đúng biến đó.

```math
\begin{aligned}
f(x, y) &= x^2 + 3xy + y^2 \\[4pt]
\frac{\partial f}{\partial x} &= 2x + 3y \quad \text{(coi } y \text{ là hằng số)} \\
\frac{\partial f}{\partial y} &= 3x + 2y \quad \text{(coi } x \text{ là hằng số)}
\end{aligned}
```

Mỗi đạo hàm riêng trả lời cho câu hỏi: nếu tôi chỉ nhích riêng trọng số này, hàm mất mát sẽ thay đổi ra sao?

### Gradient: vectơ chứa tất cả các đạo hàm riêng

Gradient gom mọi đạo hàm riêng vào trong một vectơ duy nhất. Với hàm $f(x, y, z)$, gradient là:

```math
\nabla f = \left[ \frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z} \right]
```

Gradient luôn chỉ theo hướng tăng dốc nhất (steepest ascent). Để tối thiểu hóa (tìm giá trị nhỏ nhất) một hàm số, hãy đi theo hướng ngược lại.

**Biểu đồ đường đồng mức của $f(x,y) = x^2 + y^2$:**

Hàm số này tạo thành hình cái bát với các đường tròn đồng tâm làm đường đồng mức. Điểm cực tiểu nằm tại (0, 0).

| Điểm | $\nabla f$ | $-\nabla f$ (hướng đi xuống) |
|-------|--------|----------------------------|
| (1, 1) | [2, 2] (chỉ lên dốc, rời xa cực tiểu) | [-2, -2] (chỉ xuống dốc, tiến về cực tiểu) |
| (0, 0) | [0, 0] (bằng phẳng, ngay tại cực tiểu) | [0, 0] |

Đây chính là hình ảnh trực quan của thuật toán hạ gradient (gradient descent). Tính gradient, đảo dấu nó, và bước đi một bước.

### Mối liên hệ với tối ưu hóa

Huấn luyện mạng nơ-ron chính là bài toán tối ưu hóa. Bạn có một hàm mất mát $L(w_1, w_2, \ldots, w_n)$ đo lường mức độ sai lệch của mô hình. Bạn muốn làm cho nó nhỏ nhất có thể.

```
Quy tắc cập nhật của Hạ gradient (Gradient descent):

  w_new = w_old - tốc_độ_học * dL/dw

Đối với mỗi trọng số:
  1. Tính đạo hàm riêng của hàm mất mát theo trọng số đó
  2. Trừ trọng số đi một bội số nhỏ của đạo hàm vừa tính
  3. Lặp lại
```

Tốc độ học (learning rate) kiểm soát độ lớn của mỗi bước đi. Quá lớn thì bạn sẽ bước vọt qua đích. Quá nhỏ thì bạn sẽ bò như sên.

**Bề mặt hàm mất mát (lát cắt 1D):**

Hàm mất mát $L(w)$ tạo thành một đường cong có đỉnh và thung lũng khi trọng số $w$ thay đổi.

| Đặc điểm | Mô tả |
|---------|-------------|
| Cực tiểu toàn cục (Global minimum) | Điểm thấp nhất trên toàn bộ đường cong --  giải pháp tốt nhất |
| Cực tiểu cục bộ (Local minimum) | Một thung lũng thấp hơn các vùng lân cận nhưng không phải thấp nhất toàn cục |
| Độ dốc (Slope) | Hạ gradient đi theo độ dốc hướng xuống từ bất kỳ điểm xuất phát nào |

Hạ gradient luôn lần theo độ dốc để đi xuống. Nó có thể bị mắc kẹt ở các cực tiểu cục bộ, nhưng trong không gian nhiều chiều (hàng triệu trọng số), điều này hiếm khi là vấn đề lớn trên thực tế.

### Đạo hàm số vs Đạo hàm giải tích

Có hai cách để tính một đạo hàm.

Đạo hàm giải tích (Analytical): áp dụng các quy tắc giải tích bằng tay. Với $f(x) = x^2$, đạo hàm là $f'(x) = 2x$. Chính xác tuyệt đối. Tốc độ nhanh.

Đạo hàm số (Numerical): tính xấp xỉ bằng định nghĩa. Tính $f(x+h)$ và $f(x-h)$ với một giá trị $h$, siêu nhỏ, sau đó lấy hiệu số.

```
Đạo hàm số (sai phân trung tâm):

f'(x) ~= f(x + h) - f(x - h)
          -----------------------
                  2h

h = 0.0001 hoạt động rất tốt trong thực tế
```

Đạo hàm số chạy chậm hơn nhưng áp dụng được cho mọi hàm số. Đạo hàm giải tích chạy nhanh nhưng đòi hỏi bạn phải tự biến đổi công thức. Các framework mạng nơ-ron sử dụng cách tiếp cận thứ ba: vi phân tự động (automatic differentiation), giúp tính toán đạo hàm chính xác một cách máy móc. Bạn sẽ gặp khái niệm này ở Giai đoạn 3.

### Đạo hàm tính tay cho các hàm đơn giản

Đây là những công thức đạo hàm bạn sẽ gặp đi gặp lại trong ML.

```
Hàm số             Đạo hàm                Ứng dụng trong
--------           ----------             -------
f(x) = x^2         f'(x) = 2x             Hàm mất mát (MSE)
f(x) = wx + b      f'(w) = x              Lớp tuyến tính (gradient theo trọng số)
                   f'(b) = 1              Lớp tuyến tính (gradient theo độ lệch bias)
                   f'(x) = w              Lớp tuyến tính (gradient theo đầu vào)
f(x) = e^x         f'(x) = e^x            Softmax, cơ chế attention
f(x) = ln(x)       f'(x) = 1/x            Hàm mất mát Cross-entropy
f(x) = 1/(1+e^-x)  f'(x) = f(x)(1-f(x))   Hàm kích hoạt Sigmoid
```

Với $f(x) = x^2$:

```
f(x) = x^2    f'(x) = 2x

  x    f(x)   f'(x)    ý nghĩa
  -2    4      -4      dốc nghiêng sang trái (đang giảm)
  -1    1      -2      dốc nghiêng sang trái (đang giảm)
   0    0       0      phẳng (cực tiểu!)
   1    1       2      dốc nghiêng sang phải (đang tăng)
   2    4       4      dốc nghiêng sang phải (đang tăng)
```

Với $f(w) = wx + b$ khi $x=3$, $b=1$:

```
f(w) = 3w + 1    f'(w) = 3

Đạo hàm theo w chính là x.
Nếu x lớn, một thay đổi nhỏ ở w sẽ gây ra thay đổi lớn ở đầu ra.
```

### Quy tắc dây chuyền (Chain rule)

Khi các hàm số lồng ghép vào nhau (hàm hợp), quy tắc dây chuyền sẽ chỉ cho bạn cách lấy đạo hàm.

```
Nếu y = f(g(x)), thì dy/dx = f'(g(x)) * g'(x)

Ví dụ: y = (3x + 1)^2
  hàm ngoài: f(u) = u^2       f'(u) = 2u
  hàm trong: g(x) = 3x + 1    g'(x) = 3
  dy/dx = 2(3x + 1) * 3 = 6(3x + 1)
```

Mạng nơ-ron là các chuỗi hàm hợp: đầu vào -> tuyến tính -> kích hoạt -> tuyến tính -> kích hoạt -> mất mát. Lan truyền ngược (Backpropagation) chính là quy tắc dây chuyền được áp dụng lặp đi lặp lại từ đầu ra ngược về đầu vào. Toàn bộ thuật toán chỉ có vậy.

### Ma trận Hessian

Gradient cho bạn biết độ dốc. Ma trận Hessian cho bạn biết độ cong.

Hessian là ma trận chứa các đạo hàm riêng bậc hai. Với hàm số $f(x_1, x_2, \ldots, x_n)$, phần tử tại hàng i, cột j của ma trận Hessian là:

```math
H_{ij} = \frac{\partial^2 f}{\partial x_i \, \partial x_j}
```

Với hàm 2 biến $f(x, y)$:

```math
H = \begin{bmatrix} \dfrac{\partial^2 f}{\partial x^2} & \dfrac{\partial^2 f}{\partial x \, \partial y} \\[8pt] \dfrac{\partial^2 f}{\partial y \, \partial x} & \dfrac{\partial^2 f}{\partial y^2} \end{bmatrix}
```

**Ma trận Hessian cho biết điều gì tại một điểm tới hạn (nơi gradient = 0):**

| Tính chất của Hessian | Ý nghĩa | Bề mặt ví dụ |
|-----------------|---------|-----------------|
| Xác định dương (mọi trị riêng > 0) | Cực tiểu cục bộ | Cái bát ngửa lên |
| Xác định âm (mọi trị riêng < 0) | Cực đại cục bộ | Cái bát úp xuống |
| Không xác định (trị riêng trái dấu) | Điểm yên ngựa (Saddle point) | Hình yên ngựa |

**Ví dụ:** $f(x, y) = x^2 - y^2$ (một hàm yên ngựa)

```
df/dx = 2x       df/dy = -2y
d^2f/dx^2 = 2    d^2f/dy^2 = -2    d^2f/dxdy = 0

H = | 2   0 |
    | 0  -2 |

Trị riêng: 2 và  -2 (một dương, một âm)
--> Điểm yên ngựa tại (0, 0)
```

So sánh với $f(x, y) = x^2 + y^2$ (một cái bát):

```
H = | 2  0 |
    | 0  2 |

Trị riêng: 2 và 2 (cả hai đều dương)
--> Cực tiểu cục bộ tại (0, 0)
```

**Tại sao ma trận Hessian quan trọng trong ML:**

Phương pháp Newton sử dụng ma trận Hessian để thực hiện các bước tối ưu hóa tốt hơn hạ gradient. Thay vì chỉ đi theo độ dốc, nó tính đến cả độ cong:

```math
\begin{aligned}
\text{Newton's update:} \quad & w_{\text{new}} = w_{\text{old}} - H^{-1} \cdot \text{gradient} \\
\text{Gradient descent:} \quad & w_{\text{new}} = w_{\text{old}} - \text{lr} \cdot \text{gradient}
\end{aligned}
```

Phương pháp Newton hội tụ nhanh hơn vì ma trận Hessian "điều chỉnh tỷ lệ" của gradient -- hướng dốc đứng sẽ có bước đi nhỏ hơn, hướng thoải sẽ có bước đi lớn hơn.

Vấn đề nằm ở chỗ: với một mạng nơ-ron có $N$ tham số, ma trận Hessian có kích thước $N \times N$. Một mô hình có 1 triệu tham số sẽ cần một ma trận lên tới 1 nghìn tỷ phần tử. Đó là lý do chúng ta phải dùng các phương pháp xấp xỉ.

| Phương pháp | Dữ liệu sử dụng | Chi phí | Tốc độ hội tụ |
|--------|-------------|------|-------------|
| Hạ gradient (Gradient descent) | Chỉ đạo hàm bậc nhất | $O(N)$ mỗi bước | Chậm (tuyến tính) |
| Phương pháp Newton | Toàn bộ ma trận Hessian | $O(N^3)$ mỗi bước | Nhanh (bậc hai) |
| L-BFGS | Xấp xỉ Hessian từ lịch sử gradient | $O(N)$ mỗi bước | Trung bình (siêu tuyến tính) |
| Adam | Tốc độ thích ứng từng tham số (xấp xỉ Hessian đường chéo) | $O(N)$ mỗi bước | Trung bình |
| Natural gradient | Ma trận thông tin Fisher (Hessian thống kê) | $O(N^2)$ mỗi bước | Nhanh |

Trong thực tế, Adam là trình tối ưu hóa mặc định cho học sâu (deep learning). Nó xấp xỉ thông tin bậc hai một cách tiết kiệm bằng cách theo dõi trung bình trượt và phương sai của gradient cho từng tham số.

### Xấp xỉ chuỗi Taylor

Bất kỳ hàm trơn nào cũng có thể được xấp xỉ cục bộ bằng một đa thức:

```math
f(x + h) = f(x) + f'(x)\,h + \frac{1}{2} f''(x)\,h^2 + \frac{1}{6} f'''(x)\,h^3 + \cdots
```

Bạn đưa vào càng nhiều số hạng, phép xấp xỉ càng chính xác -- nhưng chỉ ở vùng lân cận điểm $x$.

**Tại sao chuỗi Taylor quan trọng đối với ML:**

- **Taylor bậc nhất = Hạ gradient.** Khi dùng $f(x + h) \approx f(x) + f'(x) h$, bạn đang thực hiện một phép xấp xỉ tuyến tính. Hạ gradient tối thiểu hóa mô hình tuyến tính này để chọn bước đi $h = -\text{lr} \cdot f'(x)$.

- **Taylor bậc hai = Phương pháp Newton.** Sử dụng $f(x + h) \approx f(x) + f'(x) h + \frac{1}{2} f''(x) h^2$, bạn nhận được một mô hình bậc hai. Tối thiểu hóa nó cho ra $h = -f'(x)/f''(x)$ -- chính là bước nhảy Newton.

- **Thiết kế hàm mất mát.** MSE và cross-entropy là các hàm trơn, nghĩa là khai triển Taylor của chúng hoạt động rất ổn định. Điều này không phải ngẫu nhiên. Các hàm mất mát trơn giúp quá trình tối ưu hóa có thể dự đoán được.

```
Bậc xấp xỉ             Yếu tố nắm bắt      Phương pháp tối ưu
-------------------    -----------------   -------------------
Bậc 0 (hằng số)        Chỉ giá trị         Tìm kiếm ngẫu nhiên
Bậc 1 (tuyến tính)     Độ dốc              Hạ gradient
Bậc 2 (bậc hai)        Độ cong             Phương pháp Newton
Các bậc cao hơn        Cấu trúc chi tiết   Hiếm dùng trong ML
```

Điểm mấu chốt: mọi phương pháp tối ưu hóa dựa trên gradient thực chất đều là việc xấp xỉ hàm mất mát ở mức cục bộ và bước tới điểm cực tiểu của phép xấp xỉ đó.

### Tích phân trong ML

Đạo hàm cho biết tốc độ biến thiên. Tích phân tính toán sự tích lũy -- diện tích nằm dưới đường cong.

Trong ML, bạn hiếm khi tính tích phân bằng tay, nhưng khái niệm của nó xuất hiện ở khắp mọi nơi:

**Xác suất.** Đối với một biến ngẫu nhiên liên tục có hàm mật độ $p(x)$:

```math
P(a < X < b) = \int_a^b p(x) \, dx
```

Diện tích dưới đường cong mật độ xác suất giữa $a$ và  $b$ chính là xác suất rơi vào khoảng đó.

**Giá trị kỳ vọng.** Kết quả trung bình được tính trọng số theo xác suất:

```math
\mathbb{E}[f(X)] = \int f(x) \, p(x) \, dx
```

Mất mát kỳ vọng trên một phân phối dữ liệu là một tích phân. Quá trình huấn luyện sẽ tối thiểu hóa một phép xấp xỉ thực nghiệm của tích phân này.

**Phân kỳ KL (KL divergence).** Đo lường mức độ khác biệt giữa hai phân phối xác suất:

```math
\mathrm{KL}(p \,\|\, q) = \int p(x) \log \frac{p(x)}{q(x)} \, dx
```

Được dùng trong mạng VAE, chưng cất tri thức (knowledge distillation) và suy luận Bayes.

**Hằng số chuẩn hóa.** Trong suy luận Bayes:

```math
p(w \mid \text{dữ liệu}) = \frac{p(\text{dữ liệu} \mid w) \, p(w)}{\int p(\text{dữ liệu} \mid w) \, p(w) \, dw}
```

Mẫu số là một tích phân trên toàn bộ các giá trị tham số có thể có. Nó thường không thể tính toán trực tiếp được, đó là lý do chúng ta phải dùng các phép xấp xỉ như MCMC và suy luận biến phân.

| Khái niệm tích phân | Nơi xuất hiện trong ML |
|-----------------|----------------------|
| Diện tích dưới đường cong | Tính xác suất từ hàm mật độ |
| Giá trị kỳ vọng | Hàm mất mát, tối thiểu hóa rủi ro |
| Phân kỳ KL | Mạng VAE, tối ưu hóa chính sách, chưng cất mô hình |
| Chuẩn hóa | Hậu nghiệm Bayes, mẫu số của hàm softmax |
| Hợp lý biên (Marginal likelihood) | So sánh mô hình, cận dưới bằng chứng (ELBO) |

### Quy tắc dây chuyền đa biến trong Đồ thị tính toán

Quy tắc dây chuyền không chỉ áp dụng cho các hàm vô hướng xếp thành hàng dọc. Trong mạng nơ-ron, các biến phân nhánh và hợp nhất với nhau. Dưới đây là cách các đạo hàm chảy qua một lượt truyền xuôi (forward pass) đơn giản:

```mermaid
graph LR
    x["x (đầu vào)"] -->|"*w"| z1["z1 = w*x"]
    z1 -->|"+b"| z2["z2 = w*x + b"]
    z2 -->|"sigmoid"| a["a = sigmoid(z2)"]
    a -->|"hàm mất mát"| L["L = -(y*log(a) + (1-y)*log(1-a))"]
```

Lượt truyền ngược (backward pass) tính toán gradient từ phải sang trái:

```mermaid
graph RL
    dL["dL/dL = 1"] -->|"dL/da"| da["dL/da = -y/a + (1-y)/(1-a)"]
    da -->|"da/dz2 = a(1-a)"| dz2["dL/dz2 = dL/da * a(1-a)"]
    dz2 -->|"dz2/dw = x"| dw["dL/dw = dL/dz2 * x"]
    dz2 -->|"dz2/db = 1"| db["dL/db = dL/dz2 * 1"]
```

Mỗi mũi tên nhân thêm với đạo hàm cục bộ tại nút đó. Gradient của bất kỳ tham số nào chính là tích của tất cả các đạo hàm cục bộ dọc theo đường đi từ hàm mất mát về tới tham số đó. Khi các nhánh tách ra và gộp lại, bạn cộng các thành phần đóng góp với nhau (quy tắc dây chuyền đa biến).

Lan truyền ngược chỉ đơn giản là vậy: quy tắc dây chuyền được áp dụng một cách có hệ thống xuyên qua đồ thị tính toán, từ đầu ra ngược về đầu vào.

### Ma trận Jacobian

Khi một hàm ánh xạ từ một vectơ sang một vectơ (ví dụ như một lớp trong mạng nơ-ron), đạo hàm của nó là một ma trận. Ma trận Jacobian chứa mọi đạo hàm riêng của từng đầu ra theo từng đầu vào.

Với  $f: \mathbb{R}^n \to \mathbb{R}^m$, ma trận Jacobian $J$ là một ma trận kích thước $m \times n$ :

| | $x_1$ | $x_2$ | ... | $x_n$ |
|---|---|---|---|---|
| $f_1$ | $\partial f_1/\partial x_1$ | $\partial f_1/\partial x_2$ | ... | $\partial f_1/\partial x_n$ |
| $f_2$ | $\partial f_2/\partial x_1$ | $\partial f_2/\partial x_2$ | ... | $\partial f_2/\partial x_n$ |
| ... | ... | ... | ... | ... |
| $f_m$ | $\partial f_m/\partial x_1$ | $\partial f_m/\partial x_2$ | ... | $\partial f_m/\partial x_n$ |

Bạn sẽ không phải tính tay ma trận Jacobian cho mạng nơ-ron. PyTorch sẽ lo việc đó. Nhưng việc biết sự tồn tại của nó giúp bạn hiểu rõ kích thước dữ liệu trong lan truyền ngược: nếu một lớp ánh xạ từ $\mathbb{R}^n$ sang  $\mathbb{R}^m$, Jacobian của nó có cỡ $m \times n$. Gradient sẽ chảy ngược lại thông qua ma trận chuyển vị của ma trận này.

### Tại sao điều này quan trọng với mạng nơ-ron

Mỗi trọng số trong mạng nơ-ron đều nhận được một giá trị gradient. Gradient cho bạn biết cách điều chỉnh trọng số đó để giảm thiểu sai số.

```mermaid
graph LR
    subgraph Forward["Truyền xuôi (Forward Pass)"]
        I["đầu vào"] --> W1["W1"] --> R["relu"] --> W2["W2"] --> S["softmax"] --> L["mất mát"]
    end
```

```mermaid
graph RL
    subgraph Backward["Truyền ngược (Backward Pass)"]
        dL["dL/dloss"] --> dW2["dL/dW2"] --> d2["..."] --> dW1["dL/dW1"]
    end
```

Mỗi bước cập nhật trọng số:
- `W1 = W1 - lr * dL/dW1`
- `W2 = W2 - lr * dL/dW2`

Quá trình truyền xuôi tính toán dự đoán và độ mất mát. Quá trình truyền ngược tính toán gradient của độ mất mát theo từng trọng số. Sau đó, mọi trọng số đều bước một bước nhỏ xuống dốc. Lặp lại hàng triệu bước như vậy. Đó chính là học sâu (deep learning).

```figure
derivative-tangent
```

## Thực hành xây dựng (Build It)

### Bước 1: Tính đạo hàm số từ đầu

```python
def numerical_derivative(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)

def f(x):
    return x ** 2

for x in [-2, -1, 0, 1, 2]:
    numerical = numerical_derivative(f, x)
    analytical = 2 * x
    print(f"x={x:2d}  f'(x) số={numerical:.6f}  giải tích={analytical:.1f}")
```

Đạo hàm số khớp với đạo hàm giải tích tới nhiều chữ số thập phân.

### Bước 2: Đạo hàm riêng và gradient

```python
def numerical_gradient(f, point, h=1e-7):
    gradient = []
    for i in range(len(point)):
        point_plus = list(point)
        point_minus = list(point)
        point_plus[i] += h
        point_minus[i] -= h
        partial = (f(point_plus) - f(point_minus)) / (2 * h)
        gradient.append(partial)
    return gradient

def f_multi(point):
    x, y = point
    return x**2 + 3*x*y + y**2

grad = numerical_gradient(f_multi, [1.0, 2.0])
print(f"Gradient số tại (1,2): {[f'{g:.4f}' for g in grad]}")
print(f"Gradient giải tích tại (1,2): [2*1+3*2, 3*1+2*2] = [{2*1+3*2}, {3*1+2*2}]")
```

### Bước 3: Hạ gradient để tìm cực tiểu của f(x) = x^2

```python
x = 5.0
lr = 0.1
for step in range(20):
    grad = 2 * x
    x = x - lr * grad
    print(f"bước {step:2d}  x={x:8.4f}  f(x)={x**2:10.6f}")
```

Bắt đầu tại $x=5$, mỗi bước đi sẽ tiến gần hơn về $x=0$ (điểm cực tiểu).

### Bước 4: Hạ gradient trên hàm số 2D

```python
def f_2d(point):
    x, y = point
    return x**2 + y**2

point = [4.0, 3.0]
lr = 0.1
for step in range(30):
    grad = numerical_gradient(f_2d, point)
    point = [p - lr * g for p, g in zip(point, grad)]
    loss = f_2d(point)
    if step % 5 == 0 or step == 29:
        print(f"bước {step:2d}  điểm=({point[0]:7.4f}, {point[1]:7.4f})  f={loss:.6f}")
```

### Bước 5: So sánh đạo hàm số và đạo hàm giải tích

```python
import math

test_functions = [
    ("x^2",      lambda x: x**2,          lambda x: 2*x),
    ("x^3",      lambda x: x**3,          lambda x: 3*x**2),
    ("sin(x)",   lambda x: math.sin(x),   lambda x: math.cos(x)),
    ("e^x",      lambda x: math.exp(x),   lambda x: math.exp(x)),
    ("1/x",      lambda x: 1/x,           lambda x: -1/x**2),
]

x = 2.0
print(f"{'Hàm số':<12} {'Đạo hàm số':>12} {'Giải tích':>12} {'Sai số':>12}")
print("-" * 50)
for name, f, df in test_functions:
    num = numerical_derivative(f, x)
    ana = df(x)
    err = abs(num - ana)
    print(f"{name:<12} {num:12.6f} {ana:12.6f} {err:12.2e}")
```

### Bước 6: Tính toán ma trận Hessian bằng phương pháp số

```python
def hessian_2d(f, x, y, h=1e-5):
    fxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / (h ** 2)
    fyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / (h ** 2)
    fxy = (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4 * h ** 2)
    return [[fxx, fxy], [fxy, fyy]]

def saddle(x, y):
    return x ** 2 - y ** 2

def bowl(x, y):
    return x ** 2 + y ** 2

H_saddle = hessian_2d(saddle, 0.0, 0.0)
H_bowl = hessian_2d(bowl, 0.0, 0.0)
print(f"Hessian yên ngựa: {H_saddle}")  # [[2, 0], [0, -2]] -- mixed signs
print(f"Hessian cái bát:   {H_bowl}")    # [[2, 0], [0, 2]]  -- both positive
```

Ma trận Hessian của hàm yên ngựa có các trị riêng là 2 và -2 (trái dấu, xác nhận đây là điểm yên ngựa). Hàm cái bát có các trị riêng là 2 và 2 (đều dương, xác nhận đây là điểm cực tiểu).

### Bước 7: Xấp xỉ Taylor trong thực tế

```python
import math

def taylor_approx(f, f_prime, f_double_prime, x0, h, order=2):
    result = f(x0)
    if order >= 1:
        result += f_prime(x0) * h
    if order >= 2:
        result += 0.5 * f_double_prime(x0) * h ** 2
    return result

x0 = 0.0
for h in [0.1, 0.5, 1.0, 2.0]:
    true_val = math.sin(h)
    t1 = taylor_approx(math.sin, math.cos, lambda x: -math.sin(x), x0, h, order=1)
    t2 = taylor_approx(math.sin, math.cos, lambda x: -math.sin(x), x0, h, order=2)
    print(f"h={h:.1f}  sin(h)={true_val:.4f}  bậc1={t1:.4f}  bậc2={t2:.4f}")
```

Gần điểm $x_0=0$, $\sin(x) \approx x$ (Taylor bậc nhất). Phép xấp xỉ cực kỳ chính xác khi $h$ nhỏ nhưng bắt đầu sai lệch khi $h$ lớn. Đây là lý do tại sao hạ gradient hoạt động tốt nhất với tốc độ học nhỏ -- mỗi bước đi giả định rằng phép xấp xỉ tuyến tính đang chính xác.

### Bước 8: Ý nghĩa thực tế đối với mạng nơ-ron

```python
import random

random.seed(42)

w = random.gauss(0, 1)
b = random.gauss(0, 1)
lr = 0.01

xs = [1.0, 2.0, 3.0, 4.0, 5.0]
ys = [3.0, 5.0, 7.0, 9.0, 11.0]

for epoch in range(200):
    total_loss = 0
    dw = 0
    db = 0
    for x, y in zip(xs, ys):
        pred = w * x + b
        error = pred - y
        total_loss += error ** 2
        dw += 2 * error * x
        db += 2 * error
    dw /= len(xs)
    db /= len(xs)
    total_loss /= len(xs)
    w -= lr * dw
    b -= lr * db
    if epoch % 40 == 0 or epoch == 199:
        print(f"epoch {epoch:3d}  w={w:.4f}  b={b:.4f}  loss={total_loss:.6f}")

print(f"\nHàm học được: y = {w:.2f}x + {b:.2f}")
print(f"Hàm thực tế:  y = 2x + 1")
```

Mọi vòng lặp huấn luyện dựa trên gradient đều tuân theo khuôn mẫu này: dự đoán, tính độ mất mát, tính gradient, cập nhật trọng số.

## Ứng dụng thực tế (Use It)

Với thư viện NumPy, các phép toán tương tự sẽ chạy nhanh và gọn gàng hơn nhiều:

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)

w, b = np.random.randn(), np.random.randn()
lr = 0.01

for epoch in range(200):
    pred = w * x + b
    error = pred - y
    loss = np.mean(error ** 2)
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    w -= lr * dw
    b -= lr * db

print(f"Hàm học được: y = {w:.2f}x + {b:.2f}")
```

Bạn vừa tự tay xây dựng thuật toán hạ gradient từ con số không. PyTorch sẽ tự động hóa khâu tính toán gradient, nhưng cấu trúc vòng lặp cập nhật thì hoàn toàn giống hệt.

## Bài tập thực hành

1. Cài đặt hàm `numerical_second_derivative(f, x)` bằng cách gọi hàm `numerical_derivative` hai lần. Kiểm chứng rằng đạo hàm bậc hai của $x^3$ tại $x=2$ bằng 12.
2. Sử dụng hạ gradient để tìm điểm cực tiểu của hàm $f(x, y) = (x - 3)^2 + (y + 1)^2$. Xuất phát từ $(0, 0)$. Kết quả phải hội tụ về $(3, -1)$.
3. Thêm động lượng (momentum) vào vòng lặp hạ gradient: duy trì một vectơ vận tốc tích lũy các gradient trong quá khứ. So sánh tốc độ hội tụ giữa khi có và không có động lượng trên hàm $f(x) = x^4 - 3x^2$.

### Gợi ý

**Bài tập 1.** Định nghĩa một hàm phụ trả về `numerical_derivative(f, x)` và truyền hàm phụ đó vào `numerical_derivative` một lần nữa. Nếu kết quả bị nhiễu, hãy dùng bước nhảy lớn hơn như `h=1e-4` cho cả hai lần gọi; giá trị tại $x=2$ phải xấp xỉ 12.

**Bài tập 2.** Viết công thức gradient $(2(x - 3), 2(y + 1))$ hoặc dùng hàm `numerical_gradient`, sau đó gọi `gradient_descent_nd` từ điểm $(0, 0)$. In ra tọa độ sau mỗi 10 bước; điểm này phải tiến dần về $(3, -1)$ và độ mất mát phải giảm về gần 0.

**Bài tập 3.** Giữ lại biến vận tốc `v`, cập nhật nó theo công thức `v = momentum * v - lr * grad`, sau đó cộng `v` vào  `x`. Đếm số bước mỗi phương pháp cần để đưa gradient về gần 0; điểm cực tiểu nằm tại $x = \pm\sqrt{1.5} \approx \pm 1.225$.

## Thuật ngữ then chốt

| Thuật ngữ | Cách mọi người thường gọi | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Đạo hàm (Derivative) | "Độ dốc" | Tốc độ biến thiên của hàm số tại một điểm. Cho biết đầu ra thay đổi bao nhiêu trên mỗi đơn vị thay đổi của đầu vào |
| Đạo hàm riêng (Partial derivative) | "Đạo hàm của một biến" | Đạo hàm theo một biến duy nhất trong khi giữ nguyên tất cả các biến khác như hằng số |
| Gradient | "Hướng tăng dốc nhất" | Vectơ chứa toàn bộ các đạo hàm riêng. Chỉ theo hướng làm hàm số tăng nhanh nhất |
| Hạ gradient (Gradient descent) | "Đi xuống dốc" | Trừ các tham số đi giá trị gradient (nhân với tốc độ học) để giảm thiểu độ mất mát. Cốt lõi của việc huấn luyện mạng nơ-ron |
| Tốc độ học (Learning rate) | "Kích thước bước nhảy" | Một hằng số vô hướng kiểm soát độ lớn của mỗi bước hạ gradient. Quá lớn: phân kỳ (vọt lố). Quá nhỏ: hội tụ chậm |
| Quy tắc dây chuyền (Chain rule) | "Nhân các đạo hàm lại" | Quy tắc lấy đạo hàm của hàm hợp: $\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$. Cơ sở toán học của lan truyền ngược |
| Ma trận Jacobian | "Ma trận các đạo hàm" | Khi một hàm ánh xạ từ vectơ sang vectơ, Jacobian là ma trận chứa mọi đạo hàm riêng của đầu ra theo đầu vào |
| Đạo hàm số (Numerical derivative) | "Sai phân hữu hạn" | Xấp xỉ đạo hàm bằng cách tính giá trị hàm số tại hai điểm lân cận và tính độ dốc nối giữa chúng |
| Lan truyền ngược (Backpropagation) | "Vi phân tự động chế độ ngược" | Tính toán gradient qua từng lớp từ đầu ra ngược về đầu vào bằng quy tắc dây chuyền. Cách mạng nơ-ron học tập |
| Ma trận Hessian | "Ma trận đạo hàm bậc hai" | Ma trận chứa mọi đạo hàm riêng bậc hai. Mô tả độ cong của hàm số. Hessian xác định dương tại điểm tới hạn đồng nghĩa với cực tiểu cục bộ |
| Chuỗi Taylor (Taylor series) | "Xấp xỉ đa thức" | Xấp xỉ một hàm số quanh một điểm bằng các đạo hàm của nó: $f(x+h) \approx f(x) + f'(x)h + \frac{1}{2}f''(x)h^2 + \cdots$ Cơ sở để hiểu tại sao hạ gradient và phương pháp Newton hoạt động |
| Tích phân (Integral) | "Diện tích dưới đường cong" | Sự tích lũy của một đại lượng trên một khoảng. Trong ML, tích phân định nghĩa xác suất, giá trị kỳ vọng và phân kỳ KL |

## Tài liệu đọc thêm

- [3Blue1Brown: Essence of Calculus](https://www.3blue1brown.com/topics/calculus) - trực quan hóa sinh động về đạo hàm, tích phân và quy tắc dây chuyền
- [Stanford CS231n: Backpropagation](https://cs231n.github.io/optimization-2/) - cách gradient truyền qua các lớp của mạng nơ-ron
