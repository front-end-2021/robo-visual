# Các phương pháp lấy mẫu

> Lấy mẫu là cách AI khám phá không gian của các khả năng.

**Loại:** Thực hành
**Ngôn ngữ:** Python, TypeScript
**Điều kiện tiên quyết:** Giai đoạn 1, Bài 06-07 (Xác suất, Định lý Bayes)
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Cài đặt lấy mẫu CDF ngược, lấy mẫu từ chối và lấy mẫu tầm quan trọng từ đầu, chỉ dùng các số ngẫu nhiên phân phối đều
- Xây dựng lấy mẫu theo nhiệt độ, top-k và top-p (nucleus) để sinh token cho mô hình ngôn ngữ
- Giải thích thủ thuật tái tham số hóa và vì sao nó cho phép lan truyền ngược qua quá trình lấy mẫu trong VAE
- Chạy MCMC Metropolis-Hastings để lấy mẫu từ một phân phối mục tiêu chưa chuẩn hóa

## Vấn đề

Một mô hình ngôn ngữ xử lý xong câu lệnh của bạn và tạo ra một vector gồm 50.000 logit. Mỗi logit ứng với một token trong từ vựng của nó. Giờ nó phải chọn một token. Bằng cách nào?

Nếu nó luôn chọn token có xác suất cao nhất, mọi câu trả lời đều giống hệt nhau. Tất định. Nhàm chán. Nếu nó chọn ngẫu nhiên đều, kết quả là những chuỗi vô nghĩa. Câu trả lời nằm đâu đó giữa hai thái cực này, và nơi đó được điều khiển bởi việc lấy mẫu.

Lấy mẫu không chỉ giới hạn ở việc sinh văn bản. Học tăng cường ước lượng gradient chính sách bằng cách lấy mẫu các quỹ đạo. VAE học các biểu diễn tiềm ẩn bằng cách lấy mẫu từ các phân phối đã học và lan truyền ngược qua tính ngẫu nhiên đó. Các mô hình khuếch tán sinh ảnh bằng cách lấy mẫu nhiễu rồi khử nhiễu lặp đi lặp lại. Các phương pháp Monte Carlo ước lượng những tích phân không có nghiệm dạng đóng. Các thuật toán MCMC khám phá các phân phối hậu nghiệm nhiều chiều mà không thể liệt kê hết.

Mọi hệ thống AI sinh đều là một hệ thống lấy mẫu. Chiến lược lấy mẫu quyết định chất lượng, sự đa dạng và khả năng kiểm soát của đầu ra. Bài học này xây dựng mọi phương pháp lấy mẫu quan trọng từ đầu, bắt đầu từ các số ngẫu nhiên phân phối đều và kết thúc với các kỹ thuật thúc đẩy các LLM và mô hình sinh hiện đại.

## Khái niệm

### Vì sao lấy mẫu lại quan trọng

Lấy mẫu xuất hiện ở bốn vai trò nền tảng trong AI và học máy:

**Sinh dữ liệu.** Các mô hình ngôn ngữ, mô hình khuếch tán và GAN đều tạo đầu ra bằng cách lấy mẫu. Thuật toán lấy mẫu trực tiếp điều khiển sự sáng tạo, tính mạch lạc và sự đa dạng. Nhiệt độ, top-k và lấy mẫu nucleus là những núm vặn mà các kỹ sư chỉnh hằng ngày.

**Huấn luyện.** Hạ gradient ngẫu nhiên lấy mẫu các mini-batch. Dropout lấy mẫu các neuron để tắt. Tăng cường dữ liệu lấy mẫu các phép biến đổi ngẫu nhiên. Lấy mẫu tầm quan trọng đánh trọng số lại các mẫu để giảm phương sai gradient trong học tăng cường (PPO, TRPO).

**Ước lượng.** Nhiều đại lượng trong học máy không có nghiệm dạng đóng. Kỳ vọng của hàm mất mát trên một phân phối dữ liệu, hàm phân hoạch của một mô hình dựa trên năng lượng, bằng chứng trong suy luận Bayes. Ước lượng Monte Carlo xấp xỉ tất cả những đại lượng này bằng cách lấy trung bình trên các mẫu.

**Khám phá.** Các thuật toán MCMC khám phá các phân phối hậu nghiệm trong suy luận Bayes. Các chiến lược tiến hóa lấy mẫu các nhiễu loạn tham số. Lấy mẫu Thompson cân bằng giữa khám phá và khai thác trong bài toán bandit.

Thách thức cốt lõi: bạn chỉ có thể lấy mẫu trực tiếp từ các phân phối đơn giản (đều, chuẩn). Với mọi phân phối khác, bạn cần một phương pháp để chuyển các mẫu đơn giản thành các mẫu từ phân phối mục tiêu của mình.

### Lấy mẫu ngẫu nhiên phân phối đều

Mọi phương pháp lấy mẫu đều bắt đầu từ đây. Một bộ sinh số ngẫu nhiên phân phối đều tạo ra các giá trị trong $[0, 1)$ trong đó mọi khoảng con có độ dài bằng nhau đều có xác suất bằng nhau.

```
U ~ Uniform(0, 1)

P(a <= U <= b) = b - a    với 0 <= a <= b <= 1

Tính chất:
  E[U] = 0.5
  Var(U) = 1/12
```

Để lấy mẫu đều từ một tập rời rạc gồm $n$ phần tử, hãy sinh $U$ và trả về $\lfloor n U \rfloor$. Để lấy mẫu từ một khoảng liên tục $[a, b]$, hãy tính $a + (b - a) U$.

Nhận thức then chốt: một số ngẫu nhiên phân phối đều duy nhất chứa chính xác lượng ngẫu nhiên cần thiết để tạo ra một mẫu từ bất kỳ phân phối nào. Mẹo nằm ở việc tìm ra phép biến đổi đúng.

### Phương pháp CDF ngược (Lấy mẫu bằng biến đổi ngược)

Hàm phân phối tích lũy (CDF) ánh xạ các giá trị thành xác suất:

```
F(x) = P(X <= x)

Tính chất:
  F không giảm
  F(-inf) = 0
  F(+inf) = 1
  F ánh xạ trục số thực vào [0, 1]
```

CDF ngược ánh xạ xác suất trở lại thành giá trị. Nếu $U \sim \text{Uniform}(0, 1)$, thì $X = F^{-1}(U)$ tuân theo phân phối mục tiêu.

```
Thuật toán:
  1. Sinh u ~ Uniform(0, 1)
  2. Trả về F_inverse(u)

Vì sao nó đúng:
  P(X <= x) = P(F_inverse(U) <= x) = P(U <= F(x)) = F(x)
```

**Ví dụ với phân phối mũ:**

```
PDF: f(x) = lambda * exp(-lambda * x),   x >= 0
CDF: F(x) = 1 - exp(-lambda * x)

Giải F(x) = u theo x:
  u = 1 - exp(-lambda * x)
  exp(-lambda * x) = 1 - u
  x = -ln(1 - u) / lambda

Vì (1 - U) và U có cùng phân phối:
  x = -ln(u) / lambda
```

Cách này hoạt động hoàn hảo khi bạn viết được $F^{-1}$ ở dạng đóng. Với phân phối chuẩn, không có CDF ngược dạng đóng, nên ta dùng các phương pháp khác (Box-Muller, hoặc xấp xỉ số).

**Phiên bản rời rạc:** Với các phân phối rời rạc, hãy xây dựng CDF dưới dạng tổng tích lũy, sinh $U$, và tìm chỉ số đầu tiên mà tổng tích lũy vượt quá $U$. Đây là cách `sample_categorical` hoạt động trong Bài 06.

### Lấy mẫu từ chối

Khi bạn không thể đảo ngược CDF nhưng có thể tính PDF mục tiêu chính xác tới một hằng số, lấy mẫu từ chối sẽ phát huy tác dụng.

```
Phân phối mục tiêu: p(x)  (tính được, có thể chưa chuẩn hóa)
Phân phối đề xuất: q(x)  (lấy mẫu được)
Chặn trên: M sao cho p(x) <= M * q(x) với mọi x

Thuật toán:
  1. Lấy mẫu x ~ q(x)
  2. Lấy mẫu u ~ Uniform(0, 1)
  3. Nếu u < p(x) / (M * q(x)), chấp nhận x
  4. Ngược lại, từ chối và quay lại bước 1

Tỉ lệ chấp nhận = Z/M, trong đó Z là tích phân của p(x)
                (Z = 1, nên tỉ lệ là 1/M, khi p đã chuẩn hóa)
```

Chặn trên $M$ càng chặt thì tỉ lệ chấp nhận càng cao. Ở số chiều thấp (1-3), lấy mẫu từ chối hoạt động tốt. Ở số chiều cao, tỉ lệ chấp nhận giảm theo hàm mũ vì phần lớn thể tích của phân phối đề xuất bị từ chối. Đây chính là lời nguyền số chiều đối với lấy mẫu từ chối.

**Ví dụ: lấy mẫu từ phân phối chuẩn bị cắt.** Dùng một phân phối đề xuất đều trên khoảng bị cắt. Chặn trên $M$ là giá trị lớn nhất của PDF chuẩn trong khoảng đó.

**Ví dụ: lấy mẫu từ một nửa hình tròn.** Đề xuất đều trong hình chữ nhật bao quanh. Chấp nhận nếu điểm rơi vào trong nửa hình tròn. Đây là cách Monte Carlo tính $\pi$: tỉ lệ chấp nhận bằng tỉ số diện tích $\pi/4$.

### Lấy mẫu tầm quan trọng

Đôi khi bạn không cần các mẫu từ phân phối mục tiêu $p(x)$. Bạn cần ước lượng một kỳ vọng dưới $p(x)$, và bạn có các mẫu từ một phân phối khác $q(x)$.

```
Mục tiêu: ước lượng E_p[f(x)] = tích phân của f(x) * p(x) dx

Viết lại:
  E_p[f(x)] = tích phân của f(x) * (p(x)/q(x)) * q(x) dx
            = E_q[f(x) * w(x)]

trong đó w(x) = p(x) / q(x)  là các trọng số tầm quan trọng.

Bộ ước lượng:
  E_p[f(x)] ~ (1/N) * sum(f(x_i) * w(x_i))    với x_i ~ q(x)
```

Điều này cực kỳ quan trọng trong học tăng cường. Trong PPO (Tối ưu hóa chính sách gần đúng), bạn thu thập các quỹ đạo dưới một chính sách cũ $\pi_{\text{old}}$ nhưng muốn tối ưu một chính sách mới $\pi_{\text{new}}$. Trọng số tầm quan trọng là $\pi_{\text{new}}(a \mid s) / \pi_{\text{old}}(a \mid s)$. PPO cắt các trọng số này để ngăn chính sách mới đi chệch quá xa so với chính sách cũ.

Phương sai của bộ ước lượng lấy mẫu tầm quan trọng phụ thuộc vào mức độ giống nhau giữa $q$ và $p$. Nếu $q$ rất khác $p$, một vài mẫu sẽ nhận trọng số khổng lồ và chi phối ước lượng. Lấy mẫu tầm quan trọng tự chuẩn hóa chia cho tổng các trọng số để giảm bớt vấn đề này:

```math
\mathbb{E}_p[f(x)] \approx \frac{\sum_i w_i \, f(x_i)}{\sum_i w_i}
```

### Ước lượng Monte Carlo

Ước lượng Monte Carlo xấp xỉ các tích phân bằng cách lấy trung bình các mẫu ngẫu nhiên. Luật số lớn đảm bảo sự hội tụ.

```
Mục tiêu: ước lượng I = tích phân của g(x) dx trên miền D

Phương pháp:
  1. Lấy mẫu x_1, ..., x_N đều từ D
  2. I ~ (Thể tích của D / N) * sum(g(x_i))

Sai số: O(1 / sqrt(N))   bất kể số chiều
```

Tốc độ sai số không phụ thuộc vào số chiều. Đó là lý do các phương pháp Monte Carlo thống trị ở số chiều cao, nơi tích phân dựa trên lưới là bất khả thi.

**Ước lượng số pi:**

```
Lấy mẫu (x, y) đều từ [-1, 1] x [-1, 1]
Đếm xem có bao nhiêu điểm rơi vào trong đường tròn đơn vị: x^2 + y^2 <= 1
pi ~ 4 * (số điểm bên trong) / (tổng số điểm)
```

**Ước lượng kỳ vọng:**

```
E[f(X)] ~ (1/N) * sum(f(x_i))    với x_i ~ p(x)

Trung bình mẫu hội tụ về kỳ vọng thật.
Phương sai của bộ ước lượng = Var(f(X)) / N
```

### Markov Chain Monte Carlo (MCMC): Metropolis-Hastings

MCMC xây dựng một chuỗi Markov mà phân phối dừng của nó chính là phân phối mục tiêu $p(x)$. Sau đủ số bước, các mẫu từ chuỗi này (xấp xỉ) là các mẫu từ $p(x)$.

```
Mục tiêu: p(x)  (biết chính xác tới một hằng số chuẩn hóa)
Đề xuất: q(x'|x)  (cách đề xuất trạng thái tiếp theo given trạng thái hiện tại)

Thuật toán Metropolis-Hastings:
  1. Bắt đầu tại một x_0 nào đó
  2. Với t = 1, 2, ..., T:
     a. Đề xuất x' ~ q(x'|x_t)
     b. Tính tỉ số chấp nhận:
        alpha = [p(x') * q(x_t|x')] / [p(x_t) * q(x'|x_t)]
     c. Chấp nhận với xác suất min(1, alpha):
        - Nếu u < alpha (u ~ Uniform(0,1)): x_{t+1} = x'
        - Ngược lại: x_{t+1} = x_t
  3. Bỏ đi B mẫu đầu tiên (burn-in)
  4. Trả về các mẫu còn lại
```

Với các đề xuất đối xứng $(q(x' \mid x) = q(x \mid x'))$, tỉ số rút gọn còn $p(x')/p(x)$. Đây chính là thuật toán Metropolis nguyên bản.

**Vì sao nó đúng.** Quy tắc chấp nhận đảm bảo cân bằng chi tiết: xác suất đang ở $x$ và chuyển sang $x'$ bằng xác suất đang ở $x'$ và chuyển sang $x$. Cân bằng chi tiết kéo theo $p(x)$ là phân phối dừng của chuỗi.

**Những lưu ý thực tế:**
- Burn-in: bỏ các mẫu ban đầu trước khi chuỗi đạt trạng thái cân bằng
- Thinning: giữ lại mỗi mẫu thứ $k$ để giảm tự tương quan
- Tỉ lệ đề xuất: quá nhỏ thì chuỗi di chuyển chậm (chấp nhận cao, khám phá chậm); quá lớn thì hầu hết đề xuất bị từ chối (chấp nhận thấp, kẹt tại chỗ)
- Tỉ lệ chấp nhận tối ưu cho đề xuất Gaussian ở số chiều cao xấp xỉ 0.234

### Lấy mẫu Gibbs

Lấy mẫu Gibbs là một trường hợp đặc biệt của MCMC cho các phân phối nhiều biến. Thay vì đề xuất một bước di chuyển trên tất cả các chiều cùng lúc, nó cập nhật từng biến một từ phân phối có điều kiện của biến đó.

```
Mục tiêu: p(x_1, x_2, ..., x_d)

Thuật toán:
  Với mỗi vòng lặp t:
    Lấy mẫu x_1^{t+1} ~ p(x_1 | x_2^t, x_3^t, ..., x_d^t)
    Lấy mẫu x_2^{t+1} ~ p(x_2 | x_1^{t+1}, x_3^t, ..., x_d^t)
    ...
    Lấy mẫu x_d^{t+1} ~ p(x_d | x_1^{t+1}, x_2^{t+1}, ..., x_{d-1}^{t+1})
```

Lấy mẫu Gibbs đòi hỏi bạn phải lấy mẫu được từ từng phân phối có điều kiện $p(x_i \mid x_{-i})$. Điều này khá dễ dàng với nhiều mô hình:
- Mạng Bayes: các phân phối có điều kiện suy ra từ cấu trúc đồ thị
- Hỗn hợp Gaussian: các phân phối có điều kiện là Gaussian
- Mô hình Ising: phân phối có điều kiện của mỗi spin chỉ phụ thuộc vào các spin lân cận

Tỉ lệ chấp nhận luôn bằng 1 (mọi đề xuất đều được chấp nhận) vì việc lấy mẫu từ phân phối có điều kiện chính xác tự động thỏa mãn cân bằng chi tiết.

**Hạn chế.** Khi các biến tương quan cao, lấy mẫu Gibbs trộn rất chậm vì việc cập nhật từng biến một không thể tạo ra những bước di chuyển chéo lớn xuyên qua phân phối.

### Lấy mẫu theo nhiệt độ (Dùng trong LLM)

Các mô hình ngôn ngữ xuất ra các logit $z_1, \ldots, z_V$ cho từng token trong từ vựng. Softmax chuyển chúng thành xác suất. Nhiệt độ điều chỉnh tỉ lệ các logit trước khi áp dụng softmax:

```
p_i = exp(z_i / T) / sum(exp(z_j / T))

T = 1.0:  softmax tiêu chuẩn (phân phối gốc)
T -> 0:  argmax (tất định, luôn chọn logit cao nhất)
T -> inf: đều (mọi token đều có khả năng như nhau)
T < 1.0: làm sắc nét phân phối (tự tin hơn, ít đa dạng hơn)
T > 1.0: làm phẳng phân phối (kém tự tin hơn, đa dạng hơn)
```

**Vì sao nó đúng.** Chia các logit cho $T < 1$ sẽ khuếch đại sự khác biệt giữa các logit. Nếu $z_1 = 2$ và $z_2 = 1$, chia cho $T = 0.5$ cho $z_1/T = 4$ và $z_2/T = 2$, làm khoảng cách lớn hơn. Sau khi qua softmax, token có logit cao nhất nhận được phần xác suất lớn hơn nhiều.

**Trong thực tế:**
- $T = 0.0$: giải mã tham lam, tốt nhất cho hỏi đáp thực tế
- $T = 0.3\text{-}0.7$: hơi sáng tạo, tốt cho sinh mã nguồn
- $T = 0.7\text{-}1.0$: cân bằng, tốt cho trò chuyện thông thường
- $T = 1.0\text{-}1.5$: viết sáng tạo, động não
- $T > 1.5$: ngày càng ngẫu nhiên, hiếm khi hữu ích

Nhiệt độ không làm thay đổi những token nào có thể xuất hiện. Nó thay đổi khối lượng xác suất phân bổ cho từng token.

### Lấy mẫu Top-k

Lấy mẫu Top-k giới hạn tập ứng viên còn $k$ token có xác suất cao nhất, rồi chuẩn hóa lại và lấy mẫu từ tập bị giới hạn đó.

```
Thuật toán:
  1. Tính xác suất softmax cho tất cả V token
  2. Sắp xếp các token theo xác suất (giảm dần)
  3. Chỉ giữ lại k token đầu bảng
  4. Chuẩn hóa lại: p_i' = p_i / sum(p_j với j thuộc top-k)
  5. Lấy mẫu từ phân phối đã chuẩn hóa lại

k = 1:  giải mã tham lam
k = V:  không lọc (lấy mẫu tiêu chuẩn)
k = 40:  thiết lập điển hình, loại bỏ phần đuôi dài gồm các token ít khả năng
```

Top-k ngăn mô hình chọn những token cực kỳ ít khả năng (lỗi chính tả, vô nghĩa) nằm ở phần đuôi dài của phân phối từ vựng. Vấn đề: $k$ là cố định bất kể ngữ cảnh. Khi mô hình tự tin (một token có xác suất 95%), $k = 40$ vẫn cho phép 39 lựa chọn thay thế. Khi mô hình không chắc chắn (xác suất trải đều trên 1000 token), $k = 40$ lại cắt bỏ những lựa chọn hợp lý.

### Lấy mẫu Top-p (Nucleus)

Lấy mẫu Top-p điều chỉnh linh hoạt kích thước của tập ứng viên. Thay vì giữ một số lượng token cố định, nó giữ tập token nhỏ nhất mà xác suất tích lũy vượt quá $p$.

```
Thuật toán:
  1. Tính xác suất softmax cho tất cả V token
  2. Sắp xếp các token theo xác suất (giảm dần)
  3. Tìm k nhỏ nhất sao cho tổng xác suất của top-k >= p
  4. Chỉ giữ lại k token đó
  5. Chuẩn hóa lại và lấy mẫu

p = 0.9:  giữ các token phủ 90% khối lượng xác suất
p = 1.0:  không lọc
p = 0.1:  rất hạn chế, gần như tham lam
```

Khi mô hình tự tin, lấy mẫu nucleus chỉ giữ lại ít token (có thể 2-3). Khi mô hình không chắc chắn, nó giữ lại nhiều token (có thể 200). Hành vi thích ứng này là lý do lấy mẫu nucleus nhìn chung tạo ra văn bản tốt hơn top-k.

**Các kết hợp thường gặp:**
- Nhiệt độ 0.7 + top-p 0.9: thiết lập đa dụng tốt
- Nhiệt độ 0.0 (tham lam): tốt nhất cho các tác vụ tất định
- Nhiệt độ 1.0 + top-k 50: thiết lập trong bài báo gốc của Fan và cộng sự (2018)

Top-k và top-p có thể kết hợp với nhau. Áp dụng top-k trước, rồi top-p trên tập còn lại.

### Thủ thuật tái tham số hóa (Dùng trong VAE)

Các bộ tự mã hóa biến phân (VAE) học bằng cách mã hóa đầu vào thành một phân phối trong không gian tiềm ẩn, lấy mẫu từ phân phối đó, rồi giải mã mẫu vừa lấy. Vấn đề: bạn không thể lan truyền ngược qua một phép toán lấy mẫu.

```
Lấy mẫu tiêu chuẩn (không khả vi):
  z ~ N(mu, sigma^2)

  Tính ngẫu nhiên chặn dòng chảy gradient.
  d/d_mu [lấy mẫu từ N(mu, sigma^2)] = ???
```

Thủ thuật tái tham số hóa tách tính ngẫu nhiên khỏi các tham số:

```
Lấy mẫu đã tái tham số hóa:
  epsilon ~ N(0, 1)          (nhiễu ngẫu nhiên cố định, không có tham số)
  z = mu + sigma * epsilon   (hàm tất định của các tham số)

  Giờ z là một hàm tất định, khả vi của mu và sigma.
  d(z)/d(mu) = 1
  d(z)/d(sigma) = epsilon

  Gradient chảy qua mu và sigma.
```

Điều này đúng vì $\mathcal{N}(\mu, \sigma^2)$ có cùng phân phối với $\mu + \sigma \cdot \mathcal{N}(0, 1)$. Nhận thức then chốt: chuyển tính ngẫu nhiên sang một nguồn không có tham số ($\epsilon$), rồi biểu diễn mẫu như một phép biến đổi khả vi của các tham số.

**Trong vòng lặp huấn luyện VAE:**
1. Bộ mã hóa xuất ra $\mu$ và $\log(\sigma^2)$ cho từng đầu vào
2. Lấy mẫu $\epsilon \sim \mathcal{N}(0, 1)$
3. Tính $z = \mu + \sigma \epsilon$
4. Giải mã $z$ để tái tạo lại đầu vào
5. Lan truyền ngược qua các bước 4, 3, 2, 1 (khả thi vì bước 3 khả vi)

Nếu không có thủ thuật tái tham số hóa, VAE không thể được huấn luyện bằng lan truyền ngược tiêu chuẩn. Chính nhận thức duy nhất này đã làm cho VAE trở nên khả thi trong thực tế.

### Gumbel-Softmax (Lấy mẫu phân loại khả vi)

Thủ thuật tái tham số hóa hoạt động với các phân phối liên tục (Gaussian). Với các phân phối phân loại rời rạc, ta cần một cách tiếp cận khác. Gumbel-Softmax cung cấp một xấp xỉ khả vi cho việc lấy mẫu phân loại.

**Thủ thuật Gumbel-Max (không khả vi):**

```
Để lấy mẫu từ một phân phối phân loại với log-xác suất log(p_1), ..., log(p_k):
  1. Lấy mẫu g_i ~ Gumbel(0, 1) cho từng lớp
     (g = -log(-log(u)), với u ~ Uniform(0, 1))
  2. Trả về argmax(log(p_i) + g_i)

Cách này tạo ra các mẫu phân loại chính xác.
```

**Gumbel-Softmax (xấp xỉ khả vi):**

```
Thay argmax cứng bằng một softmax mềm:
  y_i = exp((log(p_i) + g_i) / tau) / sum(exp((log(p_j) + g_j) / tau))

tau (nhiệt độ) điều khiển xấp xỉ:
  tau -> 0:  tiến về một vector one-hot (phân loại cứng)
  tau -> inf: tiến về phân phối đều (1/k, 1/k, ..., 1/k)
  tau = 1.0: xấp xỉ mềm
```

Gumbel-Softmax tạo ra một sự nới lỏng liên tục của một mẫu rời rạc. Đầu ra là một vector xác suất (one-hot mềm) thay vì one-hot cứng. Gradient chảy qua softmax. Trong lượt truyền xuôi khi huấn luyện, bạn có thể dùng bộ ước lượng "straight-through": dùng argmax cứng cho lượt truyền xuôi nhưng dùng gradient của Gumbel-Softmax mềm cho lượt truyền ngược.

**Ứng dụng:**
- Các biến tiềm ẩn rời rạc trong VAE
- Tìm kiếm kiến trúc nơ-ron (chọn các phép toán rời rạc)
- Các cơ chế chú ý cứng
- Học tăng cường với các hành động rời rạc

### Lấy mẫu phân tầng

Lấy mẫu Monte Carlo tiêu chuẩn có thể tình cờ để lại các khoảng trống trong không gian mẫu. Lấy mẫu phân tầng buộc phủ đều bằng cách chia không gian thành các tầng và lấy mẫu từ từng tầng.

```
Monte Carlo tiêu chuẩn:
  Lấy mẫu N điểm đều từ [0, 1]
  Một số vùng có thể bị dồn cụm, vùng khác bị bỏ trống

Lấy mẫu phân tầng:
  Chia [0, 1] thành N tầng bằng nhau: [0, 1/N), [1/N, 2/N), ..., [(N-1)/N, 1)
  Lấy một điểm đều trong từng tầng
  x_i = (i + u_i) / N   với u_i ~ Uniform(0, 1),  i = 0, ..., N-1
```

Lấy mẫu phân tầng luôn có phương sai thấp hơn hoặc bằng so với Monte Carlo tiêu chuẩn:

```
Var(phân tầng) <= Var(Monte Carlo tiêu chuẩn)

Mức cải thiện lớn nhất khi f(x) biến thiên trơn.
Với các hàm hằng từng khúc, lấy mẫu phân tầng cho kết quả chính xác.
```

**Ứng dụng:**
- Tích phân số (quasi-Monte Carlo)
- Chia tập dữ liệu huấn luyện (đảm bảo cân bằng lớp trong từng fold)
- Lấy mẫu tầm quan trọng có phân tầng (kết hợp cả hai kỹ thuật)
- NeRF (Neural Radiance Fields) dùng lấy mẫu phân tầng dọc theo các tia camera

### Mối liên hệ với các mô hình khuếch tán

Các mô hình khuếch tán sinh ảnh thông qua một quá trình lấy mẫu. Quá trình thuận thêm nhiễu Gaussian vào ảnh qua $T$ bước cho tới khi nó trở thành nhiễu thuần túy. Quá trình ngược học cách khử nhiễu, khôi phục lại ảnh gốc từng bước một.

```
Quá trình thuận (đã biết):
  x_t = sqrt(alpha_t) * x_{t-1} + sqrt(1 - alpha_t) * epsilon
  với epsilon ~ N(0, I)

  Sau T bước: x_T ~ N(0, I)  (nhiễu thuần túy)

Quá trình ngược (được học):
  x_{t-1} = (1/sqrt(alpha_t)) * (x_t - (1 - alpha_t)/sqrt(1 - alpha_bar_t) * epsilon_theta(x_t, t)) + sigma_t * z
  với z ~ N(0, I)

  Mỗi bước khử nhiễu là một bước lấy mẫu.
```

Mối liên hệ với các phương pháp trong bài học này:
- Mỗi bước khử nhiễu dùng thủ thuật tái tham số hóa (lấy mẫu nhiễu, áp dụng phép biến đổi tất định)
- Lịch nhiễu $\lbrace \alpha_t \rbrace$ điều khiển một dạng ủ nhiệt độ
- Huấn luyện dùng ước lượng Monte Carlo để xấp xỉ ELBO (cận dưới của bằng chứng)
- Lấy mẫu tổ tiên trong các mô hình khuếch tán là một chuỗi Markov (mỗi bước chỉ phụ thuộc vào trạng thái hiện tại)

Toàn bộ quá trình sinh ảnh là việc lấy mẫu lặp đi lặp lại: bắt đầu từ nhiễu, và ở mỗi bước, lấy mẫu một phiên bản ít nhiễu hơn một chút, có điều kiện theo mô hình khử nhiễu đã học.

```figure
monte-carlo-pi
```

## Xây dựng

### Bước 1: Lấy mẫu đều và CDF ngược

```python
import math
import random

def sample_uniform(a, b):
    return a + (b - a) * random.random()

def sample_exponential_inverse_cdf(lam):
    u = random.random()
    return -math.log(u) / lam
```

Sinh 10.000 mẫu phân phối mũ và kiểm tra rằng giá trị trung bình là $1/\lambda$.

### Bước 2: Lấy mẫu từ chối

```python
def rejection_sample(target_pdf, proposal_sample, proposal_pdf, M):
    while True:
        x = proposal_sample()
        u = random.random()
        if u < target_pdf(x) / (M * proposal_pdf(x)):
            return x
```

Dùng lấy mẫu từ chối để rút các mẫu từ một phân phối chuẩn bị cắt. Kiểm tra hình dạng bằng cách vẽ histogram của các mẫu.

### Bước 3: Lấy mẫu tầm quan trọng

```python
def importance_sampling_estimate(f, target_pdf, proposal_pdf, proposal_sample, n):
    total = 0
    for _ in range(n):
        x = proposal_sample()
        w = target_pdf(x) / proposal_pdf(x)
        total += f(x) * w
    return total / n
```

Ước lượng $\mathbb{E}[X^2]$ dưới một phân phối chuẩn bằng một phân phối đề xuất đều. So sánh với đáp án đã biết ($\mu^2 + \sigma^2$).

### Bước 4: Ước lượng số pi bằng Monte Carlo

```python
def monte_carlo_pi(n):
    inside = 0
    for _ in range(n):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        if x*x + y*y <= 1:
            inside += 1
    return 4 * inside / n
```

### Bước 5: MCMC Metropolis-Hastings

```python
def metropolis_hastings(target_log_pdf, proposal_sample, proposal_log_pdf, x0, n_samples, burn_in):
    samples = []
    x = x0
    for i in range(n_samples + burn_in):
        x_new = proposal_sample(x)
        log_alpha = (target_log_pdf(x_new) + proposal_log_pdf(x, x_new)
                     - target_log_pdf(x) - proposal_log_pdf(x_new, x))
        if math.log(random.random()) < log_alpha:
            x = x_new
        if i >= burn_in:
            samples.append(x)
    return samples
```

Lấy mẫu từ một phân phối hai đỉnh (hỗn hợp của hai phân phối Gaussian). Trực quan hóa quỹ đạo của chuỗi.

### Bước 6: Lấy mẫu Gibbs

```python
def gibbs_sampling_2d(conditional_x_given_y, conditional_y_given_x, x0, y0, n_samples, burn_in):
    x, y = x0, y0
    samples = []
    for i in range(n_samples + burn_in):
        x = conditional_x_given_y(y)
        y = conditional_y_given_x(x)
        if i >= burn_in:
            samples.append((x, y))
    return samples
```

### Bước 7: Lấy mẫu theo nhiệt độ

```python
def softmax(logits):
    max_l = max(logits)
    exps = [math.exp(z - max_l) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]

def temperature_sample(logits, temperature):
    scaled = [z / temperature for z in logits]
    probs = softmax(scaled)
    return sample_from_probs(probs)
```

Cho thấy nhiệt độ làm thay đổi phân phối đầu ra như thế nào đối với một tập logit token.

### Bước 8: Lấy mẫu Top-k và top-p

```python
def top_k_sample(logits, k):
    indexed = sorted(enumerate(logits), key=lambda x: -x[1])
    top = indexed[:k]
    top_logits = [l for _, l in top]
    probs = softmax(top_logits)
    idx = sample_from_probs(probs)
    return top[idx][0]

def top_p_sample(logits, p):
    probs = softmax(logits)
    indexed = sorted(enumerate(probs), key=lambda x: -x[1])
    cumsum = 0
    selected = []
    for token_idx, prob in indexed:
        cumsum += prob
        selected.append((token_idx, prob))
        if cumsum >= p:
            break
    sel_probs = [pr for _, pr in selected]
    total = sum(sel_probs)
    sel_probs = [pr / total for pr in sel_probs]
    idx = sample_from_probs(sel_probs)
    return selected[idx][0]
```

### Bước 9: Thủ thuật tái tham số hóa

```python
def reparam_sample(mu, sigma):
    epsilon = random.gauss(0, 1)
    return mu + sigma * epsilon

def reparam_gradient(mu, sigma, epsilon):
    dz_dmu = 1.0
    dz_dsigma = epsilon
    return dz_dmu, dz_dsigma
```

Chứng minh rằng gradient chảy qua mẫu đã tái tham số hóa nhưng không chảy qua việc lấy mẫu trực tiếp.

### Bước 10: Gumbel-Softmax

```python
def gumbel_sample():
    u = random.random()
    return -math.log(-math.log(u))

def gumbel_softmax(logits, temperature):
    gumbels = [math.log(p) + gumbel_sample() for p in logits]
    return softmax([g / temperature for g in gumbels])
```

Cho thấy việc giảm nhiệt độ làm đầu ra tiến dần về một vector one-hot.

Các bản cài đặt đầy đủ kèm mọi hình minh họa nằm trong `code/sampling.py`.

Bản chuyển sang TypeScript nằm trong `code/sampling.ts`. Nó dùng bộ sinh số ngẫu nhiên có seed riêng, nên các số ngẫu nhiên của nó khác với đầu ra của bản Python.

## Sử dụng

Với NumPy và SciPy, các phiên bản dùng trong sản xuất:

```python
import numpy as np

rng = np.random.default_rng(42)

exponential_samples = rng.exponential(scale=2.0, size=10000)
print(f"Exponential mean: {exponential_samples.mean():.4f} (expected 2.0)")

from scipy import stats
normal = stats.norm(loc=0, scale=1)
print(f"CDF at 1.96: {normal.cdf(1.96):.4f}")
print(f"Inverse CDF at 0.975: {normal.ppf(0.975):.4f}")

logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
temperature = 0.7
scaled = logits / temperature
probs = np.exp(scaled - scaled.max()) / np.exp(scaled - scaled.max()).sum()
token = rng.choice(len(logits), p=probs)
print(f"Sampled token index: {token}")
```

Với MCMC ở quy mô lớn, hãy dùng các thư viện chuyên dụng:
- PyMC: mô hình hóa Bayes đầy đủ với NUTS (HMC thích ứng)
- emcee: bộ lấy mẫu MCMC dạng tổ hợp
- NumPyro/JAX: MCMC tăng tốc bằng GPU

Bạn đã tự xây dựng những thứ này từ đầu. Giờ bạn đã hiểu các lời gọi thư viện thực sự làm gì.

## Bài tập

1. Cài đặt lấy mẫu CDF ngược cho phân phối Cauchy. CDF là $F(x) = 0.5 + \arctan(x)/\pi$. Sinh 10.000 mẫu và vẽ histogram đối chiếu với PDF thật. Chú ý đến phần đuôi nặng (các giá trị cực đoan nằm xa trung tâm).

2. Dùng lấy mẫu từ chối để sinh các mẫu từ phân phối Beta(2, 5) với phân phối đề xuất Uniform(0, 1). Vẽ các mẫu được chấp nhận đối chiếu với PDF Beta thật. Tỉ lệ chấp nhận lý thuyết là bao nhiêu?

3. Ước lượng tích phân của $\sin(x)$ từ 0 đến $\pi$ bằng Monte Carlo với 1.000, 10.000 và 100.000 mẫu. So sánh sai số ở từng mức. Kiểm tra rằng sai số tỉ lệ theo $O(1/\sqrt{N})$.

4. Cài đặt Metropolis-Hastings để lấy mẫu từ một phân phối 2 chiều $p(x, y)$ tỉ lệ với $\exp(-(x^2 y^2 + x^2 + y^2 - 8x - 8y) / 2)$. Vẽ các mẫu và quỹ đạo của chuỗi. Thử nghiệm với các độ lệch chuẩn đề xuất khác nhau.

5. Xây dựng một bản demo sinh văn bản hoàn chỉnh: cho một từ vựng gồm 10 từ kèm logit, hãy sinh các chuỗi 20 token bằng (a) tham lam, (b) temperature=0.7, (c) top-k=3, (d) top-p=0.9. So sánh sự đa dạng của đầu ra qua 5 lần chạy.

### Gợi ý

**Bài tập 1.** Giải $u = F(x)$ theo $x$, ta được $x = \tan(\pi(u - 0.5))$. Kiểm tra rằng trung vị của mẫu gần 0 và khoảng 6% mẫu có $\lvert x \rvert > 10$, tức là $1 - (2/\pi)\arctan(10)$.

**Bài tập 2.** Mật độ của Beta(2, 5) là $30x(1-x)^4$. Tìm giá trị lớn nhất của nó tại mode $x = 1/5$ và dùng giá trị đó làm $M$ trong `rejection_sample`. Tỉ lệ chấp nhận lý thuyết là $1/M$, nên hãy so sánh nó với tỉ lệ đề xuất được chấp nhận thực tế của bạn.

**Bài tập 3.** Giá trị chính xác là 2. Gọi `monte_carlo_integral(math.sin, 0, math.pi, n)` với từng giá trị $n$ và lặp lại mỗi lần chạy với vài seed khác nhau. Khi $n$ tăng gấp 10 lần, sai số trung bình sẽ giảm khoảng $\sqrt{10} \approx 3.2$ lần.

**Bài tập 4.** Viết log của hàm mục tiêu, tức là $-(x^2 y^2 + x^2 + y^2 - 8x - 8y)/2$, và truyền nó vào `metropolis_hastings_2d`. Ghi lại tỉ lệ chấp nhận với từng độ lệch chuẩn đề xuất: giá trị rất nhỏ thì chấp nhận gần như mọi bước nhưng di chuyển chậm, còn giá trị rất lớn thì từ chối gần như mọi bước.

**Bài tập 5.** Giải mã tham lam lấy chỉ số của logit lớn nhất ở mỗi bước. Dùng `temperature_sample`, `top_k_sample` và `top_p_sample` cho ba phương pháp còn lại. Giải mã tham lam phải cho cùng một chuỗi trong cả 5 lần chạy, nên hãy đếm số chuỗi khác nhau của từng phương pháp để đo độ đa dạng.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Lấy mẫu (Sampling) | "Rút ra các giá trị ngẫu nhiên" | Sinh các giá trị theo một phân phối xác suất. Cơ chế đứng sau mọi AI sinh |
| Phân phối đều | "Mọi giá trị đều như nhau" | Mọi giá trị trong $[a, b]$ có mật độ xác suất bằng nhau là $1/(b-a)$. Điểm khởi đầu của mọi phương pháp lấy mẫu |
| CDF ngược | "Biến đổi xác suất" | $F^{-1}(U)$ chuyển một mẫu đều thành một mẫu từ bất kỳ phân phối nào có CDF đã biết. Chính xác và hiệu quả |
| Lấy mẫu từ chối | "Đề xuất rồi chấp nhận/từ chối" | Sinh từ một phân phối đề xuất đơn giản, chấp nhận với xác suất tỉ lệ với tỉ số mục tiêu/đề xuất. Chính xác nhưng lãng phí mẫu |
| Lấy mẫu tầm quan trọng | "Đánh trọng số lại các mẫu" | Ước lượng kỳ vọng dưới $p(x)$ bằng các mẫu từ $q(x)$, đánh trọng số mỗi mẫu theo $p(x)/q(x)$. Cốt lõi của PPO trong học tăng cường |
| Monte Carlo | "Lấy trung bình các mẫu ngẫu nhiên" | Xấp xỉ các tích phân bằng trung bình mẫu. Sai số $O(1/\sqrt{N})$ bất kể số chiều |
| MCMC | "Bước đi ngẫu nhiên hội tụ" | Xây dựng một chuỗi Markov mà phân phối dừng của nó là phân phối mục tiêu. Metropolis-Hastings là thuật toán nền tảng |
| Metropolis-Hastings | "Chấp nhận lên dốc, đôi khi xuống dốc" | Đề xuất các bước di chuyển, chấp nhận dựa trên tỉ số mật độ. Cân bằng chi tiết đảm bảo hội tụ về phân phối mục tiêu |
| Lấy mẫu Gibbs | "Mỗi lần một biến" | Cập nhật từng biến từ phân phối có điều kiện của nó với các biến khác cố định. Tỉ lệ chấp nhận 100% |
| Nhiệt độ | "Núm vặn độ tự tin" | Chia các logit cho $T$ trước khi áp dụng softmax. $T<1$ làm sắc nét (tự tin hơn), $T>1$ làm phẳng (đa dạng hơn) |
| Lấy mẫu Top-k | "Giữ lại k thứ tốt nhất" | Đặt về 0 mọi token trừ $k$ token có xác suất cao nhất, chuẩn hóa lại, rồi lấy mẫu. Kích thước tập ứng viên cố định |
| Lấy mẫu Nucleus (top-p) | "Giữ lại những cái có khả năng" | Giữ tập token nhỏ nhất mà xác suất tích lũy vượt quá $p$. Kích thước tập ứng viên thích ứng |
| Thủ thuật tái tham số hóa | "Chuyển tính ngẫu nhiên ra ngoài" | Viết $z = \mu + \sigma \epsilon$ với $\epsilon \sim \mathcal{N}(0,1)$. Làm cho việc lấy mẫu khả vi. Thiết yếu để huấn luyện VAE |
| Gumbel-Softmax | "Lấy mẫu phân loại mềm" | Xấp xỉ khả vi của việc lấy mẫu phân loại, dùng nhiễu Gumbel + softmax có nhiệt độ |
| Lấy mẫu phân tầng | "Bắt buộc phủ đều" | Chia không gian mẫu thành các tầng, lấy mẫu từ từng tầng. Luôn có phương sai thấp hơn Monte Carlo ngây thơ |
| Burn-in | "Giai đoạn khởi động" | Các mẫu MCMC ban đầu bị loại bỏ trước khi chuỗi đạt tới phân phối dừng của nó |
| Cân bằng chi tiết | "Điều kiện thuận nghịch" | $p(x) T(x \to y) = p(y) T(y \to x)$. Điều kiện đủ để $p$ là phân phối dừng của một chuỗi Markov |
| Lấy mẫu khuếch tán | "Khử nhiễu lặp đi lặp lại" | Sinh dữ liệu bằng cách bắt đầu từ nhiễu và áp dụng các bước khử nhiễu đã học. Mỗi bước là một phép lấy mẫu có điều kiện |

## Đọc thêm

- [Holbrook (2023): The Metropolis-Hastings Algorithm](https://arxiv.org/abs/2304.07010) - hướng dẫn chi tiết về nền tảng MCMC
- [Jang, Gu, Poole (2017): Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144) - bài báo gốc về Gumbel-Softmax
- [Holtzman et al. (2020): The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) - bài báo về lấy mẫu nucleus (top-p)
- [Kingma & Welling (2014): Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) - bài báo về VAE giới thiệu thủ thuật tái tham số hóa
- [Ho, Jain, Abbeel (2020): Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) - DDPM kết nối việc lấy mẫu với việc sinh ảnh
