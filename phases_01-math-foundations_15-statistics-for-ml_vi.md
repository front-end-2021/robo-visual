# Thống kê cho Học máy

> Thống kê là cách để bạn biết mô hình của mình thực sự hoạt động tốt hay chỉ đang gặp may.

**Loại:** Xây dựng (Build)
**Ngôn ngữ:** Python, TypeScript
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 06 (Xác suất và Phân phối), 07 (Định lý Bayes)
**Thời lượng:** ~120 phút

## Mục tiêu học tập

- Tự tính từ đầu (from scratch) các thống kê mô tả, hệ số tương quan Pearson/Spearman và ma trận hiệp phương sai
- Thực hiện các kiểm định giả thuyết (kiểm định t, kiểm định chi bình phương) và diễn giải đúng p-value cũng như khoảng tin cậy
- Sử dụng phương pháp lấy mẫu lại bootstrap để xây dựng khoảng tin cậy cho bất kỳ chỉ số nào mà không cần giả định về phân phối
- Phân biệt ý nghĩa thống kê với ý nghĩa thực tiễn bằng các thước đo độ lớn hiệu ứng (effect size)

## Vấn đề

Bạn đã huấn luyện hai mô hình. Mô hình A đạt 0.87 trên tập kiểm tra. Mô hình B đạt 0.89. Bạn triển khai Mô hình B. Ba tuần sau, các chỉ số trên môi trường thực tế (production) lại tệ hơn trước. Chuyện gì đã xảy ra?

Thực ra Mô hình B không hề tốt hơn Mô hình A. Mức chênh lệch 0.02 chỉ là nhiễu. Tập kiểm tra của bạn quá nhỏ, hoặc phương sai quá cao, hoặc cả hai. Thứ bạn đưa lên production chỉ là sự ngẫu nhiên đội lốt cải tiến.

Chuyện này xảy ra liên tục. Bảng xếp hạng Kaggle bị xáo trộn. Những bài báo không thể tái lập. Những thử nghiệm A/B công bố bên thắng cuộc chỉ dựa trên vài trăm mẫu. Nguyên nhân gốc rễ luôn giống nhau: ai đó đã bỏ qua bước thống kê.

Thống kê cho bạn công cụ để phân biệt tín hiệu với nhiễu. Nó cho bạn biết khi nào một sự khác biệt là thật, bạn nên tự tin đến mức nào, và cần bao nhiêu dữ liệu thì mới có thể tin tưởng một kết quả. Mọi pipeline ML, mọi phép so sánh mô hình, mọi thí nghiệm đều cần đến thống kê. Thiếu nó, bạn chỉ đang đoán mò.

## Khái niệm

### Thống kê mô tả: Tóm tắt dữ liệu của bạn

Trước khi mô hình hóa bất cứ thứ gì, bạn cần biết dữ liệu của mình trông như thế nào. Thống kê mô tả nén một tập dữ liệu thành vài con số nắm bắt được hình dạng của nó.

**Các đại lượng đo xu hướng trung tâm** trả lời câu hỏi "điểm giữa nằm ở đâu?"

```
Trung bình (mean):  tổng tất cả các giá trị / số lượng
                    mu = (1/n) * sum(x_i)

Trung vị (median):  giá trị nằm giữa khi dữ liệu đã được sắp xếp
                    Ít bị ảnh hưởng bởi giá trị ngoại lai (outlier). Nếu có
                    [1, 2, 3, 4, 1000] thì trung bình là 202
                    nhưng trung vị là 3.

Yếu vị (mode):      giá trị xuất hiện nhiều nhất
                    Hữu ích với dữ liệu phân loại. Với dữ liệu liên tục, hiếm
                    khi mang nhiều thông tin.
```

Trung bình là điểm cân bằng. Trung vị là mốc chính giữa. Khi hai giá trị này tách xa nhau, phân phối của bạn bị lệch. Phân phối thu nhập có $\text{mean} \gg \text{median}$ (lệch phải do các tỷ phú). Phân phối giá trị mất mát (loss) trong quá trình huấn luyện thường có $\text{mean} \ll \text{median}$ (lệch trái do các mẫu dễ).

**Các đại lượng đo độ phân tán** trả lời câu hỏi "dữ liệu phân tán đến mức nào?"

```
Phương sai (variance):      trung bình bình phương độ lệch so với trung bình
                            sigma^2 = (1/n) * sum((x_i - mu)^2)

Độ lệch chuẩn (standard deviation):  căn bậc hai của phương sai
                                     sigma = sqrt(sigma^2)
                                     Cùng đơn vị với dữ liệu nên dễ
                                     diễn giải hơn.

Khoảng biến thiên (range):  max - min
                            Nhạy cảm với ngoại lai. Hầu như không bao giờ
                            hữu ích khi dùng riêng lẻ.

IQR:                        Q3 - Q1 (khoảng tứ phân vị, interquartile range)
                            Độ rộng của khoảng chứa 50% dữ liệu ở giữa.
                            Ít bị ảnh hưởng bởi ngoại lai. Được dùng cho biểu
                            đồ hộp (box plot) và phát hiện ngoại lai.
```

**Bách phân vị (percentile)** chia dữ liệu đã sắp xếp thành 100 phần bằng nhau. Phân vị thứ 25 (Q1) nghĩa là 25% giá trị nằm dưới điểm này. Phân vị thứ 50 là trung vị. Phân vị thứ 75 là Q3.

```
Khi giám sát độ trễ:
  P50 = độ trễ trung vị       (trải nghiệm điển hình của người dùng)
  P95 = phân vị thứ 95        (tệ nhưng chưa phải trường hợp xấu nhất)
  P99 = phân vị thứ 99        (độ trễ đuôi, thường gấp 10 lần trung vị)
```

Trong ML, bạn quan tâm đến phân vị khi xét độ trễ suy luận, phân phối độ tin cậy của dự đoán, và khi tìm hiểu phân phối lỗi. Một mô hình có lỗi trung bình thấp nhưng lỗi P99 tệ hại có thể trở nên vô dụng đối với các ứng dụng đòi hỏi an toàn cao.

**Thống kê mẫu và thống kê tổng thể.** Khi tính phương sai từ một mẫu, hãy chia cho $(n-1)$ thay vì $n$. Đây là hiệu chỉnh Bessel (Bessel's correction). Nó bù đắp cho việc trung bình mẫu của bạn không phải là trung bình thực của tổng thể. Với $n$ ở mẫu số, bạn sẽ đánh giá thấp phương sai thực một cách có hệ thống. Với $(n-1)$, ước lượng sẽ không chệch.

```math
\begin{aligned}
\text{Population variance:} \quad \sigma^2 &= \frac{1}{N} \sum (x_i - \mu)^2 \\
\text{Sample variance:} \quad s^2 &= \frac{1}{n-1} \sum (x_i - \bar{x})^2
\end{aligned}
```

Trong thực tế: nếu $n$ lớn (hàng nghìn mẫu), sự khác biệt là không đáng kể. Nếu $n$ nhỏ (vài chục mẫu), nó trở nên quan trọng.

### Tương quan: Cách các biến thay đổi cùng nhau

Tương quan đo độ mạnh và chiều hướng của mối quan hệ tuyến tính giữa hai biến.

**Hệ số tương quan Pearson** đo mức độ liên hệ tuyến tính:

```
r = sum((x_i - x_bar)(y_i - y_bar)) / (n * s_x * s_y)

r = +1:  quan hệ tuyến tính dương hoàn hảo
r = -1:  quan hệ tuyến tính âm hoàn hảo
r =  0:  không có quan hệ tuyến tính (nhưng có thể có quan hệ phi tuyến!)

Miền giá trị: [-1, 1]
```

Pearson giả định mối quan hệ là tuyến tính và cả hai biến có phân phối xấp xỉ chuẩn. Nó nhạy cảm với ngoại lai. Chỉ một điểm cực đoan cũng có thể kéo $r$ từ 0.1 lên 0.9.

**Tương quan hạng Spearman** đo mức độ liên hệ đơn điệu:

```
1. Thay mỗi giá trị bằng hạng của nó (1, 2, 3, ...)
2. Tính tương quan Pearson trên các hạng

Spearman nắm bắt được mọi quan hệ đơn điệu, không chỉ quan hệ tuyến tính.
Nếu y = x^3, Pearson cho r < 1 nhưng Spearman cho rho = 1.
```

**Khi nào dùng loại nào:**

```
Pearson:    Cả hai biến đều liên tục và có phân phối xấp xỉ chuẩn.
            Bạn quan tâm cụ thể đến quan hệ tuyến tính.
            Không có ngoại lai cực đoan.

Spearman:   Dữ liệu thứ bậc (xếp hạng, điểm đánh giá).
            Dữ liệu không có phân phối chuẩn.
            Bạn nghi ngờ có quan hệ đơn điệu nhưng không tuyến tính.
            Có ngoại lai.
```

**Quy tắc vàng:** tương quan không có nghĩa là nhân quả. Doanh số bán kem và số ca tử vong do đuối nước có tương quan với nhau vì cả hai đều tăng vào mùa hè. Độ chính xác của mô hình và số lượng tham số có tương quan với nhau, nhưng thêm tham số không tự động cải thiện độ chính xác (xem: quá khớp – overfitting).

### Ma trận hiệp phương sai

Hiệp phương sai (covariance) giữa hai biến đo mức độ chúng cùng biến thiên với nhau:

```
Cov(X, Y) = (1/n) * sum((x_i - x_bar)(y_i - y_bar))

Cov(X, Y) > 0:  X và Y có xu hướng cùng tăng
Cov(X, Y) < 0:  khi X tăng, Y có xu hướng giảm
Cov(X, Y) = 0:  không có sự đồng biến thiên tuyến tính
```

Với $d$ đặc trưng (feature), ma trận hiệp phương sai $C$ là một ma trận $d \times d$, trong đó $C[i][j] = \mathop{\mathrm{Cov}}(\text{feature}_i, \text{feature}_j)$. Các phần tử trên đường chéo $C[i][i]$ là phương sai của từng đặc trưng.

```
C = | Var(x1)      Cov(x1,x2)  Cov(x1,x3) |
    | Cov(x2,x1)  Var(x2)      Cov(x2,x3) |
    | Cov(x3,x1)  Cov(x3,x2)  Var(x3)     |

Tính chất:
  - Đối xứng: C[i][j] = C[j][i]
  - Nửa xác định dương: mọi trị riêng >= 0
  - Đường chéo = các phương sai
  - Ngoài đường chéo = các hiệp phương sai
```

**Liên hệ với PCA.** PCA phân rã trị riêng (eigendecomposition) ma trận hiệp phương sai. Các vectơ riêng chính là các thành phần chính (các hướng có phương sai lớn nhất). Các trị riêng cho bạn biết mỗi thành phần nắm giữ bao nhiêu phương sai. Đây chính là nội dung mà Bài 10 đã trình bày, nhưng giờ bạn thấy được vì sao ma trận hiệp phương sai là thứ đúng đắn để phân rã: nó mã hóa mọi quan hệ tuyến tính theo từng cặp trong dữ liệu của bạn.

**Liên hệ với tương quan.** Ma trận tương quan là ma trận hiệp phương sai của các biến đã được chuẩn hóa (mỗi biến được chia cho độ lệch chuẩn của nó). Tương quan chuẩn hóa hiệp phương sai để mọi giá trị đều nằm trong $[-1, 1]$.

### Kiểm định giả thuyết

Kiểm định giả thuyết là một khuôn khổ để ra quyết định trong điều kiện bất định. Bạn bắt đầu với một nhận định, thu thập dữ liệu, rồi xác định xem dữ liệu có nhất quán với nhận định đó hay không.

**Thiết lập:**

```
Giả thuyết không (H0):  giả định mặc định, thường là "không có hiệu ứng"
Giả thuyết đối (H1):    điều bạn đang cố gắng chứng minh

Ví dụ:
  H0: Mô hình A và Mô hình B có độ chính xác như nhau
  H1: Mô hình B có độ chính xác cao hơn Mô hình A
```

**p-value** là xác suất bắt gặp dữ liệu cực đoan ít nhất như những gì bạn đã quan sát được, với giả định H0 đúng. Nó KHÔNG phải là xác suất để H0 đúng. Đây là hiểu lầm phổ biến nhất trong thống kê.

```
p-value = P(dữ liệu cực đoan như vậy | H0 đúng)

Nếu p-value < alpha (thường là 0.05):
    Bác bỏ H0. Kết quả "có ý nghĩa thống kê".
Nếu p-value >= alpha:
    Không bác bỏ được H0. Bạn chưa có đủ bằng chứng.
    Điều này KHÔNG có nghĩa là H0 đúng.
```

**Khoảng tin cậy (confidence interval)** đưa ra một khoảng các giá trị hợp lý cho một tham số:

```
Khoảng tin cậy 95% cho giá trị trung bình:
    x_bar +/- z * (s / sqrt(n))

trong đó z = 1.96 với độ tin cậy 95%

Diễn giải: nếu bạn lặp lại thí nghiệm này nhiều lần, 95% số khoảng được
tính ra sẽ chứa giá trị trung bình thực. Điều này KHÔNG có nghĩa là có
xác suất 95% để giá trị trung bình thực nằm trong khoảng cụ thể này.
```

Độ rộng của khoảng tin cậy cho bạn biết về độ chính xác của ước lượng. Khoảng rộng nghĩa là độ bất định cao. Khoảng hẹp nghĩa là ước lượng của bạn chính xác (nhưng chưa chắc đã đúng với giá trị thật, nếu dữ liệu của bạn bị thiên lệch).

### Kiểm định t

Kiểm định t (t-test) so sánh các giá trị trung bình. Có một vài biến thể.

**Kiểm định t một mẫu:** trung bình tổng thể có khác với một giá trị giả định hay không?

```math
\begin{aligned}
t &= \frac{\bar{x} - \mu_0}{s / \sqrt{n}} \\[4pt]
\text{degrees of freedom} &= n - 1
\end{aligned}
```

**Kiểm định t hai mẫu (độc lập):** trung bình của hai nhóm có khác nhau không?

```
t = (x_bar_1 - x_bar_2) / sqrt(s1^2/n1 + s2^2/n2)

Đây là kiểm định t của Welch, không giả định các phương sai bằng nhau.
Hãy luôn dùng kiểm định Welch, trừ khi bạn có lý do cụ thể để giả định
phương sai bằng nhau.
```

**Kiểm định t ghép cặp:** khi các phép đo đi theo cặp (cùng một mô hình được đánh giá trên cùng các phần chia dữ liệu):

```
Tính d_i = x_i - y_i cho mỗi cặp
Sau đó chạy kiểm định t một mẫu trên các giá trị d_i so với mu_0 = 0
```

Trong ML, kiểm định t ghép cặp rất phổ biến: bạn chạy cả hai mô hình trên cùng 10 fold kiểm định chéo (cross-validation) và so sánh điểm số của chúng theo từng cặp.

### Kiểm định chi bình phương

Kiểm định chi bình phương (chi-squared) kiểm tra xem tần số quan sát (observed) có khớp với tần số kỳ vọng (expected) hay không. Hữu ích cho dữ liệu phân loại.

```
chi^2 = sum((observed - expected)^2 / expected)

Ví dụ: phân phối đầu ra của một mô hình ngôn ngữ có khớp với phân phối
huấn luyện trên các danh mục hay không?

Danh mục    Quan sát   Kỳ vọng
Tích cực       120        100
Tiêu cực        80        100
chi^2 = (120-100)^2/100 + (80-100)^2/100 = 4 + 4 = 8

Với 1 bậc tự do, chi^2 = 8 cho p < 0.005.
Sự khác biệt có ý nghĩa thống kê.
```

### Thử nghiệm A/B cho mô hình ML

Thử nghiệm A/B trong ML không giống với thử nghiệm A/B trên web. Việc so sánh mô hình có những thách thức đặc thù:

```
1. Cùng tập kiểm tra:  Cả hai mô hình phải được đánh giá trên dữ liệu
                       giống hệt nhau. Dùng các tập kiểm tra khác nhau sẽ
                       khiến việc so sánh trở nên vô nghĩa.

2. Nhiều chỉ số:       Chỉ riêng độ chính xác (accuracy) là chưa đủ. Bạn cần
                       cả precision, recall, F1, độ trễ và các chỉ số
                       công bằng (fairness).

3. Phương sai:         Dùng kiểm định chéo hoặc bootstrap để ước lượng
                       phương sai của từng chỉ số, không chỉ ước lượng điểm.

4. Rò rỉ dữ liệu:      Nếu tập kiểm tra đã được dùng trong quá trình lựa chọn
                       mô hình, phép so sánh của bạn bị thiên lệch. Hãy giữ
                       riêng một tập kiểm tra cuối cùng.
```

**Quy trình:**

```
1. Xác định chỉ số và mức ý nghĩa (alpha = 0.05)
2. Chạy cả hai mô hình trên cùng các phân chia kiểm định chéo k-fold
3. Thu thập các cặp điểm số: [(a1, b1), (a2, b2), ..., (ak, bk)]
4. Tính các hiệu số: d_i = b_i - a_i
5. Chạy kiểm định t ghép cặp trên các hiệu số
6. Kiểm tra: hiệu số trung bình có khác 0 một cách có ý nghĩa không?
7. Tính khoảng tin cậy cho hiệu số trung bình
8. Tính độ lớn hiệu ứng (Cohen's d) để đánh giá ý nghĩa thực tiễn
```

### Ý nghĩa thống kê và ý nghĩa thực tiễn

Một kết quả có thể có ý nghĩa thống kê nhưng lại vô nghĩa về mặt thực tiễn. Với đủ nhiều dữ liệu, ngay cả một khác biệt nhỏ nhặt cũng trở nên có ý nghĩa thống kê.

```
Ví dụ:
  Độ chính xác của Mô hình A: 0.9234
  Độ chính xác của Mô hình B: 0.9237
  n = 1,000,000 mẫu kiểm tra
  p-value = 0.001

Có ý nghĩa thống kê không? Có.
Có ý nghĩa thực tiễn không? Mức cải thiện 0.03% không đáng với chi phí
kỹ thuật để triển khai một mô hình mới.
```

**Độ lớn hiệu ứng (effect size)** định lượng mức độ lớn của sự khác biệt, không phụ thuộc vào cỡ mẫu:

```math
\begin{aligned}
\text{Cohen's } d &= \frac{\text{mean}_1 - \text{mean}_2}{\text{pooled\_std}} \\[4pt]
d &= 0.2: \quad \text{small effect} \\
d &= 0.5: \quad \text{medium effect} \\
d &= 0.8: \quad \text{large effect}
\end{aligned}
```

Hãy luôn báo cáo cả p-value lẫn độ lớn hiệu ứng. P-value cho bạn biết sự khác biệt có thật hay không. Độ lớn hiệu ứng cho bạn biết sự khác biệt đó có đáng kể hay không.

### Vấn đề so sánh bội

Khi bạn kiểm định nhiều giả thuyết, một số sẽ "có ý nghĩa" chỉ do ngẫu nhiên. Nếu bạn kiểm định 20 thứ ở mức $\alpha = 0.05$, bạn có thể dự kiến 1 kết quả dương tính giả ngay cả khi không có gì là thật.

```
P(ít nhất một dương tính giả) = 1 - (1 - alpha)^m

m = 20 phép kiểm định, alpha = 0.05:
P(dương tính giả) = 1 - 0.95^20 = 0.64

Bạn có 64% khả năng gặp ít nhất một kết quả dương tính giả.
```

**Hiệu chỉnh Bonferroni:** chia $\alpha$ cho số phép kiểm định.

```
alpha hiệu chỉnh = alpha / m = 0.05 / 20 = 0.0025

Chỉ bác bỏ H0 nếu p-value < 0.0025.
Bảo thủ nhưng đơn giản. Hiệu quả khi các phép kiểm định độc lập với nhau.
```

Trong ML, điều này quan trọng khi bạn so sánh một mô hình trên nhiều chỉ số, thử nghiệm nhiều cấu hình siêu tham số, hoặc đánh giá trên nhiều tập dữ liệu.

### Phương pháp bootstrap

Bootstrap ước lượng phân phối lấy mẫu của một thống kê bằng cách lấy mẫu lại dữ liệu của bạn có hoàn lại. Không cần bất kỳ giả định nào về phân phối gốc.

**Thuật toán:**

```
1. Bạn có n điểm dữ liệu
2. Rút n mẫu CÓ hoàn lại (một số điểm xuất hiện nhiều lần,
   một số không xuất hiện lần nào)
3. Tính thống kê của bạn trên mẫu bootstrap này
4. Lặp lại B lần (thường B = 1000 đến 10000)
5. Phân phối của các thống kê bootstrap xấp xỉ
   phân phối lấy mẫu
```

**Khoảng tin cậy bootstrap (phương pháp phân vị):**

```
Sắp xếp B thống kê bootstrap
95% CI = [phân vị thứ 2.5, phân vị thứ 97.5]
```

**Vì sao bootstrap quan trọng đối với ML:**

```
- Độ chính xác trên tập kiểm tra là một ước lượng điểm. Bootstrap cho bạn
  khoảng tin cậy.
- Bạn không thể giả định phân phối của các chỉ số là chuẩn (đặc biệt
  với AUC, F1, precision at k).
- Bootstrap hoạt động với BẤT KỲ thống kê nào: trung vị, tỷ số của hai
  giá trị trung bình, chênh lệch AUC giữa hai mô hình.
- Không cần công thức dạng đóng.
```

**Bootstrap để so sánh mô hình:**

```
1. Bạn có dự đoán từ Mô hình A và Mô hình B trên cùng một tập kiểm tra
2. Với mỗi vòng lặp bootstrap:
   a. Lấy mẫu lại có hoàn lại các chỉ mục (index) của tập kiểm tra
   b. Tính metric_A và metric_B trên tập đã lấy mẫu lại
   c. Lưu diff = metric_B - metric_A
3. 95% CI cho chênh lệch:
   [phân vị thứ 2.5 của các diff, phân vị thứ 97.5 của các diff]
4. Nếu CI không chứa 0, sự khác biệt có ý nghĩa thống kê
```

Cách này vững chắc hơn kiểm định t ghép cặp vì nó không đưa ra giả định nào về phân phối.

### Kiểm định tham số và phi tham số

**Kiểm định tham số** giả định một phân phối cụ thể (thường là phân phối chuẩn):

```
Kiểm định t:    giả định dữ liệu có phân phối chuẩn (hoặc n lớn, nhờ CLT)
ANOVA:          giả định tính chuẩn và các phương sai bằng nhau
Pearson r:      giả định phân phối chuẩn hai chiều
```

**Kiểm định phi tham số** không đưa ra giả định nào về phân phối:

```
Mann-Whitney U:     so sánh hai nhóm (thay thế kiểm định t độc lập)
Wilcoxon signed-rank: so sánh dữ liệu ghép cặp (thay thế kiểm định t ghép cặp)
Spearman rho:       tương quan trên các hạng (thay thế Pearson)
Kruskal-Wallis:     so sánh nhiều nhóm (thay thế ANOVA)
```

**Khi nào dùng kiểm định phi tham số:**

```
- Cỡ mẫu nhỏ (n < 30) và dữ liệu rõ ràng không có phân phối chuẩn
- Dữ liệu thứ bậc (điểm đánh giá, xếp hạng)
- Có ngoại lai nghiêm trọng mà bạn không thể loại bỏ
- Phân phối bị lệch
```

**Khi nào dùng kiểm định tham số:**

```
- Cỡ mẫu lớn (CLT khiến thống kê kiểm định có phân phối xấp xỉ chuẩn)
- Dữ liệu tương đối đối xứng, không có ngoại lai cực đoan
- Lực thống kê cao hơn (phát hiện khác biệt thật tốt hơn)
```

Trong các thí nghiệm ML, bạn thường có $n$ nhỏ (5 hoặc 10 fold kiểm định chéo), vì vậy các kiểm định phi tham số như Wilcoxon signed-rank thường phù hợp hơn kiểm định t.

### Định lý giới hạn trung tâm: Hệ quả thực tiễn

Định lý giới hạn trung tâm (CLT) phát biểu rằng phân phối của trung bình mẫu tiến dần đến phân phối chuẩn khi $n$ tăng, bất kể phân phối gốc của tổng thể là gì.

```
Nếu X_1, X_2, ..., X_n là iid với trung bình mu và phương sai sigma^2:

    X_bar ~ Normal(mu, sigma^2 / n)    khi n -> infinity

Đúng với n >= 30 trong hầu hết các trường hợp.
Với các phân phối lệch nhiều, bạn có thể cần n >= 100.
```

**Vì sao điều này quan trọng đối với ML:**

```
1. Là cơ sở cho việc dùng khoảng tin cậy và kiểm định t trên các chỉ số
   tổng hợp
2. Giải thích vì sao lấy trung bình qua các fold kiểm định chéo cho ước
   lượng ổn định, ngay cả khi từng fold dao động rất mạnh
3. Hạ gradient theo mini-batch hoạt động được vì gradient trung bình trên
   một batch xấp xỉ gradient thật (CLT đang phát huy tác dụng)
4. Phương pháp ensemble: lấy trung bình dự đoán từ nhiều mô hình cho đầu
   ra ổn định hơn bất kỳ mô hình đơn lẻ nào
```

**Những điều CLT KHÔNG làm được:**

```
- KHÔNG làm cho dữ liệu của bạn có phân phối chuẩn. Nó khiến TRUNG BÌNH
  của các mẫu có phân phối chuẩn.
- KHÔNG đúng với các phân phối đuôi nặng có phương sai vô hạn
  (phân phối Cauchy).
- KHÔNG áp dụng cho dữ liệu phụ thuộc (chuỗi thời gian nếu không hiệu chỉnh).
```

### Những sai lầm thống kê phổ biến trong các bài báo ML

1. **Đánh giá trên tập huấn luyện.** Chắc chắn dẫn đến quá khớp. Hãy luôn giữ riêng phần dữ liệu mà mô hình không bao giờ nhìn thấy trong quá trình huấn luyện.

2. **Không có khoảng tin cậy.** Báo cáo một con số độ chính xác duy nhất mà không kèm độ bất định khiến kết quả không thể tái lập và không thể kiểm chứng.

3. **Bỏ qua vấn đề so sánh bội.** Thử 50 cấu hình rồi báo cáo cấu hình tốt nhất mà không hiệu chỉnh sẽ làm tăng tỷ lệ dương tính giả.

4. **Nhầm lẫn giữa ý nghĩa thống kê và ý nghĩa thực tiễn.** Một p-value bằng 0.001 cho mức cải thiện độ chính xác 0.01% không mang ý nghĩa gì.

5. **Dùng độ chính xác (accuracy) trên dữ liệu mất cân bằng.** Độ chính xác 99% trên một tập dữ liệu có 99% mẫu thuộc lớp âm nghĩa là mô hình chẳng học được gì. Hãy dùng precision, recall, F1 hoặc AUC.

6. **Chọn lọc chỉ số có lợi (cherry-picking).** Chỉ báo cáo chỉ số mà mô hình của bạn thắng. Một đánh giá trung thực sẽ báo cáo mọi chỉ số liên quan.

7. **Rò rỉ thông tin giữa tập huấn luyện và tập kiểm tra.** Chuẩn hóa trước khi chia dữ liệu, hoặc dùng dữ liệu tương lai để dự đoán quá khứ.

8. **Tập kiểm tra nhỏ và không có ước lượng phương sai.** Đánh giá trên 100 mẫu rồi tuyên bố cải thiện 2% thì đó là nhiễu, không phải tín hiệu.

9. **Giả định tính độc lập khi dữ liệu không độc lập.** Các ảnh y tế từ cùng một bệnh nhân, nhiều câu từ cùng một tài liệu. Các quan sát trong cùng một nhóm có tương quan với nhau.

10. **P-hacking.** Thử các phép kiểm định, tập con hoặc tiêu chí loại trừ khác nhau cho đến khi đạt được $p < 0.05$. Kết quả thu được chỉ là sản phẩm của chính quá trình dò tìm đó.

## Bắt tay xây dựng

Bạn sẽ cài đặt:

1. **Thống kê mô tả từ đầu** (trung bình, trung vị, yếu vị, độ lệch chuẩn, phân vị, IQR)
2. **Các hàm tương quan** (Pearson và Spearman, cùng với ma trận hiệp phương sai)
3. **Các kiểm định giả thuyết** (kiểm định t một mẫu, kiểm định t hai mẫu, kiểm định chi bình phương)
4. **Khoảng tin cậy bootstrap** (cho bất kỳ thống kê nào, không cần giả định)
5. **Trình mô phỏng thử nghiệm A/B** (sinh dữ liệu, kiểm định, kiểm tra sai lầm loại I và loại II)
6. **Minh họa ý nghĩa thống kê và ý nghĩa thực tiễn** (cho thấy $n$ lớn khiến mọi thứ đều "có ý nghĩa")

Tất cả đều tự viết từ đầu, chỉ dùng `math` và `random`. Không numpy, không scipy.

```figure
f3-bootstrap-resample
```

## Thuật ngữ chính

| Thuật ngữ | Định nghĩa |
|---|---|
| Trung bình (Mean) | Tổng các giá trị chia cho số lượng. Nhạy cảm với ngoại lai. |
| Trung vị (Median) | Giá trị nằm giữa của dữ liệu đã sắp xếp. Ít bị ảnh hưởng bởi ngoại lai. |
| Độ lệch chuẩn (Standard deviation) | Căn bậc hai của phương sai. Đo độ phân tán theo đơn vị gốc của dữ liệu. |
| Bách phân vị (Percentile) | Giá trị mà một tỷ lệ phần trăm nhất định của dữ liệu nằm dưới nó. |
| IQR | Khoảng tứ phân vị (interquartile range). Q3 trừ Q1. Độ trải của 50% dữ liệu ở giữa. |
| Tương quan Pearson (Pearson correlation) | Đo mức độ liên hệ tuyến tính giữa hai biến. Miền giá trị $[-1, 1]$. |
| Tương quan Spearman (Spearman correlation) | Đo mức độ liên hệ đơn điệu dựa trên hạng. |
| Ma trận hiệp phương sai (Covariance matrix) | Ma trận chứa hiệp phương sai của mọi cặp đặc trưng. |
| Giả thuyết không (Null hypothesis) | Giả định mặc định rằng không có hiệu ứng hoặc không có khác biệt. |
| p-value | Xác suất thu được dữ liệu cực đoan như vậy khi giả thuyết không là đúng. |
| Khoảng tin cậy (Confidence interval) | Khoảng các giá trị hợp lý của một tham số ở một mức tin cậy nhất định. |
| Kiểm định t (t-test) | Kiểm định xem các giá trị trung bình có khác nhau một cách có ý nghĩa hay không. Sử dụng phân phối t. |
| Kiểm định chi bình phương (Chi-squared test) | Kiểm định xem tần số quan sát có khác với tần số kỳ vọng hay không. |
| Độ lớn hiệu ứng (Effect size) | Độ lớn của một sự khác biệt, không phụ thuộc vào cỡ mẫu. Cohen's d là thước đo phổ biến. |
| Hiệu chỉnh Bonferroni (Bonferroni correction) | Chia ngưỡng ý nghĩa cho số phép kiểm định để kiểm soát dương tính giả. |
| Bootstrap | Lấy mẫu lại có hoàn lại để ước lượng phân phối lấy mẫu. |
| Sai lầm loại I (Type I error) | Dương tính giả. Bác bỏ H0 khi nó đúng. |
| Sai lầm loại II (Type II error) | Âm tính giả. Không bác bỏ H0 khi nó sai. |
| Lực thống kê (Statistical power) | Xác suất bác bỏ đúng một H0 sai. Lực thống kê = 1 trừ tỷ lệ sai lầm loại II. |
| Định lý giới hạn trung tâm (Central limit theorem) | Trung bình mẫu hội tụ về phân phối chuẩn khi cỡ mẫu tăng. |
| Kiểm định tham số (Parametric test) | Giả định dữ liệu tuân theo một phân phối cụ thể (thường là phân phối chuẩn). |
| Kiểm định phi tham số (Non-parametric test) | Không đưa ra giả định nào về phân phối. Hoạt động dựa trên hạng hoặc dấu. |
