# Phân rã giá trị kỳ dị (Singular Value Decomposition)

> Phân rã giá trị kỳ dị (SVD) phân tích một ma trận bất kỳ thành ba ma trận đơn giản hơn: một phép xoay hoặc phản xạ, một phép co giãn không âm dọc theo mỗi trục, và một phép xoay hoặc phản xạ thứ hai. Đây là "con dao đa năng" của đại số tuyến tính, và mọi ma trận đều có SVD. Trong bài học này, bạn sẽ tự cài đặt SVD bằng phương pháp lặp lũy thừa, rồi dùng nó để nén ảnh, khử nhiễu và tính giả nghịch đảo.

**Loại:** Xây dựng
**Ngôn ngữ:** Python, Julia
**Điều kiện tiên quyết:** Giai đoạn 1, Bài 01 (Trực giác đại số tuyến tính), 02 (Các phép toán trên vectơ và ma trận), 03 (Biến đổi ma trận)
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Cài đặt SVD bằng lặp lũy thừa và giải thích ý nghĩa hình học của $U$, $\Sigma$ và $V^T$
- Áp dụng SVD cắt cụt để nén ảnh, đo tỷ lệ nén so với sai số tái tạo
- Tính giả nghịch đảo Moore-Penrose thông qua SVD để giải các hệ bình phương tối thiểu quá xác định
- Liên hệ SVD với PCA, hệ thống gợi ý (nhân tố ẩn) và Phân tích ngữ nghĩa ẩn (LSA) trong NLP

## Vấn đề

Bạn có một ma trận kích thước 1000x2000. Có thể đó là bảng đánh giá phim của người dùng. Cũng có thể là bảng tần suất từ–văn bản. Hoặc là giá trị điểm ảnh của một bức ảnh. Bạn cần nén nó, khử nhiễu, tìm cấu trúc ẩn bên trong, hoặc giải một hệ bình phương tối thiểu với nó. Phân rã giá trị riêng chỉ áp dụng cho ma trận vuông. Và ngay cả với ma trận vuông, nó vẫn đòi hỏi ma trận phải có đủ một bộ vectơ riêng độc lập tuyến tính.

SVD hoạt động trên mọi ma trận. Mọi hình dạng. Mọi hạng. Không có điều kiện nào. Nó phân rã ma trận thành ba nhân tử, làm lộ ra những gì ma trận làm với không gian. Đây là phép phân rã tổng quát và hữu ích nhất trong toàn bộ đại số tuyến tính.

## Khái niệm

### SVD hoạt động như thế nào về mặt hình học

Mọi ma trận, bất kể hình dạng, đều thực hiện ba thao tác theo thứ tự: xoay, co giãn, rồi xoay. SVD làm cho sự phân rã này trở nên tường minh.

```math
\underset{\substack{m \times n \\ \text{(bất kỳ)}}}{A} = \underset{\substack{m \times m \\ \text{(xoay)}}}{U} \cdot \underset{\substack{m \times n \\ \text{(co giãn)}}}{\Sigma} \cdot \underset{\substack{n \times n \\ \text{(xoay)}}}{V^T}
```

Với ma trận $A$ bất kỳ, SVD phân tích nó thành:
- $V^T$ xoay các vectơ trong không gian đầu vào ($n$ chiều)
- $\Sigma$ co giãn dọc theo từng trục (kéo dài hoặc nén lại)
- $U$ xoay kết quả sang không gian đầu ra ($m$ chiều)

```mermaid
graph LR
    A["Không gian đầu vào (n chiều)\nĐám mây dữ liệu\n(hướng tùy ý)"] -->|"V^T\n(xoay)"| B["Không gian đã co giãn\nCăn theo các trục\nrồi co giãn bởi Sigma"]
    B -->|"U\n(xoay)"| C["Không gian đầu ra (m chiều)\nĐược xoay về\nhướng đầu ra"]
```

Hãy hình dung như sau. Bạn đưa cho SVD một ma trận. Nó sẽ cho bạn biết: "Ma trận này nhận một hình cầu các đầu vào, trước hết xoay nó bởi $V^T$, rồi kéo giãn nó thành một ellipsoid bởi $\Sigma$, sau đó xoay ellipsoid bởi $U$." Các giá trị kỳ dị chính là độ dài các trục của ellipsoid.

### Phân rã đầy đủ

Với ma trận $A$ kích thước $m \times n$:

```math
\begin{aligned}
& A = U \cdot \Sigma \cdot V^T \\[6pt]
& \text{trong đó:} \\
& \quad U \text{ là } m \times m, \text{ trực giao } (U^T U = I) \\
& \quad \Sigma \text{ là } m \times n, \text{ đường chéo (các giá trị kỳ dị nằm trên đường chéo)} \\
& \quad V \text{ là } n \times n, \text{ trực giao } (V^T V = I) \\[6pt]
& \text{Các giá trị kỳ dị } \sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_r > 0 \\
& \text{trong đó } r = \mathop{\mathrm{rank}}(A)
\end{aligned}
```

Các cột của $U$ được gọi là vectơ kỳ dị trái. Các cột của $V$ được gọi là vectơ kỳ dị phải. Các phần tử trên đường chéo của $\Sigma$ được gọi là giá trị kỳ dị. Chúng luôn không âm và theo quy ước được sắp xếp giảm dần.

### Vectơ kỳ dị trái, giá trị kỳ dị, vectơ kỳ dị phải

Mỗi thành phần của SVD đều có một ý nghĩa hình học riêng.

**Vectơ kỳ dị phải (các cột của $V$):** Chúng tạo thành một cơ sở trực chuẩn cho không gian đầu vào ($\mathbb{R}^n$). Đây là các phương trong không gian đầu vào mà ma trận ánh xạ thành các phương trực giao trong không gian đầu ra. Hãy xem chúng như hệ tọa độ tự nhiên của miền xác định.

**Giá trị kỳ dị (đường chéo của $\Sigma$):** Đây là các hệ số co giãn. Giá trị kỳ dị thứ i cho biết ma trận kéo giãn các vectơ dọc theo vectơ kỳ dị phải thứ i mạnh đến mức nào. Giá trị kỳ dị bằng 0 nghĩa là ma trận triệt tiêu hoàn toàn phương đó.

**Vectơ kỳ dị trái (các cột của $U$):** Chúng tạo thành một cơ sở trực chuẩn cho không gian đầu ra ($\mathbb{R}^m$). Vectơ kỳ dị trái thứ i là phương trong không gian đầu ra mà vectơ kỳ dị phải thứ i đi tới (sau khi co giãn).

Mối quan hệ giữa chúng:

```
A * v_i = sigma_i * u_i

Ma trận A lấy vectơ kỳ dị phải thứ i v_i,
co giãn nó theo hệ số sigma_i, rồi ánh xạ nó thành vectơ kỳ dị trái thứ i u_i.
```

Điều này cho bạn một bức tranh cụ thể, theo từng thành phần, về việc bất kỳ ma trận nào thực sự làm gì.

### Dạng tích ngoài

SVD có thể được viết dưới dạng tổng của các ma trận hạng 1:

```
A = sigma_1 * u_1 * v_1^T + sigma_2 * u_2 * v_2^T + ... + sigma_r * u_r * v_r^T

Mỗi số hạng sigma_i * u_i * v_i^T là một ma trận hạng 1 (tích ngoài).
Ma trận đầy đủ là tổng của r ma trận như vậy, trong đó r là hạng.
```

Dạng này là nền tảng của xấp xỉ hạng thấp. Mỗi số hạng thêm một lớp cấu trúc. Số hạng đầu tiên nắm bắt mẫu chủ đạo nhất. Số hạng thứ hai nắm bắt mẫu quan trọng kế tiếp. Cứ thế tiếp tục. Cắt cụt tổng này cho bạn xấp xỉ tốt nhất có thể ở bất kỳ hạng nào.

```math
\begin{aligned}
\text{Xấp xỉ hạng 1:} \quad & A_1 = \sigma_1 u_1 v_1^T \\
& \text{(nắm bắt mẫu chủ đạo)} \\[6pt]
\text{Xấp xỉ hạng 2:} \quad & A_2 = \sigma_1 u_1 v_1^T + \sigma_2 u_2 v_2^T \\
& \text{(nắm bắt hai mẫu quan trọng nhất)} \\[6pt]
\text{Xấp xỉ hạng-}k\text{:} \quad & A_k = \text{tổng của } k \text{ số hạng đầu} \\
& \text{(tối ưu theo định lý Eckart-Young)}
\end{aligned}
```

### Mối quan hệ với phân rã giá trị riêng

SVD và phân rã giá trị riêng có liên hệ sâu sắc với nhau. Các giá trị kỳ dị và vectơ kỳ dị của $A$ được suy trực tiếp từ các giá trị riêng và vectơ riêng của $A^T A$ và $A A^T$.

```
A^T A = V * Sigma^T * U^T * U * Sigma * V^T
      = V * Sigma^T * Sigma * V^T
      = V * D * V^T

trong đó D = Sigma^T * Sigma là ma trận đường chéo với sigma_i^2 trên đường chéo.

Do đó:
- Các vectơ kỳ dị phải (V) là vectơ riêng của A^T A
- Bình phương các giá trị kỳ dị (sigma_i^2) là giá trị riêng của A^T A

Tương tự:
A A^T = U * Sigma * V^T * V * Sigma^T * U^T
      = U * Sigma * Sigma^T * U^T

Do đó:
- Các vectơ kỳ dị trái (U) là vectơ riêng của A A^T
- Các giá trị riêng của A A^T cũng bằng sigma_i^2
```

Mối liên hệ này cho bạn ba điều:
1. Các giá trị kỳ dị luôn là số thực và không âm (chúng là căn bậc hai của các giá trị riêng của một ma trận nửa xác định dương).
2. Bạn có thể tính SVD thông qua phân rã giá trị riêng của $A^T A$, nhưng cách này làm bình phương số điều kiện và mất độ chính xác số học. Các thuật toán SVD chuyên dụng tránh được điều này.
3. Khi $A$ là ma trận vuông, đối xứng và nửa xác định dương, SVD và phân rã giá trị riêng chính là một.

### SVD cắt cụt: xấp xỉ hạng thấp

Định lý Eckart-Young-Mirsky phát biểu rằng xấp xỉ $\text{hạng-}k$ tốt nhất của $A$ (theo cả chuẩn Frobenius lẫn chuẩn phổ) thu được bằng cách chỉ giữ lại $k$ giá trị kỳ dị lớn nhất cùng các vectơ tương ứng:

```math
\begin{aligned}
& A_k = U_k \cdot \Sigma_k \cdot V_k^T \\[6pt]
& \text{trong đó:} \\
& \quad U_k \text{ là } m \times k \quad \text{(} k \text{ cột đầu tiên của } U\text{)} \\
& \quad \Sigma_k \text{ là } k \times k \quad \text{(khối } k \times k \text{ ở góc trên bên trái của } \Sigma\text{)} \\
& \quad V_k \text{ là } n \times k \quad \text{(} k \text{ cột đầu tiên của } V\text{)} \\[6pt]
& \text{Sai số xấp xỉ} = \sigma_{k+1} \quad \text{(theo chuẩn phổ)} \\
& \text{Sai số xấp xỉ} = \sqrt{\sigma_{k+1}^2 + \cdots + \sigma_r^2} \quad \text{(theo chuẩn Frobenius)}
\end{aligned}
```

Đây không chỉ là một xấp xỉ "tốt". Có thể chứng minh rằng nó là xấp xỉ tốt nhất có thể với hạng $k$. Không có ma trận $\text{hạng-}k$ nào khác gần $A$ hơn nó.

| Thành phần | Độ lớn tương đối | Được giữ trong xấp xỉ hạng 3? |
|-----------|-------------------|------------------------|
| $\sigma_1$ | Lớn nhất | Có |
| $\sigma_2$ | Lớn | Có |
| $\sigma_3$ | Khá lớn | Có |
| $\sigma_4$ | Trung bình | Không (sai số) |
| $\sigma_5$ | Khá nhỏ | Không (sai số) |
| $\sigma_6$ | Nhỏ | Không (sai số) |
| $\sigma_7$ | Rất nhỏ | Không (sai số) |
| $\sigma_8$ | Cực nhỏ | Không (sai số) |

Giữ 3 giá trị đầu: $A_3$ nắm bắt ba giá trị kỳ dị lớn nhất. Sai số là các giá trị còn lại ($\sigma_4$ đến $\sigma_8$).

Nếu các giá trị kỳ dị suy giảm nhanh, một $k$ nhỏ đã có thể nắm bắt phần lớn ma trận. Nếu chúng suy giảm chậm, ma trận không có cấu trúc hạng thấp.

### Nén ảnh bằng SVD

Ảnh thang độ xám là một ma trận các cường độ điểm ảnh. Ảnh 800x600 có 480,000 giá trị. SVD cho phép xấp xỉ nó chỉ với số lượng giá trị ít hơn nhiều.

```
Ảnh gốc: 800 x 600 = 480,000 giá trị

SVD với hạng k:
  U_k:      800 x k giá trị
  Sigma_k:  k giá trị
  V_k:      600 x k giá trị
  Tổng:     k * (800 + 600 + 1) = k * 1401 giá trị

  k=10:   14,010 giá trị   (2.9% so với ảnh gốc)
  k=50:   70,050 giá trị  (14.6% so với ảnh gốc)
  k=100: 140,100 giá trị  (29.2% so với ảnh gốc)

  Tỷ lệ nén càng tốt khi k càng nhỏ,
  nhưng chất lượng hình ảnh càng giảm.
```

Điểm mấu chốt: ảnh tự nhiên có các giá trị kỳ dị suy giảm rất nhanh. Vài giá trị kỳ dị đầu tiên nắm bắt cấu trúc tổng thể (hình dạng, độ chuyển sắc). Các giá trị về sau nắm bắt chi tiết nhỏ và nhiễu. Cắt cụt ở hạng 50 thường cho ra một ảnh trông gần như giống hệt ảnh gốc, trong khi dung lượng lưu trữ giảm 85%.

### SVD cho hệ thống gợi ý

Cuộc thi Netflix Prize đã làm cho kỹ thuật này trở nên nổi tiếng. Bạn có một ma trận đánh giá phim của người dùng, trong đó phần lớn các ô đều bị thiếu.

```
             Movie1  Movie2  Movie3  Movie4  Movie5
  User1      [  5      ?       3       ?       1  ]
  User2      [  ?      4       ?       2       ?  ]
  User3      [  3      ?       5       ?       ?  ]
  User4      [  ?      ?       ?       4       3  ]

  ? = đánh giá chưa biết
```

Ý tưởng: ma trận đánh giá này có hạng thấp. Người dùng không có sở thích hoàn toàn độc lập với nhau. Có một số ít nhân tố ẩn (hành động so với chính kịch, cũ so với mới, thiên về trí óc so với thiên về cảm giác mạnh) giải thích phần lớn sở thích.

Áp dụng SVD lên ma trận đánh giá (đã điền đầy đủ) sẽ phân rã nó thành:
- $U$: hồ sơ người dùng trong không gian nhân tố ẩn
- $\Sigma$: mức độ quan trọng của từng nhân tố ẩn
- $V^T$: hồ sơ phim trong không gian nhân tố ẩn

Đánh giá dự đoán của một người dùng cho một bộ phim là tích vô hướng giữa hồ sơ người dùng và hồ sơ của bộ phim đó (có trọng số theo các giá trị kỳ dị). Xấp xỉ hạng thấp sẽ điền vào các ô còn thiếu.

Trong thực tế, bạn sẽ dùng các biến thể như SVD tăng dần của Simon Funk hoặc ALS (bình phương tối thiểu luân phiên), vốn xử lý trực tiếp dữ liệu bị thiếu. Nhưng ý tưởng cốt lõi vẫn như nhau: phân rã nhân tố ẩn thông qua SVD.

### SVD trong NLP: Phân tích ngữ nghĩa ẩn

Phân tích ngữ nghĩa ẩn (LSA), còn được gọi là lập chỉ mục ngữ nghĩa ẩn (LSI), áp dụng SVD lên ma trận từ–văn bản.

```
             Doc1   Doc2   Doc3   Doc4
  "cat"      [  3      0      1      0  ]
  "dog"      [  2      0      0      1  ]
  "fish"     [  0      4      1      0  ]
  "pet"      [  1      1      1      1  ]
  "ocean"    [  0      3      0      0  ]

Sau khi áp dụng SVD với hạng k=2:

  Mỗi văn bản trở thành một điểm trong "không gian khái niệm" 2 chiều.
  Mỗi từ cũng trở thành một điểm trong cùng không gian 2 chiều đó.
  Các văn bản về chủ đề tương tự sẽ tụ lại thành nhóm.
  Các từ có nghĩa tương tự sẽ tụ lại thành nhóm.

  "cat" và "dog" nằm gần nhau (thú cưng trên cạn).
  "fish" và "ocean" nằm gần nhau (các khái niệm về nước).
  Doc1 và Doc3 sẽ tụ thành nhóm nếu chúng có chủ đề tương tự.
```

LSA là một trong những phương pháp thành công đầu tiên nắm bắt được độ tương đồng ngữ nghĩa từ văn bản thô. Phương pháp này hiệu quả vì các từ đồng nghĩa thường xuất hiện trong những văn bản tương tự, nên SVD gom chúng vào cùng các chiều ẩn. Các vectơ nhúng từ hiện đại (Word2Vec, GloVe) có thể được xem là hậu duệ của ý tưởng này.

### SVD để khử nhiễu

Dữ liệu nhiễu có tín hiệu tập trung ở các giá trị kỳ dị lớn nhất, còn nhiễu trải đều trên tất cả các giá trị kỳ dị. Cắt cụt sẽ loại bỏ mức nhiễu nền.

**Giá trị kỳ dị của tín hiệu sạch:**

| Thành phần | Độ lớn | Loại |
|-----------|-----------|------|
| $\sigma_1$ | Rất lớn | Tín hiệu |
| $\sigma_2$ | Lớn | Tín hiệu |
| $\sigma_3$ | Trung bình | Tín hiệu |
| $\sigma_4$ | Gần bằng 0 | Không đáng kể |
| $\sigma_5$ | Gần bằng 0 | Không đáng kể |

**Giá trị kỳ dị của tín hiệu có nhiễu (nhiễu cộng vào tất cả):**

| Thành phần | Độ lớn | Loại |
|-----------|-----------|------|
| $\sigma_1$ | Rất lớn | Tín hiệu |
| $\sigma_2$ | Lớn | Tín hiệu |
| $\sigma_3$ | Trung bình | Tín hiệu |
| $\sigma_4$ | Nhỏ | Nhiễu |
| $\sigma_5$ | Nhỏ | Nhiễu |
| $\sigma_6$ | Nhỏ | Nhiễu |
| $\sigma_7$ | Nhỏ | Nhiễu |

```mermaid
graph TD
    A["Tất cả các giá trị kỳ dị"] --> B{"Có khoảng cách rõ ràng?"}
    B -->|"Trên khoảng cách"| C["Tín hiệu: giữ lại (k giá trị đầu)"]
    B -->|"Dưới khoảng cách"| D["Nhiễu: loại bỏ"]
    C --> E["Tái tạo bằng A_k để thu được phiên bản đã khử nhiễu"]
```

Kỹ thuật này được dùng trong xử lý tín hiệu, đo lường khoa học và làm sạch dữ liệu. Bất cứ khi nào một ma trận bị nhiễu cộng vào, SVD cắt cụt là một cách có cơ sở lý thuyết để tách tín hiệu khỏi nhiễu.

### Giả nghịch đảo thông qua SVD

Giả nghịch đảo Moore-Penrose $A^+$ mở rộng phép nghịch đảo ma trận cho ma trận không vuông và ma trận suy biến. SVD giúp việc tính toán nó trở nên đơn giản.

```
Nếu A = U * Sigma * V^T, thì:

A+ = V * Sigma+ * U^T

trong đó Sigma+ được tạo thành bởi:
  1. Chuyển vị Sigma (đổi chỗ hàng và cột)
  2. Thay mỗi phần tử khác 0 trên đường chéo sigma_i bằng 1/sigma_i
  3. Giữ nguyên các số 0

Với A (m x n):      A+ có kích thước (n x m)
Với Sigma (m x n):  Sigma+ có kích thước (n x m)
```

Giả nghịch đảo dùng để giải các bài toán bình phương tối thiểu. Nếu $Ax = b$ không có nghiệm chính xác (hệ quá xác định), thì $x = A^+ b$ là nghiệm bình phương tối thiểu (cực tiểu hóa $\lVert Ax - b \rVert$).

```
Hệ quá xác định (nhiều phương trình hơn số ẩn):

  [1  1]         [3]
  [2  1] x   =   [5]       Không tồn tại nghiệm chính xác.
  [3  1]         [6]

  x_ls = A+ b = V * Sigma+ * U^T * b

  Cách này cho x làm cực tiểu tổng bình phương các phần dư.
  Kết quả giống với hệ phương trình chuẩn (A^T A)^(-1) A^T b,
  nhưng ổn định hơn về mặt số học.
```

### Ưu điểm về ổn định số học

Tính phân rã giá trị riêng của $A^T A$ sẽ bình phương các giá trị kỳ dị (các giá trị riêng của $A^T A$ là $\sigma_i^2$). Điều này làm bình phương số điều kiện, khuếch đại sai số số học.

```
Ví dụ:
  A có các giá trị kỳ dị [1000, 1, 0.001]
  Số điều kiện của A: 1000 / 0.001 = 10^6

  A^T A có các giá trị riêng [10^6, 1, 10^{-6}]
  Số điều kiện của A^T A: 10^6 / 10^{-6} = 10^{12}

  Tính SVD trực tiếp: làm việc với số điều kiện 10^6
  Tính qua A^T A:     làm việc với số điều kiện 10^{12}
                      (mất thêm 6 chữ số độ chính xác)
```

Các thuật toán SVD hiện đại (đưa về dạng hai đường chéo Golub-Kahan) làm việc trực tiếp trên $A$, không bao giờ tạo ra $A^T A$. Đó là lý do bạn nên luôn ưu tiên `np.linalg.svd(A)` thay vì `np.linalg.eig(A.T @ A)`.

### Liên hệ với PCA

PCA CHÍNH LÀ SVD trên dữ liệu đã được chuẩn hóa tâm. Đây không phải là một phép so sánh ẩn dụ. Về nghĩa đen, đó chính là cùng một phép tính.

```
Cho ma trận dữ liệu X (n_samples x n_features), đã được chuẩn hóa tâm (trừ đi trung bình):

Ma trận hiệp phương sai: C = (1/(n-1)) * X^T X

PCA tìm các vectơ riêng của C. Nhưng:

  X = U * Sigma * V^T    (SVD của X)

  X^T X = V * Sigma^2 * V^T

  C = (1/(n-1)) * V * Sigma^2 * V^T

Vậy các thành phần chính chính là các vectơ kỳ dị phải V.
Phương sai được giải thích bởi mỗi thành phần là sigma_i^2 / (n-1).

Trong sklearn, PCA được cài đặt bằng SVD chứ không phải phân rã giá trị riêng.
Cách này nhanh hơn và ổn định hơn về mặt số học.
```

Điều này có nghĩa là mọi thứ bạn đã học về giảm chiều dữ liệu ở Bài 10 thực chất đều là SVD ở bên trong. PCA là ứng dụng phổ biến nhất của SVD trong học máy.

```figure
svd-rank-reconstruction
```

## Xây dựng

### Bước 1: SVD từ đầu bằng lặp lũy thừa

Ý tưởng: để tìm giá trị kỳ dị lớn nhất và các vectơ của nó, dùng lặp lũy thừa trên $A^T A$ (hoặc $A A^T$). Sau đó khử (deflate) ma trận và lặp lại để tìm giá trị kỳ dị tiếp theo.

```python
import numpy as np

def power_iteration(M, num_iters=100):
    n = M.shape[1]
    v = np.random.randn(n)
    v = v / np.linalg.norm(v)

    for _ in range(num_iters):
        Mv = M @ v
        v = Mv / np.linalg.norm(Mv)

    eigenvalue = v @ M @ v
    return eigenvalue, v

def svd_from_scratch(A, k=None):
    m, n = A.shape
    if k is None:
        k = min(m, n)

    sigmas = []
    us = []
    vs = []

    A_residual = A.copy().astype(float)

    for _ in range(k):
        AtA = A_residual.T @ A_residual
        eigenvalue, v = power_iteration(AtA, num_iters=200)

        if eigenvalue < 1e-10:
            break

        sigma = np.sqrt(eigenvalue)
        u = A_residual @ v / sigma

        sigmas.append(sigma)
        us.append(u)
        vs.append(v)

        A_residual = A_residual - sigma * np.outer(u, v)

    U = np.column_stack(us) if us else np.empty((m, 0))
    S = np.array(sigmas)
    V = np.column_stack(vs) if vs else np.empty((n, 0))

    return U, S, V
```

### Bước 2: Kiểm thử và so sánh với NumPy

```python
np.random.seed(42)
A = np.random.randn(5, 4)

U_ours, S_ours, V_ours = svd_from_scratch(A)
U_np, S_np, Vt_np = np.linalg.svd(A, full_matrices=False)

print("Our singular values:", np.round(S_ours, 4))
print("NumPy singular values:", np.round(S_np, 4))

A_reconstructed = U_ours @ np.diag(S_ours) @ V_ours.T
print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.8f}")
```

### Bước 3: Minh họa nén ảnh

```python
def compress_image_svd(image_matrix, k):
    U, S, Vt = np.linalg.svd(image_matrix, full_matrices=False)
    compressed = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    return compressed

image = np.random.seed(42)
rows, cols = 200, 300
image = np.random.randn(rows, cols)

for k in [1, 5, 10, 20, 50]:
    compressed = compress_image_svd(image, k)
    error = np.linalg.norm(image - compressed) / np.linalg.norm(image)
    original_size = rows * cols
    compressed_size = k * (rows + cols + 1)
    ratio = compressed_size / original_size
    print(f"k={k:>3d}  error={error:.4f}  storage={ratio:.1%}")
```

### Bước 4: Khử nhiễu

```python
np.random.seed(42)
clean = np.outer(np.sin(np.linspace(0, 4*np.pi, 100)),
                 np.cos(np.linspace(0, 2*np.pi, 80)))
noise = 0.3 * np.random.randn(100, 80)
noisy = clean + noise

U, S, Vt = np.linalg.svd(noisy, full_matrices=False)
denoised = U[:, :5] @ np.diag(S[:5]) @ Vt[:5, :]

print(f"Noisy error:    {np.linalg.norm(noisy - clean):.4f}")
print(f"Denoised error: {np.linalg.norm(denoised - clean):.4f}")
print(f"Improvement:    {(1 - np.linalg.norm(denoised - clean) / np.linalg.norm(noisy - clean)):.1%}")
```

### Bước 5: Giả nghịch đảo

```python
A = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)
b = np.array([3, 5, 6], dtype=float)

U, S, Vt = np.linalg.svd(A, full_matrices=False)
S_inv = np.diag(1.0 / S)
A_pinv = Vt.T @ S_inv @ U.T

x_svd = A_pinv @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
x_pinv = np.linalg.pinv(A) @ b

print(f"SVD pseudoinverse solution:  {x_svd}")
print(f"np.linalg.lstsq solution:   {x_lstsq}")
print(f"np.linalg.pinv solution:    {x_pinv}")
```

## Sử dụng

Các bản demo đầy đủ, chạy được nằm trong `code/svd.py`. Hãy chạy nó để xem SVD được áp dụng vào nén ảnh, hệ thống gợi ý, phân tích ngữ nghĩa ẩn và khử nhiễu.

```bash
python svd.py
```

Phiên bản Julia trong `code/svd.jl` minh họa các khái niệm tương tự, sử dụng hàm `svd()` có sẵn của Julia và gói `LinearAlgebra`.

```bash
julia svd.jl
```

## Triển khai

Bài học này tạo ra:
- `outputs/skill-svd.md` - một tài liệu kỹ năng giúp bạn biết khi nào và làm thế nào để áp dụng SVD trong các dự án thực tế

## Bài tập

1. Cài đặt SVD đầy đủ từ đầu mà không dùng lặp lũy thừa. Thay vào đó, hãy tính phân rã giá trị riêng của $A^T A$ để thu được $V$ và các giá trị kỳ dị, rồi tính $U = A V \Sigma^{-1}$. So sánh độ chính xác số học với phiên bản lặp lũy thừa của bạn và với NumPy.

2. Tải một ảnh thang độ xám thật (hoặc chuyển một ảnh sang thang độ xám). Nén ảnh ở các hạng 1, 5, 10, 25, 50, 100. Với mỗi hạng, tính tỷ lệ nén và sai số tương đối. Tìm hạng mà tại đó ảnh trở nên chấp nhận được về mặt thị giác.

3. Xây dựng một hệ thống gợi ý nhỏ. Tạo ma trận đánh giá người dùng–phim kích thước 10x8 với một số phần tử đã biết. Điền các phần tử còn thiếu bằng trung bình theo hàng. Tính SVD và tái tạo xấp xỉ hạng 3. Dùng ma trận đã tái tạo để dự đoán các đánh giá còn thiếu. Kiểm tra xem các dự đoán có hợp lý hay không.

4. Tạo một ma trận văn bản–từ kích thước 100x50 với 3 chủ đề tổng hợp. Mỗi chủ đề có 5 từ liên quan. Thêm nhiễu. Áp dụng SVD và kiểm chứng rằng 3 giá trị kỳ dị lớn nhất lớn hơn đáng kể so với các giá trị còn lại. Chiếu các văn bản lên không gian ẩn 3 chiều và kiểm tra xem các văn bản cùng chủ đề có tụ thành nhóm hay không.

5. Tạo một ma trận hạng thấp sạch (hạng 3, kích thước 50x40) và thêm nhiễu Gauss ở các mức khác nhau ($\sigma$ = 0.1, 0.5, 1.0, 2.0). Với mỗi mức nhiễu, tìm hạng cắt cụt tối ưu bằng cách quét $k$ từ 1 đến 40 và đo sai số tái tạo so với ma trận sạch. Vẽ đồ thị thể hiện cách $k$ tối ưu thay đổi theo mức nhiễu.

### Gợi ý

**Bài tập 1.** Tính $A^T A$, lấy các giá trị riêng và vectơ riêng của nó bằng `np.linalg.eigh`, rồi sắp xếp chúng theo thứ tự giảm dần. Các giá trị kỳ dị là căn bậc hai của các giá trị riêng; hãy kiểm tra xem $U \Sigma V^T$ có tái tạo được $A$ không, và so sánh sai số với `svd_from_scratch` cũng như `np.linalg.svd`.

**Bài tập 2.** Gọi `truncated_svd` cho mỗi hạng, tái tạo ảnh bằng `reconstruct`, và dùng `compression_ratio(m, n, k)` để tính dung lượng. Sai số tương đối phải giảm khi hạng tăng lên, và hạng đầu tiên mà bạn không còn thấy các khối rõ ràng chính là đáp án.

**Bài tập 3.** Đánh dấu các ô thiếu, điền chúng bằng trung bình hàng, rồi tái tạo xấp xỉ hạng 3 bằng `truncated_svd` và `reconstruct`. Sau đó đo kết quả: đếm số dự đoán nằm ngoài khoảng đánh giá, và in ra mức thay đổi lớn nhất ở một ô đã biết. Xấp xỉ hạng 3 không đảm bảo cả hai tính chất này, vì vậy hãy kẹp (clip) các dự đoán vào khoảng đánh giá nếu bạn cần đánh giá hợp lệ.

**Bài tập 4.** Gán cho mỗi chủ đề một khối gồm 5 từ có số lần xuất hiện cao trong các văn bản thuộc chủ đề đó, rồi thêm nhiễu nhỏ. In các giá trị kỳ dị: 3 giá trị đầu phải lớn hơn đáng kể so với giá trị thứ 4. Sau đó tô màu các tọa độ 3D theo chủ đề và kiểm tra xem mỗi chủ đề có tạo thành một nhóm hay không.

**Bài tập 5.** Tạo ma trận sạch bằng tích của một ma trận ngẫu nhiên 50x3 và một ma trận ngẫu nhiên 3x40, rồi thêm nhiễu ứng với từng $\sigma$. Với mỗi $k$, so sánh tái tạo hạng $k$ với ma trận sạch; kỳ vọng $k$ tối ưu gần 3 khi nhiễu thấp và nhỏ hơn khi nhiễu cao.

## Thuật ngữ chính

| Thuật ngữ | Cách người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| SVD | "Phân tích bất kỳ ma trận nào" | Phân rã $A$ thành $U \Sigma V^T$, trong đó $U$ và $V$ là ma trận trực giao, còn $\Sigma$ là ma trận đường chéo với các phần tử không âm. Áp dụng được cho ma trận bất kỳ, với kích thước bất kỳ. |
| Giá trị kỳ dị | "Thành phần này quan trọng đến mức nào" | Phần tử thứ $i$ trên đường chéo của $\Sigma$. Đo mức độ ma trận kéo giãn theo phương chính thứ i. Luôn không âm và được sắp xếp giảm dần. |
| Vectơ kỳ dị trái | "Phương đầu ra" | Một cột của $U$. Là phương trong không gian đầu ra mà vectơ kỳ dị phải thứ $i$ ánh xạ tới (sau khi co giãn theo $\sigma_i$). |
| Vectơ kỳ dị phải | "Phương đầu vào" | Một cột của $V$. Là phương trong không gian đầu vào mà ma trận ánh xạ thành vectơ kỳ dị trái thứ $i$ (sau khi co giãn theo $\sigma_i$). |
| SVD cắt cụt | "Xấp xỉ hạng thấp" | Chỉ giữ lại $k$ giá trị kỳ dị lớn nhất và các vectơ tương ứng. Cho ra xấp xỉ $\text{hạng-}k$ tốt nhất đã được chứng minh so với ma trận gốc (định lý Eckart-Young). |
| Hạng | "Số chiều thực sự" | Số lượng giá trị kỳ dị khác không. Cho biết ma trận thực sự sử dụng bao nhiêu phương độc lập. |
| Giả nghịch đảo | "Nghịch đảo tổng quát" | $V \Sigma^+ U^T$. Nghịch đảo các giá trị kỳ dị khác không, giữ nguyên các số 0. Giải bài toán bình phương tối thiểu cho ma trận không vuông hoặc ma trận suy biến. |
| Số điều kiện | "Nhạy cảm với sai số đến mức nào" | $\sigma_{\max} / \sigma_{\min}$. Số điều kiện lớn nghĩa là thay đổi nhỏ ở đầu vào gây ra thay đổi lớn ở đầu ra. SVD cho thấy điều này một cách trực tiếp. |
| Nhân tố ẩn | "Biến ẩn" | Một chiều trong không gian hạng thấp do SVD phát hiện ra. Trong hệ thống gợi ý, một nhân tố ẩn có thể ứng với sở thích thể loại phim. Trong NLP, nó có thể ứng với một chủ đề. |
| Chuẩn Frobenius | "Tổng kích thước ma trận" | Căn bậc hai của tổng bình phương các phần tử. Bằng căn bậc hai của tổng bình phương các giá trị kỳ dị. Dùng để đo sai số xấp xỉ. |
| Định lý Eckart-Young | "SVD cho cách nén tốt nhất" | Với hạng đích $k$ bất kỳ, SVD cắt cụt cực tiểu hóa sai số xấp xỉ trên tất cả các ma trận $\text{hạng-}k$ có thể có. |
| Lặp lũy thừa | "Tìm vectơ riêng lớn nhất" | Liên tục nhân một vectơ ngẫu nhiên với ma trận rồi chuẩn hóa. Hội tụ về vectơ riêng ứng với giá trị riêng lớn nhất. Là khối xây dựng của nhiều thuật toán SVD. |

## Tài liệu đọc thêm

- [Gilbert Strang: Linear Algebra and Its Applications, Chương 7](https://math.mit.edu/~gs/linearalgebra/) - trình bày kỹ lưỡng về SVD và các ứng dụng của nó
- [3Blue1Brown: But what is the SVD?](https://www.youtube.com/watch?v=vSczTbgc8Rc) - trực giác hình học về SVD
- [We Recommend a Singular Value Decomposition](https://www.ams.org/publicoutreach/feature-column/fcarc-svd) - tổng quan dễ tiếp cận từ Hiệp hội Toán học Hoa Kỳ (AMS)
- [Netflix Prize and Matrix Factorization](https://sifter.org/~simon/journal/20061211.html) - bài blog gốc của Simon Funk về SVD cho hệ thống gợi ý
- [Latent Semantic Analysis](https://en.wikipedia.org/wiki/Latent_semantic_analysis) - ứng dụng NLP gốc của SVD
- [Numerical Linear Algebra by Trefethen and Bau](https://people.maths.ox.ac.uk/trefethen/text.html) - tài liệu tham chiếu chuẩn mực để hiểu các thuật toán SVD và tính chất số học của chúng
